# SPDX-License-Identifier: Apache-2.0
"""Optional Mistral operator bindings for the five-position decoder differential."""
import torch
import torch.nn.functional as F

import nano_mistral_mx
import nano_mistral_ops


def dequantize(quantize, x):
    codes, exponents = quantize(x.contiguous())
    blocks = codes.float().unflatten(-1, (-1, 32))
    return torch.ldexp(blocks, exponents.int().unsqueeze(-1)-127).flatten(-2)


def weighted(quantize, x, probability, up, down):
    # Diagnostic W4A8 math on unpacked checkpoint weights. Avoid intermediate
    # BF16 round trips before the activation and before weighting W2.
    a = F.linear(dequantize(quantize, x), up.float())
    hidden = torch.relu(16*torch.tanh(a/16)).square()
    b = F.linear(dequantize(quantize, hidden), down.float())
    return (b*probability).bfloat16()


def aggregate(out):
    # One specified order only. FlashInfer's atomic order is not guaranteed.
    total = torch.zeros_like(out[:, 0])
    for row in out.unbind(1):
        total.add_(row)
    return total


def bind_ops(ref, directory, w4a8):
    ops = nano_mistral_ops.load(directory)

    def route(logits, bias):
        return ops['sigmoid_bias_topk'](logits, bias, 10, 3.16, 'score')

    def activate(x, clamp_value, compiled=False):
        if compiled or clamp_value != 16 or not x.is_contiguous():
            raise ValueError('unsupported activation control')
        out = torch.empty_like(x)
        n = x.numel()
        ops['_clamped_relu2_kernel'][((n+1023)//1024,)](
            x, out, n, 16., 1/16., BLOCK_SIZE=1024, launch_pdl=False, num_warps=4)
        return out

    ref.route = route
    ref.dense_activation = activate
    if w4a8:
        quantize = nano_mistral_mx.reference(directory/'mxfp8_utils.py')
        ref.expert_term = lambda *args: weighted(quantize, *args)
        ref.aggregate = aggregate


def bind_gdp(ref, directory):
    import nano_mistral_gdp
    kernels = nano_mistral_gdp.reference(directory)
    offsets = torch.tensor([0, 3], device='cuda', dtype=torch.int32)
    slots = torch.ones((1, 3), device='cuda', dtype=torch.int32)

    def recur(query, key, value, decay, beta, segments):
        if segments is not None or query.shape[0] != 1:
            raise ValueError('only one unpadded sequence')
        # NeMo has already placed the updates in token-major groups of three.
        # Apply decay once and read the state on the last update only.
        state = torch.zeros((2, 24, 64, 128), device=query.device, dtype=torch.float32)
        outputs = []
        for pos in range(query.shape[1]):
            span = slice(3*pos, 3*pos+3)
            args = kernels['_expand_householder_updates'](
                query[:, pos], key[:, span].transpose(1, 2), value[:, span].transpose(1, 2),
                decay[:, pos], beta[:, span].transpose(1, 2))
            out, state = kernels['fused_recurrent_gated_delta_rule_fwd'](
                *(t.contiguous() for t in args), scale=128**-0.5, initial_state=state,
                cu_seqlens=offsets, ssm_state_indices=slots, use_qk_l2norm_in_kernel=True)
            outputs.append(out[:, -1])
        if state[0].count_nonzero().item() or not torch.isfinite(state).all():
            raise ValueError('invalid GDP state')
        return torch.stack(outputs, dim=1)

    def gate(vector, z, gain):
        n = vector.shape[1]
        normed = torch.empty_like(vector, memory_format=torch.contiguous_format)
        rms = torch.empty((24, n), device=vector.device, dtype=torch.float32)
        kernels['layer_norm_fwd_kernel'][(n, 24)](
            vector.contiguous(), normed, gain, None, z.contiguous(), None, rms,
            1536, 1536, 1536, 64, n, 64, 1e-5, BLOCK_N=64, ROWS_PER_BLOCK=1,
            NORM_BEFORE_GATE=False, IS_RMS_NORM=True, ACTIVATION='silu', num_warps=1)
        return normed

    ref.gdp_gate = gate
    ref.gdp_recur = recur
    ref.gdp_decay = kernels['compute_log_decay']
