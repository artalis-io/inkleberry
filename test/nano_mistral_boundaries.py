# SPDX-License-Identifier: Apache-2.0
"""Optional Mistral operator bindings for the short decoder differential."""
import numpy as np
import torch
import torch.nn.functional as F

import nano_mistral_mx
import nano_mistral_ops
from nano_real import TURN_TOKENS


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


def bind_ops(ref, directory, w4a8, wide):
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

    if wide:
        ref.regions = WideRegions(ops)
    ref.route = route
    ref.dense_activation = activate
    if w4a8:
        quantize = nano_mistral_mx.reference(directory/'mxfp8_utils.py')
        ref.expert_term = lambda *args: weighted(quantize, *args)
        ref.aggregate = aggregate


def serial_recurrence(query, key, value, decay, beta, segments):
    """Replace only the FLA recurrence. Preserve upstream decay, beta and gate."""
    from nano_ordered import dot
    batch, length, heads, width = query.shape
    if batch != 1 or segments is not None or not 1 <= length <= len(TURN_TOKENS):
        raise ValueError('expected one short unpadded sequence')
    updates = (1, 3*length, heads)
    if (key.shape != (*updates, width) or value.shape[:3] != updates
            or decay.shape != (1, length, heads) or beta.shape != updates):
        raise ValueError('expected token-major GDP triplets')

    def unit(x):
        return x*(np.float32(1)/np.sqrt(dot(x, x)+np.float32(1e-6)))[..., None]

    q, k, v, log_decay, b = [t[0].float().cpu().numpy() for t in (query, key, value, decay, beta)]
    q, k = unit(q), unit(k)
    state = np.zeros((heads, value.shape[-1], width), dtype=np.float32)
    result = []
    for pos in range(length):
        state *= np.exp(log_decay[pos].astype(np.float64)).astype(np.float32)[:, None, None]
        for j in range(3*pos, 3*pos+3):
            direction = k[j, :, None, :]
            delta = (v[j]-dot(state, direction))*b[j, :, None]
            state += delta[..., None]*direction
        result.append(dot(state, q[pos, :, None, :])/np.float32(np.sqrt(width)))
    return torch.from_numpy(np.stack(result)[None]).to(query)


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


def bind_attention(ref, directory):
    import nano_mistral_sparse
    kernels = nano_mistral_sparse.reference(directory/'sparse_mqa_triton.py')

    def group128(x, floor=0.):
        blocks = x.float().unflatten(-1, (-1, 128))
        peak = blocks.abs().amax(-1, keepdim=True).clamp_min(floor)
        divisor = torch.exp2(torch.ceil(torch.log2(torch.where(peak == 0, 448., peak)/448.)))
        return ((blocks/divisor).to(torch.float8_e4m3fn).float()*divisor).flatten(-2)

    def sparse(get, linear, x):
        if x.shape[0] != 1 or not 1 <= x.shape[1] <= len(TURN_TOKENS):
            raise ValueError('only short causal controls')
        base = 'attention.indexer.'

        def norm(key, value):
            return F.layer_norm(value, (value.shape[-1],), get(base+key+'.weight'),
                                get(base+key+'.bias'), eps=1e-6)

        q = linear('attention.wq')(x)[0]
        cache = torch.cat([group128(linear('attention.w'+k)(x)[0]) for k in 'kv'], dim=1)
        iq = linear(base+'wq_b')(norm('q_input_norm', x))[0]
        iq = group128(iq, 1e-10).reshape(-1, 4, 128)
        index = norm('k_norm', F.linear(x, get(base+'wk.weight')))[0]
        index = group128(index, 1e-10)
        coeff = F.linear(x, get(base+'weights_proj.weight'))[0].float()
        values = []
        for pos, query in enumerate(q):
            # Score and sort all visible rows. Below the threshold there
            # is no pruning. Keep stable position order for exact ties.
            scores = torch.relu(index[:pos+1] @ iq[pos].T) @ coeff[pos] / (512**0.5)
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite indexer')
            ids = scores.argsort(descending=True, stable=True).cpu().numpy()
            v = nano_mistral_sparse.attention(kernels, query.float().cpu().numpy(),
                                              cache[:pos+1], ids, True)
            values.append(torch.as_tensor(v, device=x.device, dtype=x.dtype))
        return linear('attention.wo')(torch.stack(values)[None])

    ref.sparse = sparse


class WideRegions:
    """Supply NeMo's stream region interface using reviewed Mistral Triton."""

    def __init__(self, ops):
        self.kernel = ops['_fused_wide_read_rms_norm_kernel']

    def launch(self, streams, read, gain, update=None, write=None, retention=None):
        n = streams.shape[1]
        if streams.shape != (1, n, 9216) or not streams.is_contiguous():
            raise ValueError('invalid wide streams')
        dst = torch.empty_like(streams)
        out = streams.new_empty((1, n, 3072))
        store = update is not None
        if store:
            if update.shape != out.shape or not update.is_contiguous():
                raise ValueError('invalid wide update')
            write, retention = write.float(), retention.float()
        else:
            update, write, retention = out, read, read
        read = read.float()
        self.kernel[(n,)](
            streams, read, gain, out, streams, streams, read, gain, out, streams, streams,
            update, update, write, retention, dst, n, 9216, 3072, 3072, 3072, 0,
            1e-5, 1e-5, 0.1, NUM_STREAMS=3, HIDDEN_SIZE=3072, BLOCK_SIZE=4096,
            STORE_NORMED=True, QUANTIZE=False, READ2=False, STORE_NORMED2=False,
            QUANTIZE2=False, WRITE=store, EXTRA_UPDATE=False, launch_pdl=False,
            num_warps=16, enable_fp_fusion=False)
        return dst, out

    def read_norm(self, streams, read, gain):
        return self.launch(streams, read, gain)[1]

    def read_pair_norm(self, streams, first, second, first_gain, second_gain):
        return (self.read_norm(streams, first, first_gain),
                self.read_norm(streams, second, second_gain))

    def write_read_norm(self, streams, update, write, retention, read, gain):
        return self.launch(streams, read, gain, update, write, retention)

    def write(self, streams, update, write, retention):
        # The kernel always computes the next read. Discard it when the
        # next branch is not yet bound. No uninitialized gain or logit.
        return self.launch(streams, write, streams.new_ones(3072), update, write, retention)[0]
