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
