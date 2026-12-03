#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
"""Slow exact-rational software model of the singleton NVFP4 reduction (diagnostics only)."""
from fractions import Fraction
import math
from projection_reference import FP4, scale


def rounded(value, bits, minimum):
    """Round a rational to binary precision, ties to even, including subnormals."""
    value = Fraction(value)
    if not value:
        return 0.0
    n, d = abs(value.numerator), value.denominator
    exponent = n.bit_length() - d.bit_length()
    below = n < d << exponent if exponent >= 0 else n << -exponent < d
    if below:
        exponent -= 1
    power = max(exponent - bits + 1, minimum)
    if power >= 0:
        d <<= power
    else:
        n <<= -power
    q, remainder = divmod(n, d)
    q += 2*remainder > d or (2*remainder == d and q % 2 == 1)
    return math.copysign(math.ldexp(float(q), power), value)


def row(packed, scales, inputs, alpha):
    """Match 16-thread B1 block order; also remove ONLY FP32 accumulation rounding."""
    if len(inputs) % 256 or len(packed)*2 != len(inputs) or len(scales)*16 != len(inputs):
        raise ValueError('unsupported singleton geometry')
    lanes = [0.0]*16
    blocks = []
    def half(v):
        result = rounded(v, 11, -24)
        if abs(result) > 65504:
            raise ValueError('FP16 overflow in software model')
        return result
    def single(v):
        return rounded(v, 24, -149)
    for lane in range(16):
        for block in range(lane, len(scales), 16):
            q = []
            for byte in packed[block*8:(block+1)*8]:
                q.extend((FP4[byte & 15], FP4[byte >> 4]))
            x = inputs[block*16:(block+1)*16]
            subtotal = []
            for channel in range(2):
                p0 = half(Fraction(q[channel])*x[channel])
                p1 = half(Fraction(q[2+channel])*x[2+channel])
                for offset in [4, 8, 12]:
                    p0 = half(Fraction(q[offset+channel])*x[offset+channel]+Fraction(p0))
                    p1 = half(Fraction(q[offset+2+channel])*x[offset+2+channel]+Fraction(p1))
                subtotal.append(half(Fraction(p0)+Fraction(p1)))
            term = Fraction(subtotal[0])+Fraction(subtotal[1])
            term *= Fraction(scale(scales[block]))
            blocks.append(float(term))
            lanes[lane] = single(term+Fraction(lanes[lane]))
    for offset in [8, 4, 2, 1]:
        lanes = [single(Fraction(lanes[i])+Fraction(lanes[i ^ offset])) for i in range(16)]
    return single(Fraction(lanes[0])*Fraction(alpha)), math.fsum(blocks)*alpha
