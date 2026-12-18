// SPDX-License-Identifier: Apache-2.0
#pragma once

// cuBLASLt 128 x 4 scale tiles, with 32 groups of four rows.
__device__ static int ifn_scale_index(int block, int k) {
    const int stride = k / 16, row = block / stride, col = block % stride;
    return (row / 128 * (stride / 4) + col / 4) * 512 +
           (row % 32) * 16 + (row / 32 % 4) * 4 + col % 4;
}

__global__ void ifn_retile(const uint8_t *src, uint8_t *dst, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[ifn_scale_index(i, k)] = src[i];
}

// Use a fixed power-of-two outer multiplier so no row depends on a neighbour.
__global__ void ifn_pack(const float *x, uint8_t *bits, uint8_t *scales, int k, int blocks, int parts,
                         const int *order = nullptr, int top = 1, int padded = 0, int *invalid = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = k / 16;
    if (i >= blocks) {
        const int tail = (parts-1)*blocks+i;
        if (tail < padded*stride) {
            reinterpret_cast<uint64_t *>(bits)[tail] = 0;
            scales[ifn_scale_index(tail, k)] = 0;
        }
        return;
    }
    const int src = order ? (order[i / stride] / top) * stride + i % stride : i;
    float2 v[8];
    for (int j = 0; j < 8; ++j) v[j] = reinterpret_cast<const float2 *>(x)[8*src+j];
    if (invalid) {
        bool bad = false;
        for (auto pair : v)
            bad |= !(fabsf(pair.x) <= 168.f && fabsf(pair.y) <= 168.f);
        if (bad) atomicExch(invalid, 1);
    }
    float outer = 16.f;
    for (int part = 0; part < parts; ++part, outer *= 8.f) {
        float peak = 0;
        for (auto pair : v) peak = fmaxf(peak, fmaxf(fabsf(pair.x), fabsf(pair.y)));
        const __nv_fp8_e4m3 scale(peak * (outer/6.f));
        const int index = part*blocks+i;
        scales[ifn_scale_index(index, k)] = scale.__x;
        const float gain = scale.__x ? outer / float(scale) : 0.f;
        uint64_t packed = 0;
        for (int j = 0; j < 8; ++j) {
            const auto pair = make_float2(v[j].x * gain, v[j].y * gain);
            const uint8_t code = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
            packed |= uint64_t(code) << (8*j);
            if (part+1 < parts) {
                const auto decoded = __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(code));
                v[j].x -= decoded.x * (float(scale)/outer);
                v[j].y -= decoded.y * (float(scale)/outer);
            }
        }
        reinterpret_cast<uint64_t *>(bits)[index] = packed;
    }
}
