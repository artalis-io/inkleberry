// SPDX-License-Identifier: Apache-2.0
// Test-only, multi-row Small prefill. The cache owns the original weight
// bytes. All scratch below is private to the projection stream.
#include "inkling2_small_nvfp4_pack.cuh"

__device__ static float ifn_native_sum(const float *y, int i, int stride) {
    float sum = y[i];
    sum += y[i + stride] * 0.125f;
    sum += y[i + 2 * stride] * 0.015625f;
    return sum + y[i + 3 * stride] * 0.001953125f;
}

__global__ void ifn_native_activate(const float *y, float *h, int values, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = ifn_native_sum(y, 2*i, values) * scale;
    const float u = ifn_native_sum(y, 2*i+1, values) * scale;
    const float e = expf(-fabsf(g));
    const float sigmoid = g >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    h[i] = (4.0f * tanhf(g / 4.0f)) * sigmoid * (25.0f * tanhf(u / 25.0f));
}

__global__ void ifn_native_scatter(const float *y, const int *idx, float *out, float scale) {
    constexpr int width = ifn_small_width;
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[idx[row]*width+i] = ifn_native_sum(y, row*width+i, gridDim.x*width) * scale;
}

static cudaError_t ifn_native_range(ifn_small_cuda_work *work, int first, int picks) {
    constexpr int C = ifn_small_width, F = ifn_small_intermediate;
    constexpr int parts = 4, limit = IFN_SMALL_PROMPT_ROWS / parts;
    auto *p = work->prompt;
    const auto stream = work->stream;
    // Alias only the inactive FP16 temporaries. One expert tile at a
    // time, no new VRAM reservation and no persistent unpacked weights.
    // A complete four-plane tile must also cover whole 128-column scale blocks.
    static_assert(limit*parts == IFN_SMALL_PROMPT_ROWS && limit*parts % 128 == 0);
    static_assert(limit*parts*C*sizeof(float) <= sizeof(p->up));
    static_assert((C+limit*parts)*C/16 <= sizeof(p->tc_weights));
    static_assert(limit*parts*C/2 + limit*F*sizeof(float) <= sizeof(p->tc_rows));
    auto *ws = reinterpret_cast<uint8_t *>(p->tc_weights);
    auto *xs = ws + C*C/16;
    auto *q = reinterpret_cast<uint8_t *>(p->tc_rows);
    auto *h = reinterpret_cast<float *>(q + limit*parts*C/2);
    if (!work->native_ready) {
        if (!work->native[0].prepare(work->lt, C, C, 128, ws, xs) ||
            !work->native[1].prepare(work->lt, F, C, 128, ws, xs))
            return cudaErrorNotSupported;
#ifdef IFN_SMALL_NVFP4X4_WIDE
        // Pin both shape classes to the zero-workspace plans checked on SM120.
        for (int down = 0; down < 2; ++down) {
            auto &wide = work->native_wide[down];
            if (!work->native[down].matches(down ? 16 : 15, 37) ||
                !wide.prepare(work->lt, down ? F : C, C, 1024, ws, xs) || !wide.matches(24, 36))
                return cudaErrorNotSupported;
        }
#endif
        IFN_SMALL_CUDA_TRY(cudaMemsetAsync(&p->native_invalid, 0, sizeof(int), stream));
        work->native_ready = true;
    }
    const int end = first + picks;
    while (first < end) {
        const int id = work->ids[work->order[first]];
        int stop = first + 1;
        while (stop < end && work->ids[work->order[stop]] == id)
            ++stop;
        if (id < 0 || id >= ifn_small_router_experts || stop-first > work->pending_rows)
            return cudaErrorInvalidValue;
        const auto &slot = work->native_slots[work->pending_layer][id];
        if (!slot.nvfp4 || !slot.up || !slot.down || !slot.up_scales || !slot.down_scales)
            return cudaErrorInvalidValue;
        while (first < stop) {
            const int n = stop-first < limit ? stop-first : limit;
            const int padded = (parts*n+15)/16*16;
            const int *idx = p->order + first;
            auto *plans = work->native;
#ifdef IFN_SMALL_NVFP4X4_WIDE
            // The crossover is in logical routed rows, before four-plane packing.
            if (n > 128)
                plans = work->native_wide;
#endif
            for (int down = 0; down < 2; ++down) {
                const int k = down ? F : C;
                const int blocks = n*k/16;
                ifn_retile<<<C*k/4096, 256, 0, stream>>>(down ? slot.down_scales : slot.up_scales, ws, k);
                ifn_pack<<<(blocks+(padded-parts*n)*k/16+255)/256, 256, 0, stream>>>(
                    down ? h : p->input, q, xs, k, blocks, parts, down ? nullptr : idx, ifn_small_router_top,
                    padded, &p->native_invalid);
                IFN_SMALL_CUDA_TRY(cudaGetLastError());
                if (!plans[down].run(work->lt, padded, down ? slot.down : slot.up, q, p->up, stream))
                    return cudaErrorUnknown;
                if (!down)
                    ifn_native_activate<<<n*F/256, 256, 0, stream>>>(p->up, h, n*C, slot.up_outer);
                else
                    ifn_native_scatter<<<n, 256, 0, stream>>>(p->up, idx, p->output, slot.down_outer);
                IFN_SMALL_CUDA_TRY(cudaGetLastError());
            }
            first += n;
        }
    }
    work->tc_picks += picks;
    return cudaSuccess;
}
