// SPDX-License-Identifier: Apache-2.0
// Each warp owns four adjacent outputs for sixteen prompt rows. Keep
// the scalar dispatcher's eight consecutive products per lane and its
// reduction tree. Reuse an FP32 activation vector across all four dots.
__global__ void __launch_bounds__(128)
ifn_small_dense_tile(const __nv_bfloat16 *__restrict__ weights, const float *__restrict__ input,
                     float *__restrict__ output, int rows, int cols) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 16 + (threadIdx.x / 32) * 4;
    const int base = blockIdx.y * 16;
    float sums[4][16] = {};
    for (int v = lane; v < cols / 8; v += 32) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = __ldg(reinterpret_cast<const uint4 *>(weights + (row + i) * cols) + v);
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const auto *x = reinterpret_cast<const float4 *>(input + (base + b) * cols + v * 8);
            const float4 pair[2] = {__ldg(x), __ldg(x + 1)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto *values = reinterpret_cast<const __nv_bfloat16 *>(&w[i]);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sums[i][b] = fmaf(__bfloat162float(values[j]),
                                      reinterpret_cast<const float *>(pair)[j], sums[i][b]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const float sum = ifn_cuda::ifn_cuda_warp_sum(sums[i][b]);
            if (lane == 0)
                output[(base + b) * rows + row + i] = sum;
        }
    }
}
