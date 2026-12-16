// SPDX-License-Identifier: Apache-2.0
// SM120a operator study only. No provider registration or fallback.
#include "kernels_common.cuh"
#include "inkling2_small_fixed_gemm.cuh"
#include <cuda_fp4.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define IFN_TRY(call) do { const int err = (call); if (err) { \
    std::fprintf(stderr, "%s: %d\n", #call, err); std::exit(1); } } while (0)

constexpr int ifn_width = 4608;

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
__global__ void ifn_pack(const float *x, uint8_t *bits, uint8_t *scales, int k, int blocks, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks) return;
    float2 v[8];
    for (int j = 0; j < 8; ++j) v[j] = reinterpret_cast<const float2 *>(x)[8*i+j];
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

__global__ void ifn_merge_parts(float *y, int values, int parts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = y[i];
    float factor = 1.f;
    for (int j = 1; j < parts; ++j) {
        factor *= 0.125f;
        sum += y[i+j*values] * factor;
    }
    y[i] = sum;
}

__global__ void ifn_expand(const uint8_t *w, const uint8_t *s, __half *dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    __half2 h[4];
    ifn_cuda::ifn_cuda_cvt_e2m1x8_to_half2x4(reinterpret_cast<const uint32_t *>(w)[i], h[0], h[1], h[2], h[3]);
    const auto scale = __float2half2_rn(ifn_cuda::ifn_cuda_cvt_e4m3_to_float(s[i / 2]));
    for (auto &v : h) v = __hmul2(v, scale);
    uint4 word;
    memcpy(&word, h, sizeof(word));
    reinterpret_cast<uint4 *>(dst)[i] = word;
}

__global__ void ifn_cast(const float *x, __half *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = __float2half_rn(x[i]);
}

template<class T> static T *ifn_buffer(size_t count, bool input=false) {
    T *ptr;
    IFN_TRY(cudaMalloc(&ptr, count*sizeof(T)));
    IFN_TRY(cudaMemset(ptr, 0, count*sizeof(T)));
    if (input) {
        std::vector<T> host(count);
        IFN_TRY(std::fread(host.data(), sizeof(T), count, stdin) != count);
        IFN_TRY(cudaMemcpy(ptr, host.data(), count*sizeof(T), cudaMemcpyHostToDevice));
    }
    return ptr;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    const int n = std::atoi(argv[1]), k = std::atoi(argv[2]);
    if (n < 1 || n > 4096 || (k != 4608 && k != 2304)) return 2;
    const int parts = std::atoi(argv[3]);
    if (parts < 1 || parts > 4) return 2;
    const int padded = (parts*n+15)/16*16, weights = ifn_width*k;
    auto *w = ifn_buffer<uint8_t>(weights/2, true);
    auto *s = ifn_buffer<uint8_t>(weights/16, true);
    auto *x = ifn_buffer<float>(n*k, true);
    IFN_TRY(std::getc(stdin) != EOF);
    auto *ws = ifn_buffer<uint8_t>(weights/16);
    auto *xs = ifn_buffer<uint8_t>((parts*n+127)/128*128*k/16);
    auto *q = ifn_buffer<uint8_t>(padded*k/2);
    auto *half_w = ifn_buffer<__half>(weights);
    auto *half_x = ifn_buffer<__half>(n*k);
    auto *y = ifn_buffer<float>(padded*ifn_width);
    cublasLtHandle_t handle;
    IFN_TRY(cublasLtCreate(&handle));
    ifn_small_fixed_gemm base;
    IFN_TRY(!base.prepare(handle, ifn_width, k) || base.id != 67);
    cublasLtMatmulDescOpaque_t op{};
    cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
    const auto trans = CUBLAS_OP_T;
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    IFN_TRY(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    IFN_TRY(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    IFN_TRY(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    IFN_TRY(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    IFN_TRY(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws)));
    IFN_TRY(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs)));
    IFN_TRY(cublasLtMatrixLayoutInit(&a, CUDA_R_4F_E2M1, k, ifn_width, k));
    IFN_TRY(cublasLtMatrixLayoutInit(&b, CUDA_R_4F_E2M1, k, padded, k));
    IFN_TRY(cublasLtMatrixLayoutInit(&c, CUDA_R_32F, ifn_width, padded, ifn_width));
    cublasLtMatmulPreferenceOpaque_t pref{};
    cublasLtMatmulHeuristicResult_t choice{};
    int count = 0;
    IFN_TRY(cublasLtMatmulPreferenceInit(&pref));
    IFN_TRY(cublasLtMatmulAlgoGetHeuristic(handle, &op, &a, &b, &c, &c, &pref, 1, &choice, &count));
    IFN_TRY(count != 1 || choice.state || choice.workspaceSize);
    const float alpha = 1.f/16.f, zero = 0;
    auto run = [&](int arm) {
        if (!arm) {
            ifn_expand<<<weights/2048,256>>>(w, s, half_w);
            ifn_cast<<<n*k/256,256>>>(x, half_x);
            IFN_TRY(!base.run(handle, n, half_w, half_x, y, nullptr));
        } else {
            if (arm == 1) ifn_retile<<<weights/4096,256>>>(s, ws, k);
            if (arm <= 2) ifn_pack<<<(n*k/16+255)/256,256>>>(x, q, xs, k, n*k/16, parts);
            IFN_TRY(cublasLtMatmul(handle, &op, &alpha, w, &a, q, &b, &zero, y, &c, y, &c,
                                  &choice.algo, nullptr, 0, nullptr));
            if (parts > 1)
                ifn_merge_parts<<<n*ifn_width/256,256>>>(y, n*ifn_width, parts);
        }
        IFN_TRY(cudaGetLastError());
    };
    cudaEvent_t start, stop;
    IFN_TRY(cudaEventCreate(&start));
    IFN_TRY(cudaEventCreate(&stop));
    for (int arm=0; arm<4; ++arm) {
        run(arm);
        std::vector<float> out(n*ifn_width);
        IFN_TRY(cudaMemcpy(out.data(), y, out.size()*sizeof(float), cudaMemcpyDeviceToHost));
        IFN_TRY(std::fwrite(out.data(), sizeof(float), out.size(), stdout) != out.size());
        float us[11];
        for (auto &sample : us) {
            IFN_TRY(cudaEventRecord(start));
            for (int j=0; j<32; ++j) run(arm);
            IFN_TRY(cudaEventRecord(stop));
            IFN_TRY(cudaEventSynchronize(stop));
            IFN_TRY(cudaEventElapsedTime(&sample, start, stop));
            sample *= 1000.f/32;
        }
        for (float sample : us) std::fprintf(stderr, "%.4f ", sample);
        std::fprintf(stderr, "\n");
    }
    IFN_TRY(cudaEventDestroy(start));
    IFN_TRY(cudaEventDestroy(stop));
    IFN_TRY(cublasLtDestroy(handle));
    for (void *buf : std::vector<void *>{w,s,x,ws,xs,q,half_w,half_x,y}) IFN_TRY(cudaFree(buf));
    return 0;
}
