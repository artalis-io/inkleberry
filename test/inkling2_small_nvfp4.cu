// SPDX-License-Identifier: Apache-2.0
// SM120a operator study only. No provider registration or fallback.
#include "kernels_common.cuh"
#include "../experimental/small/cuda/inkling2_small_fixed_gemm.cuh"
#include <cuda_fp4.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define IFN_TRY(call) do { const int err = (call); if (err) { \
    std::fprintf(stderr, "%s: %d\n", #call, err); std::exit(1); } } while (0)

constexpr int ifn_width = 4608;

#include "../experimental/small/cuda/inkling2_small_nvfp4_pack.cuh"
#include "../experimental/small/cuda/inkling2_small_nvfp4_gemm.cuh"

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

template<class T> static void ifn_dump(const T *ptr, size_t count) {
    std::vector<T> host(count);
    IFN_TRY(cudaMemcpy(host.data(), ptr, count*sizeof(T), cudaMemcpyDeviceToHost));
    IFN_TRY(std::fwrite(host.data(), sizeof(T), count, stdout) != count);
}

int main(int argc, char **argv) {
    const bool capture = argc > 4 && !std::strcmp(argv[argc-1], "--capture");
    if (capture) --argc;
    const bool accumulate = argc > 4 && !std::strcmp(argv[argc-1], "--accumulate");
    if (accumulate) --argc;
    if (argc != 4 && argc != 5) return 2;
    int plan = 0;
    if (argc == 5) {
        if (!std::strcmp(argv[4], "--fixed-128")) plan = 128;
        else if (!std::strcmp(argv[4], "--fixed-1024")) plan = 1024;
        else return 2;
    }
    const int n = std::atoi(argv[1]), k = std::atoi(argv[2]);
    if (n < 1 || n > 4096 || (k != 4608 && k != 2304)) return 2;
    const int parts = std::atoi(argv[3]);
    if (parts < 1 || parts > 4) return 2;
    if (capture && (accumulate || parts != 4 || n % 32)) return 2;
    // Separate scale matrices must start at complete 128-row tile boundaries.
    if (accumulate && (parts != 4 || n % 128)) return 2;
    if (capture) {
        cudaDeviceProp device{};
        IFN_TRY(cudaGetDeviceProperties(&device, 0));
        IFN_TRY(device.major != 12 || device.minor != 0 ||
                !std::strstr(device.name, "RTX PRO 6000 Blackwell Max-Q"));
    }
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
    ifn_small_nvfp4_gemm native;
    IFN_TRY(!native.prepare(handle, k, ifn_width, plan ? plan : padded, ws, xs));
    auto run = [&](int arm) {
        if (!arm) {
            ifn_expand<<<weights/2048,256>>>(w, s, half_w);
            ifn_cast<<<n*k/256,256>>>(x, half_x);
            IFN_TRY(!base.run(handle, n, half_w, half_x, y, nullptr));
        } else if (arm == 4) {
            // Same retile and pack as arm 1. Fold components into one FP32
            // matrix in order using the GEMM epilogue for the last three.
            ifn_retile<<<weights/4096,256>>>(s, ws, k);
            ifn_pack<<<(n*k/16+255)/256,256>>>(x, q, xs, k, n*k/16, parts);
            IFN_TRY(!native.accumulate(handle, n, k, w, q, xs, y, nullptr));
        } else {
            if (arm == 1) ifn_retile<<<weights/4096,256>>>(s, ws, k);
            if (arm <= 2) ifn_pack<<<(n*k/16+255)/256,256>>>(x, q, xs, k, n*k/16, parts);
            IFN_TRY(!native.run(handle, padded, w, q, y, nullptr));
            if (parts > 1)
                ifn_merge_parts<<<n*ifn_width/256,256>>>(y, n*ifn_width, parts);
        }
        IFN_TRY(cudaGetLastError());
    };
    // Expose full scale tiles and individual GEMMs before the in-place sum.
    if (capture) {
        IFN_TRY(plan != (n <= 128 ? 128 : 1024));
        IFN_TRY(n <= 128 ? !native.matches(k == ifn_width ? 15 : 16, 37) : !native.matches(24, 36));
        ifn_retile<<<weights/4096,256>>>(s, ws, k);
        ifn_pack<<<(n*k/16+255)/256,256>>>(x, q, xs, k, n*k/16, parts);
        IFN_TRY(cudaGetLastError());
        IFN_TRY(!native.run(handle, padded, w, q, y, nullptr));
        ifn_dump(q, padded*k/2);
        ifn_dump(xs, padded*k/16);
        ifn_dump(ws, weights/16);
        ifn_dump(y, padded*ifn_width);
        ifn_merge_parts<<<n*ifn_width/256,256>>>(y, n*ifn_width, parts);
        IFN_TRY(cudaGetLastError());
        ifn_dump(y, n*ifn_width);
    }
    cudaEvent_t start, stop;
    IFN_TRY(cudaEventCreate(&start));
    IFN_TRY(cudaEventCreate(&stop));
    for (int arm=0; !capture && arm<(accumulate ? 5 : 4); ++arm) {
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
