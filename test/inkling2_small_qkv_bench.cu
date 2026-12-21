// SPDX-License-Identifier: Apache-2.0
// Compare all FP32 outputs, then alternate timing order across banks larger than L2.
#include "kernels.hpp"
#include "../experimental/small/cuda/inkling2_small_qkv.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define IFN_CUDA_CHECK(expr) do { cudaError_t status = (expr); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status)); return 1; } } while (0)

namespace {
constexpr int banks = 8, cols = 4608, rows = 8192, elements = rows * cols;
__global__ void ifn_small_fill(__nv_bfloat16 *weights, float *input) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned bits = (i ^ (i >> 13)) * 0x9e3779b9u;
    bits ^= bits >> 16;
    weights[i] = __float2bfloat16(float(int(bits & 65535) - 32768) / 16384);
    if (i < 4 * cols)
        input[i] = float(int(bits >> 8) - 8388608) / 8388608;
}

template <int B>
int ifn_small_measure(const __nv_bfloat16 *weights, const float *input, float *out, bool check_only) {
    auto issue = [&](bool fused, int bank) {
        auto *q = weights + bank * elements;
        auto *k = q + 6144 * cols;
        auto *v = k + 1024 * cols;
        auto *key = out + B * 6144;
        auto *value = key + B * 1024;
        if (fused) {
            ifn_small_qkv_rows<B><<<2048,128>>>(q,k,v,input,out,key,value);
        } else {
            ifn_cuda::ifn_cuda_launch_bf16_linear(k,input,key,B,1024,cols,nullptr);
            ifn_cuda::ifn_cuda_launch_bf16_linear(v,input,value,B,1024,cols,nullptr);
            ifn_cuda::ifn_cuda_launch_bf16_linear(q,input,out,B,6144,cols,nullptr);
        }
    };
    std::vector<unsigned> a(rows*B), b(rows*B);
    for (int bank = 0; bank < banks; ++bank) {
        issue(false, bank);
        IFN_CUDA_CHECK(cudaMemcpy(a.data(),out,a.size()*4,cudaMemcpyDeviceToHost));
        IFN_CUDA_CHECK(cudaMemset(out,0xff,a.size()*4));
        issue(true, bank);
        IFN_CUDA_CHECK(cudaMemcpy(b.data(),out,b.size()*4,cudaMemcpyDeviceToHost));
        if (a != b) return 1;
    }
    std::printf("exact,%d,%d\n", B, banks);
    if (check_only) return 0;
    cudaEvent_t start, end;
    IFN_CUDA_CHECK(cudaEventCreate(&start));
    IFN_CUDA_CHECK(cudaEventCreate(&end));
    for (int sample = -4; sample < 20; ++sample) {
        for (int j = 0; j < 2; ++j) {
            const int fused = (sample+j+4)%2;
            IFN_CUDA_CHECK(cudaEventRecord(start));
            for (int step = 0; step < 64; ++step)
                issue(fused, step % banks);
            IFN_CUDA_CHECK(cudaEventRecord(end));
            IFN_CUDA_CHECK(cudaEventSynchronize(end));
            float ms = 0;
            IFN_CUDA_CHECK(cudaEventElapsedTime(&ms,start,end));
            if (sample >= 0)
                std::printf("%d,%d,%d,%.5f\n", B, sample, fused, ms*1000/64);
        }
    }
    IFN_CUDA_CHECK(cudaEventDestroy(start));
    IFN_CUDA_CHECK(cudaEventDestroy(end));
    return 0;
}
} // namespace

int main(int argc, char **) {
    __nv_bfloat16 *weights;
    float *input, *out;
    IFN_CUDA_CHECK(cudaMalloc(&weights,banks*elements*2));
    IFN_CUDA_CHECK(cudaMalloc(&input,4*cols*4));
    IFN_CUDA_CHECK(cudaMalloc(&out,4*rows*4));
    ifn_small_fill<<<banks*elements/256,256>>>(weights,input);
    IFN_CUDA_CHECK(cudaGetLastError());
    const bool check = argc > 1;
    const int failed = ifn_small_measure<1>(weights,input,out,check) ||
                       ifn_small_measure<2>(weights,input,out,check) ||
                       ifn_small_measure<4>(weights,input,out,check);
    IFN_CUDA_CHECK(cudaFree(weights));
    IFN_CUDA_CHECK(cudaFree(input));
    IFN_CUDA_CHECK(cudaFree(out));
    return failed;
}
