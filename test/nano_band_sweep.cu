/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private synthetic geometry trial. Use the retained kernel as the bit oracle. */
#include "engine/device_cuda.h"
#include "bf16_band.cuh"
#include "ordered_argmax.cuh"
#include <algorithm>
#include <cstdio>

namespace ifn_cuda {
struct ifn_result {
    float out[262144], residual[9216];
    unsigned invalid, ids[256];
    ifn_maximum partial[65536];
};
struct ifn_fixture {
    alignas(128) unsigned words[32 * 8192 * 12 * 97];
    unsigned index[32 * 8192 * 12];
    float4 x[768];
    float rows[9216], factors[6];
    ifn_result ref, trial;
    unsigned bad;
};

// One raw group per 32. Both forms begin on 128-byte boundaries.
static __global__ void ifn_init(ifn_fixture *f, unsigned groups) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    unsigned offset = g * 96 + (g / 32) * 32;
    bool raw = g % 32 == 31;
    f->index[g] = offset | unsigned(raw);
    for (unsigned j = 0; j < (raw ? 128u : 96u); ++j) {
        unsigned v = (g * 2654435761u + 17u * j) ^ (j * 65537u);
        f->words[offset+j] = raw ? (v & 0x807f807fu) | 0x3e003e00u : v;
    }
    if (g < 768) f->x[g] = make_float4(0.75f, float(int(g%11)-5), -0.625f, float(g)/1024);
    if (g < 9216) f->rows[g] = float(int(g%17)-8) / 32;
    if (g < 6) f->factors[g] = float(g+1)/8;
}

template<unsigned R, unsigned G, unsigned U, bool V, bool Pick>
static __global__ void ifn_band_trial(const unsigned *index, const unsigned *payload,
                                       const float4 *input, ifn_result *out, unsigned base,
                                       bool round, const float *rows, const float *factors) {
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned row = (blockIdx.x * (blockDim.x / 32) + warp) * R;
    float acc[R] = {};
#pragma unroll (U)
    for (unsigned j = 0; j < G; ++j) {
        float4 x = input[j*64 + lane*2], y = input[j*64 + lane*2+1];
#pragma unroll
        for (unsigned r = 0; r < R; ++r) {
            unsigned g = (row+r)*G+j;
            uint4 v;
            if (V && (index[g]&1))
                v = reinterpret_cast<const uint4 *>(payload + (index[g]&~1u))[lane];
            else
                v = ifn_read_band(index, payload, g, lane);
            unsigned words[] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
                float4 a = k ? y : x;
                unsigned lo = words[2*k], hi = words[2*k+1];
                acc[r] = __fmaf_rn(__uint_as_float(lo << 16), a.x, acc[r]);
                acc[r] = __fmaf_rn(__uint_as_float(lo & 0xffff0000u), a.y, acc[r]);
                acc[r] = __fmaf_rn(__uint_as_float(hi << 16), a.z, acc[r]);
                acc[r] = __fmaf_rn(__uint_as_float(hi & 0xffff0000u), a.w, acc[r]);
            }
        }
    }
    ifn_maximum best = {-CUDART_INF_F, 262144};
#pragma unroll
    for (unsigned r = 0; r < R; ++r) {
        float a = acc[r];
        for (unsigned d=16; d; d>>=1)
            a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, d));
        unsigned id = base+row+r;
        if constexpr (Pick) {
            if (isfinite(a)) ifn_keep_first(best, a, id);
            else best = {CUDART_INF_F, 262144};
        } else {
            float y = round ? __bfloat162float(__float2bfloat16_rn(a)) : a;
            if (!lane) out->out[id] = y;
            if constexpr (G == 6) {
                y = __shfl_sync(0xffffffffu, y, 0);
                if (lane < 3) {
                    unsigned k = lane*3072+id;
                    float v = __fmaf_rn(factors[2*lane], y+0.0f, rows[k]*factors[2*lane+1]);
                    out->residual[k] = __bfloat162float(__float2bfloat16_rn(v));
                    if (!isfinite(out->residual[k])) atomicOr(&out->invalid, 1u);
                }
            }
        }
    }
    if constexpr (Pick) {
        __shared__ ifn_maximum partial[4];
        if (!lane) partial[warp] = best;
        __syncthreads();
        if (!threadIdx.x) {
            for (unsigned i=1; i<blockDim.x/32; ++i)
                ifn_keep_first(best, partial[i].value, partial[i].index);
            out->partial[base/(R*(blockDim.x/32))+blockIdx.x] = best;
        }
    }
}

static __global__ void ifn_finish(ifn_result *out, unsigned n) {
    ifn_maximum best = {-CUDART_INF_F, 262144};
    for (unsigned i = threadIdx.x; i<n; i+=256)
        ifn_keep_first(best, out->partial[i].value, out->partial[i].index);
    if (!threadIdx.x && out->invalid) best = {CUDART_INF_F, 262144};
    ifn_max_block(best, 262144, &out->invalid);
}

static __global__ void ifn_compare(ifn_fixture *f, unsigned n, bool write) {
    unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if ((i<n && __float_as_uint(f->ref.out[i]) != __float_as_uint(f->trial.out[i])) ||
        (write && i<9216 && __float_as_uint(f->ref.residual[i]) != __float_as_uint(f->trial.residual[i])) ||
        (!i && f->ref.invalid != f->trial.invalid))
        atomicOr(&f->bad, 1u);
}

template<unsigned N, unsigned R, unsigned T, unsigned U, bool V, bool Pick>
static void ifn_launch(ifn_fixture *f, cudaStream_t s, bool verify=false) {
    constexpr unsigned G = N == 3072 ? 6 : 12, tile = N == 262144 ? 8192 : N;
    constexpr unsigned width = R*(T/32);
    static_assert(tile % width == 0);
    auto *out = R == 1 && !V && !Pick ? &f->ref : &f->trial;
    if (N == 262144) cudaMemsetAsync(&out->invalid, 0, sizeof(unsigned), s);
    for (unsigned i=0; i<32; ++i) {
        unsigned base = N == 262144 ? i*tile : 0;
        auto idx = f->index + (N == 18528 ? i%4 : i)*tile*G;
        if constexpr (R == 1 && !V && !Pick)
            ifn_band_gemv<U,G,G==6><<<tile/4,128,0,s>>>(idx,f->words,f->x,out->out+base,
                N!=262144,f->rows,f->factors,&out->invalid,out->residual);
        else
            ifn_band_trial<R,G,U,V,Pick><<<tile/width,T,0,s>>>(idx,f->words,f->x,out,base,
                N!=262144,f->rows,f->factors);
        if constexpr (N != 262144 && (R != 1 || V)) {
            if (verify) {
                ifn_band_gemv<G,G,G==6><<<tile/4,128,0,s>>>(idx,f->words,f->x,f->ref.out,
                    true,f->rows,f->factors,&f->ref.invalid,f->ref.residual);
                ifn_compare<<<(N+255)/256+36,256,0,s>>>(f,N,N==3072);
            }
        }
    }
    if constexpr (Pick)
        ifn_finish<<<1,256,0,s>>>(out,N/width);
    else if constexpr (N == 262144) {
        ifn_argmax_parts<<<256,256,0,s>>>(out->out,N,out->ids);
        ifn_argmax_finish<true><<<1,256,0,s>>>(out->out,N,out->ids,256,&out->invalid);
    }
}

struct ifn_run {
    ifn_fixture *f;
    cudaStream_t s;
    cudaEvent_t a, b;
};

template<unsigned N, unsigned R, unsigned T, unsigned U, bool V, bool Pick=false>
static int ifn_measure(ifn_run run) {
    auto [f,s,a,b] = run;
    auto launch = ifn_launch<N,R,T,U,V,Pick>;
    launch(f,s,true);
    ifn_compare<<<(N+255)/256+36,256,0,s>>>(f,Pick ? 0 : N,N==3072);
    unsigned bad = 1;
    if (cudaGetLastError() || cudaMemcpyAsync(&bad,&f->bad,4,cudaMemcpyDeviceToHost,s) ||
        cudaStreamSynchronize(s) || bad) return 1;
    float us[7];
    for (float &v : us) {
        if (cudaEventRecord(a,s)) return 1;
        for (int i=0; i<6; ++i) launch(f,s,false);
        if (cudaGetLastError() || cudaEventRecord(b,s) || cudaEventSynchronize(b) ||
            cudaEventElapsedTime(&v,a,b)) return 1;
        v *= 1000.f/6;
    }
    std::sort(us,us+7);
    std::printf("%u %u %u %u %d %d %.3f %.3f %.3f\n",N,R,T,U,V,Pick,us[3],us[0],us[6]);
    return 0;
}

template<unsigned N, unsigned R, unsigned T, bool V>
static int ifn_case(ifn_run run) {
    constexpr unsigned full = N == 3072 ? 6 : 12;
    return ifn_measure<N,R,T,full,V>(run) || ifn_measure<N,R,T,full/3,V>(run) ||
        (N==262144 && (ifn_measure<N,R,T,4,V,true>(run) || ifn_measure<N,R,T,12,V,true>(run)));
}

static int ifn_faults(ifn_run r) {
    auto *f = r.f;
    for (unsigned i=0; i<3; ++i) {
        if (cudaMemsetAsync(f->x,i==1 ? 255 : 0,sizeof(f->x),r.s)) return 1;
        ifn_launch<262144,2,128,4,true,true>(f,r.s);
        if (i==2) {
            if (cudaMemsetAsync(&f->trial.invalid,1,4,r.s)) return 1;
            ifn_finish<<<1,256,0,r.s>>>(&f->trial,32768);
        }
        unsigned pick = 262145;
        if (cudaGetLastError() || cudaMemcpyAsync(&pick,&f->trial.invalid,4,cudaMemcpyDeviceToHost,r.s) ||
            cudaStreamSynchronize(r.s) || pick != (i ? 262144u : 0u)) return 1;
    }
    return 0;
}

template<unsigned N>
static int ifn_sweep(ifn_run run) {
    constexpr unsigned U = N == 3072 ? 6 : N == 18528 ? 12 : 4;
    auto baseline = ifn_measure<N,1,128,U,false>;
    if (cudaMemsetAsync(&run.f->ref.invalid,0,4,run.s)) return 1;
    ifn_launch<N,1,128,U,false,false>(run.f,run.s);
    if (cudaMemcpyAsync(&run.f->trial,&run.f->ref,sizeof(ifn_result),cudaMemcpyDeviceToDevice,run.s))
        return 1;
    return baseline(run) || ifn_measure<N,1,128,U,true>(run) ||
        ifn_case<N,2,64,false>(run) || ifn_case<N,2,128,false>(run) ||
        ifn_case<N,4,64,false>(run) || ifn_case<N,4,128,false>(run) ||
        ifn_case<N,2,64,true>(run) || ifn_case<N,2,128,true>(run) ||
        ifn_case<N,4,64,true>(run) || ifn_case<N,4,128,true>(run) || baseline(run);
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    ifn_run r{};
    int failed = b.enter(b.context,0,&scope) || b.stream_create(b.context,&s) ||
        b.allocate(b.context,&storage,sizeof(ifn_fixture)) || cudaEventCreate(&r.a) || cudaEventCreate(&r.b);
    if (!failed) {
        r.s = static_cast<cudaStream_t>(s);
        r.f = static_cast<ifn_fixture *>(storage);
        ifn_init<<<12288,256,0,r.s>>>(r.f,32*8192*12);
        failed = cudaGetLastError() || cudaMemsetAsync(&r.f->bad,0,4,r.s) ||
            cudaMemsetAsync(&r.f->ref,0,sizeof(ifn_result),r.s) ||
            ifn_sweep<18528>(r) || ifn_sweep<262144>(r) || ifn_sweep<3072>(r) || ifn_faults(r);
    }
    if (s && b.sync(b.context,s)) failed = 1;
    if (r.a && cudaEventDestroy(r.a)) failed = 1;
    if (r.b && cudaEventDestroy(r.b)) failed = 1;
    if (storage && b.release(b.context,storage)) failed = 1;
    if (s && b.stream_destroy(b.context,s)) failed = 1;
    if (scope.device >= 0 && b.leave(b.context,&scope)) failed = 1;
    return failed;
}
