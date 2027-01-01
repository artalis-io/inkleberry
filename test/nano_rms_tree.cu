/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Independent FP64 oracle and serial FP32 comparison for the B1 image. */
#include "engine/device_cuda.h"
#include "ordered_residual.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
struct ifn_fixture {
    alignas(16) float rows[9216], input[3072], out[3072], paired[2][3072];
    float sum, squares;
    uint16_t scale[3072], bias[3072], factors[6];
};

// The prepared mixture is already rounded by the host oracle. Probe the
// reduction before the reciprocal and final BF16 round can hide drift.
static __global__ void ifn_probe(ifn_fixture *f, unsigned width, bool layer) {
    __shared__ float mean;
    if (layer) {
        float s = ifn_tree_row<false>(f->input, width, 0);
        if (!threadIdx.x) {
            f->sum = s;
            mean = s / float(width);
        }
        __syncthreads();
    }
    float q = ifn_tree_row<true>(f->input, width, layer ? mean : 0);
    if (!threadIdx.x)
        f->squares = q;
}

// Direct round-to-nearest-even in the BF16 normal range used by the
// finite fixtures. Do not double round through an intermediate float.
static float ifn_nearest(double x) {
    if (!x || !std::isfinite(x)) return float(x);
    int power = std::max(-133, std::ilogb(std::fabs(x)) - 7);
    return float(std::ldexp(std::nearbyint(std::ldexp(x, -power)), power));
}

struct ifn_error {
    double serial = 0, tree = 0, peak_serial = 0, peak_tree = 0;
    unsigned wins = 0, losses = 0;
    void add(double exact, float a, float b) {
        double left = std::fabs(a-exact), right = std::fabs(b-exact);
        serial += left;
        tree += right;
        peak_serial = std::max(peak_serial,left);
        peak_tree = std::max(peak_tree,right);
        wins += right < left;
        losses += right > left;
    }
    bool check(const char *name) const {
        std::printf(" %s mae %.10g %.10g max %.10g %.10g better %u worse %u\n", name,
                    serial/512, tree/512, peak_serial, peak_tree, wins, losses);
        return std::isfinite(tree) && tree <= serial && peak_tree <= peak_serial;
    }
};

static bool ifn_test(ifn_fixture &h, ifn_fixture *d, cudaStream_t s, unsigned n,
                     bool layer, bool mix) {
    ifn_error sum, squares;
    unsigned serial_misses = 0, tree_misses = 0;
    unsigned seed = 17;
    float eps = layer ? 1e-6f : 1e-5f;
    std::fill_n(h.scale, n, 0x3f80);
    std::fill_n(h.bias, n, 0);
    // First branch reads three nonzero factors, second reads only row zero.
    h.factors[0]=0x3f00; h.factors[1]=0x3e80; h.factors[2]=0x3e00;
    h.factors[3]=0x3f80; h.factors[4]=0; h.factors[5]=0;
    for (unsigned r=0; r<517; ++r) {
        for (unsigned i=0; i<3*3072; ++i) {
            seed = 1664525u * seed + 1013904223u;
            float v = std::ldexp(float(int(seed >> 8)-8388608), -23 + int(seed%13)-6);
            if (r==512) v = 0;
            if (r==513) v = 4;
            if (r>=514) v = i ? 0 : r==514 ? NAN : r==515 ? INFINITY : 0x1p100f;
            h.rows[i] = mix ? ifn_nearest(v) : v;
        }
        for (unsigned i=0; i<n; ++i) {
            float x = h.rows[i];
            if (mix)
                x = ifn_nearest(std::fma(0.125f,h.rows[6144+i],
                                std::fma(0.25f,h.rows[3072+i],0.5f*x)));
            h.input[i] = x;
        }
        if (cudaMemcpyAsync(d,&h,sizeof h,cudaMemcpyHostToDevice,s)) return false;
        ifn_probe<<<1,mix ? 256 : 128,0,s>>>(d,n,layer);
        if (mix) {
            ifn_mix_rms<<<1,256,0,s>>>(d->rows,d->factors,d->scale,eps,d->out);
            ifn_mix_rms_pair<<<2,256,0,s>>>(d->rows,d->factors,d->scale,d->paired[0],
                                            d->factors+3,d->scale,d->paired[1],eps);
            ifn_rms_row<<<1,256,0,s>>>(d->rows,d->scale,n,eps,d->input);
        } else if (layer) {
            ifn_normalize_row<<<1,128,0,s>>>(d->input,d->scale,d->bias,n,eps,d->out);
        } else {
            ifn_rms_row<<<1,128,0,s>>>(d->input,d->scale,n,eps,d->out);
        }
        if (cudaGetLastError() || cudaMemcpyAsync(&h.out,&d->out,
                offsetof(ifn_fixture,scale)-offsetof(ifn_fixture,out),cudaMemcpyDeviceToHost,s) ||
            cudaStreamSynchronize(s)) return false;
        if (mix) {
            float other[3072];
            if (cudaMemcpyAsync(other,d->input,sizeof other,cudaMemcpyDeviceToHost,s) ||
                cudaStreamSynchronize(s) || std::memcmp(h.paired[0],h.out,sizeof h.out) ||
                std::memcmp(h.paired[1],other,sizeof other)) return false;
        }
        if (r>=514) {
            for (unsigned i=0; i<n; ++i)
                if (std::isfinite(h.out[i])) return false;
            continue;
        }
        double center = 0, q = 0;
        float mean = 0, sq = 0;
        if (layer) {
            for (unsigned i=0; i<n; ++i) {
                center += h.input[i];
                mean += h.input[i];
            }
            if (r<512) sum.add(center,mean,h.sum);
            center /= n;
            mean /= float(n);
        }
        for (unsigned i=0; i<n; ++i) {
            double x = h.input[i]-center;
            q += x*x;
            float y = h.input[i]-mean;
            volatile float term = y*y;
            sq += term;
        }
        if (r<512) squares.add(q,sq,h.squares);
        double inv = 1.0/std::sqrt(q/n+eps);
        float serial = 1.0f/std::sqrt(sq/float(n)+eps);
        for (unsigned i=0; i<n; ++i) {
            float exact = ifn_nearest((h.input[i]-center)*inv);
            float left = ifn_nearest((h.input[i]-mean)*serial);
            if (!std::isfinite(h.out[i]) || (r>=512 && h.out[i]!=exact)) return false;
            serial_misses += exact != left;
            tree_misses += exact != h.out[i];
        }
    }
    std::printf("%s %u BF16 misses %u %u\n",mix?"mix":layer?"layer":"rms",n,serial_misses,tree_misses);
    bool ok = !layer || sum.check("sum");
    return squares.check("squares") && ok && tree_misses<=serial_misses;
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto h = std::make_unique<ifn_fixture>();
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1,nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context,0,&scope) || b.stream_create(b.context,&s) ||
                 b.allocate(b.context,&storage,sizeof *h);
    if (!failed) {
        auto *d = static_cast<ifn_fixture *>(storage);
        auto stream = static_cast<cudaStream_t>(s);
        for (unsigned mode=0; mode<5; ++mode) {
            unsigned width = mode==0 ? 768 : mode==2 ? 128 : 3072;
            if (!ifn_test(*h,d,stream,width,mode==2 || mode==3,mode==4)) {
                std::printf("failed mode %u\n",mode);
                failed = 1;
            }
        }
    }
    if (s && b.sync(b.context,s)) failed=1;
    if (storage && b.release(b.context,storage)) failed=1;
    if (s && b.stream_destroy(b.context,s)) failed=1;
    if (scope.device>=0 && b.leave(b.context,&scope)) failed=1;
    return failed;
}
