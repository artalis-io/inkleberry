/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Hold selection fixed to isolate attention from indexer and rank changes. */
#include "engine/device_cuda.h"
#include "ordered_sparse.cuh"
#include "sparse_tree.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
struct ifn_attention_case {
    alignas(16) float keys[8192*256], values[8192*256], q[4096];
    ifn_sparse_work work;
    ifn_step_control control;
    float output[4096];
};

// Independent binary64 attention, including normalization before value weighting.
static void ifn_attention_reference(const ifn_attention_case &h, unsigned n, double *ref) {
    for (unsigned head = 0; head < 16; ++head) {
        double p[2048], peak = -INFINITY, mass = 0;
        for (unsigned j = 0; j < n; ++j) {
            double dot = 0;
            const float *k = h.keys + h.work.ids[j]*256;
            for (unsigned i = 0; i < 256; ++i)
                dot += double(k[i])*h.q[head*256+i];
            p[j] = dot/16;
            peak = std::max(peak, p[j]);
        }
        for (unsigned j = 0; j < n; ++j) {
            p[j] = std::exp(p[j]-peak);
            mass += p[j];
        }
        for (unsigned j = 0; j < n; ++j) {
            const float *v = h.values + h.work.ids[j]*256;
            for (unsigned i = 0; i < 256; ++i)
                ref[head*256+i] += (p[j]/mass)*v[i];
        }
    }
}

static bool ifn_attention_run(ifn_attention_case &h, ifn_attention_case *d, cudaStream_t s,
                              unsigned visible, unsigned fault) {
    unsigned n = std::min(visible, 2048u);
    h.work.invalid = 0;
    h.control.visible = visible;
    // Reverse the most recent window. The oldest and newest IDs differ at each boundary.
    for (unsigned j = 0; j < n; ++j)
        h.work.ids[j] = visible-1-j;
    if (cudaMemcpyAsync(d, &h, sizeof h, cudaMemcpyHostToDevice, s) != cudaSuccess)
        return false;
    auto launch = [&](unsigned mode) {
        if (mode == 1)
            ifn_tree_attention<<<16,256,0,s>>>(d->keys,d->q,n,&d->work,d->values,d->output,nullptr);
        else if (mode == 3)
            ifn_tree_attention<<<16,256,0,s>>>(d->keys,d->q,0,&d->work,d->values,d->output,&d->control);
        else
            ifn_head_softmax<32><<<16,256,0,s>>>(d->keys,d->q,0,&d->work,d->values,d->output,&d->control);
        return cudaGetLastError() == cudaSuccess;
    };
    auto fetch = [&]() {
        return cudaMemcpyAsync(&h.work,&d->work,sizeof h.work,cudaMemcpyDeviceToHost,s)==cudaSuccess &&
               cudaMemcpyAsync(h.output,d->output,sizeof h.output,cudaMemcpyDeviceToHost,s)==cudaSuccess &&
               cudaStreamSynchronize(s)==cudaSuccess;
    };
    if (fault)
        return launch(3) && fetch() && (h.work.invalid & fault);
    double ref[4096] = {};
    ifn_attention_reference(h,n,ref);
    double mean[2] = {}, peak[2] = {};
    float fixed[4096];
    for (unsigned mode : {3u,1u,0u}) {
        if (!launch(mode) || !fetch() || h.work.invalid)
            return false;
        if (mode == 3) {
            std::memcpy(fixed,h.output,sizeof fixed);
            continue;
        }
        if (mode && std::memcmp(fixed,h.output,sizeof fixed))
            return false;
        for (unsigned i = 0; i < 4096; ++i) {
            double e = std::abs(h.output[i]-ref[i]);
            if (!std::isfinite(e))
                return false;
            mean[mode] += e/4096;
            peak[mode] = std::max(peak[mode],e);
        }
    }
    std::printf("visible %u MAE %.9g %.9g max %.9g %.9g\n", visible,mean[0],mean[1],peak[0],peak[1]);
    return mean[1] <= mean[0] && peak[1] <= peak[0] && peak[1] <= 5e-5;
}

static bool ifn_attention_bench(ifn_attention_case *d, cudaStream_t s, unsigned visible,
                                cudaEvent_t begin, cudaEvent_t end) {
    if (cudaMemcpyAsync(&d->control.visible,&visible,sizeof visible,cudaMemcpyHostToDevice,s))
        return false;
    float median[3];
    for (unsigned pass = 0; pass < 3; ++pass) {
        float samples[9];
        for (unsigned rep = 0; rep < 10; ++rep) {
            if (cudaEventRecord(begin,s))
                return false;
            for (unsigned i = 0; i < 32; ++i) {
                if (pass == 1)
                    ifn_tree_attention<<<16,256,0,s>>>(d->keys,d->q,0,&d->work,d->values,d->output,&d->control);
                else
                    ifn_head_softmax<32><<<16,256,0,s>>>(d->keys,d->q,0,&d->work,d->values,d->output,&d->control);
            }
            float elapsed = 0;
            if (cudaGetLastError() || cudaEventRecord(end,s) || cudaEventSynchronize(end) ||
                cudaEventElapsedTime(&elapsed,begin,end))
                return false;
            if (rep)
                samples[rep-1] = elapsed*1000/32;
        }
        std::sort(samples,samples+9);
        median[pass] = samples[4];
    }
    std::printf("visible %u us %.4f %.4f %.4f\n",visible,median[0],median[1],median[2]);
    return median[1] < std::min(median[0],median[2]);
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto h = std::make_unique<ifn_attention_case>();
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1,nullptr};
    void *s = nullptr, *storage = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    int failed = b.enter(b.context,0,&scope) || b.stream_create(b.context,&s) ||
                 b.allocate(b.context,&storage,sizeof *h) || cudaEventCreate(&begin) ||
                 cudaEventCreate(&end);
    if (!failed) {
        auto *d = static_cast<ifn_attention_case *>(storage);
        auto stream = static_cast<cudaStream_t>(s);
        failed |= !ifn_attention_run(*h,d,stream,1,0);
        unsigned seed = 0x5eeda71u;
        auto sample = [&]() {
            seed = seed*1664525u+1013904223u;
            return std::ldexp(float(int(seed >> 28)-8),-int(2+((seed >> 16)&7)));
        };
        for (float &v : h->keys) v = sample();
        for (float &v : h->values) v = sample();
        for (float &v : h->q) v = sample();
        for (unsigned n : {35u,66u,128u,129u,2047u,2048u,2049u,4096u,8064u,8192u}) {
            if (!ifn_attention_run(*h,d,stream,n,0)) failed = 1;
            if ((n==35 || n==66 || n==4096 || n==8064) &&
                !ifn_attention_bench(d,stream,n,begin,end)) failed = 1;
        }
        h->q[255] = INFINITY;
        if (!ifn_attention_run(*h,d,stream,35,2)) failed = 1;
        h->q[255] = 0;
        h->values[255] = NAN;
        if (!ifn_attention_run(*h,d,stream,35,4)) failed = 1;
    }
    if (s && b.sync(b.context,s)) failed=1;
    if (end && cudaEventDestroy(end)) failed=1;
    if (begin && cudaEventDestroy(begin)) failed=1;
    if (storage && b.release(b.context,storage)) failed=1;
    if (s && b.stream_destroy(b.context,s)) failed=1;
    if (scope.device>=0 && b.leave(b.context,&scope)) failed=1;
    return failed;
}
