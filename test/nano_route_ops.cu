/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Compare each route operator against the retained B1 kernels. */
#include "engine/device_cuda.h"
#include "weighted_rms.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
struct ifn_route_case {
    float rows[7680], weights[10], sum[768], out[768];
    uint16_t gain[768];
};

template<class Launch>
static bool ifn_measure_route(cudaStream_t s, cudaEvent_t begin, cudaEvent_t end, Launch launch) {
    float medians[3];
    for (unsigned pass = 0; pass < 3; ++pass) {
        float samples[9];
        for (unsigned rep = 0; rep < 10; ++rep) {
            if (cudaEventRecord(begin, s))
                return false;
            for (unsigned i = 0; i < 256; ++i)
                launch(pass == 1);
            float ms = 0;
            if (cudaGetLastError() || cudaEventRecord(end, s) || cudaEventSynchronize(end) ||
                cudaEventElapsedTime(&ms, begin, end))
                return false;
            if (rep)
                samples[rep-1] = ms*1000/256;
        }
        std::sort(samples, samples+9);
        medians[pass] = samples[4];
    }
    std::printf("us %.4f %.4f %.4f\n", medians[0], medians[1], medians[2]);
    return medians[1] < std::min(medians[0], medians[2]);
}

static bool ifn_reduce_trial(ifn_route_case *d, cudaStream_t s, cudaEvent_t begin, cudaEvent_t end) {
    auto h = std::make_unique<ifn_route_case>();
    auto ref = std::make_unique<ifn_route_case>();
    auto actual = std::make_unique<ifn_route_case>();
    auto launch = [&](bool fused, bool observe) {
        if (fused)
            ifn_weighted_rms<<<1,128,0,s>>>(d->rows,d->weights,observe ? d->sum : nullptr,
                                            d->gain,1e-5f,d->out);
        else {
            ifn_ordered_weighted_sum<<<6,128,0,s>>>(d->rows,d->weights,d->sum,768,10);
            ifn_rms_row<<<1,128,0,s>>>(d->sum,d->gain,768,1e-5f,d->out);
        }
    };
    auto evaluate = [&](ifn_route_case *dst, bool fused, bool observe) {
        if (cudaMemcpyAsync(d,h.get(),sizeof *d,cudaMemcpyHostToDevice,s))
            return false;
        launch(fused,observe);
        return !cudaGetLastError() &&
               !cudaMemcpyAsync(dst,d,sizeof *d,cudaMemcpyDeviceToHost,s) &&
               !cudaStreamSynchronize(s);
    };
    unsigned state = 0xbaf136u;
    auto random = [&]() {
        state = 1664525u*state + 1013904223u;
        return std::ldexp(float(int(state >> 8)-8388608),int(state & 15)-30);
    };
    for (unsigned rep=0; rep<68; ++rep) {
        for (float &v : h->rows) v = rep ? random() : 0;
        for (float &w : h->weights) w = std::fabs(random());
        for (auto &g : h->gain) g = uint16_t(0x3f00 + (state++ % 256));
        if (rep == 1) h->rows[767] = NAN;
        if (rep == 2) h->rows[7679] = -INFINITY;
        if (rep == 3) h->rows[0] = 0x1p120f;
        if (!evaluate(ref.get(),false,true))
            return false;
        for (bool observe : {false,true}) {
            if (!evaluate(actual.get(),true,observe))
                return false;
            const auto &expected = observe ? *ref : *h;
            if (std::memcmp(ref->out,actual->out,sizeof ref->out) ||
                std::memcmp(expected.rows,actual->rows,sizeof h->rows) ||
                std::memcmp(expected.sum,actual->sum,sizeof h->sum))
                return false;
        }
    }
    std::printf("weighted RMS 68 cases exact, observer on/off\n");
    return ifn_measure_route(s,begin,end,[&](bool fused) { launch(fused,false); });
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1,nullptr};
    void *s = nullptr, *storage = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    int failed = b.enter(b.context,0,&scope) || b.stream_create(b.context,&s) ||
                 b.allocate(b.context,&storage,sizeof(ifn_route_case)) ||
                 cudaEventCreate(&begin) || cudaEventCreate(&end);
    if (!failed)
        failed = !ifn_reduce_trial(static_cast<ifn_route_case *>(storage),
                                   static_cast<cudaStream_t>(s),begin,end);
    if (s && b.sync(b.context,s)) failed=1;
    if (end && cudaEventDestroy(end)) failed=1;
    if (begin && cudaEventDestroy(begin)) failed=1;
    if (storage && b.release(b.context,storage)) failed=1;
    if (s && b.stream_destroy(b.context,s)) failed=1;
    if (scope.device>=0 && b.leave(b.context,&scope)) failed=1;
    return failed;
}
