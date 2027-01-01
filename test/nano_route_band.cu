/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Isolated reversible projection trials across all admitted routed blocks. */
#include "engine/device_cuda.h"
#include "engine/ordered/bf16_band.h"
#include "cuda/ordered_bf16.hpp"
#include "bf16_band.cuh"
extern "C" {
#include "model/nemochonk/text.h"
}
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace ifn_cuda {
template<unsigned rows, unsigned cols>
struct ifn_projection_case {
    static constexpr unsigned groups = rows*cols/256;
    alignas(128) uint16_t raw[rows*cols];
    alignas(128) unsigned words[groups*128];
    unsigned index[groups], bad;
    float reference[rows], actual[rows];

    static bool prepare(ifn_projection_case *d, const uint8_t *src, cudaStream_t s) {
        if (!src)
            return false;
        unsigned capacity = 96*groups;
        for (unsigned g=0; g<groups; ++g) {
            for (unsigned i=0; i<256; ++i) {
                uint16_t value;
                std::memcpy(&value,src+2*(256*g+i),2);
                if (((value >> 7) & 255u)-108u >= 16) {
                    capacity += 32;
                    break;
                }
            }
        }
        if (cudaMemcpyAsync(d->raw,src,sizeof d->raw,cudaMemcpyHostToDevice,s))
            return false;
        auto pack = [&](unsigned words_available, unsigned expected) {
            unsigned bad = 0;
            return !ifn_checked_band_append(d->raw,groups,0,d->index,groups,d->words,
                                             words_available,&d->bad,s) &&
                   !cudaMemcpyAsync(&bad,&d->bad,sizeof bad,cudaMemcpyDeviceToHost,s) &&
                   !cudaStreamSynchronize(s) && bad == expected;
        };
        return pack(capacity-1,1) && pack(capacity,0);
    }

    static bool launch(ifn_projection_case *d, const float *x, bool round, bool packed,
                       cudaStream_t s) {
        if (!packed)
            return !ifn_ordered_linear(d->raw,sizeof d->raw,x,cols,d->reference,rows,s,round);
        if constexpr (cols == 3072)
            return !ifn_band_3072(d,x,round,s);
        else {
            static_assert(cols == 768);
            ifn_band_gemv<3,3><<<rows/4,128,0,s>>>(d->index,d->words,
                reinterpret_cast<const float4 *>(x),d->actual,round);
            return !cudaGetLastError();
        }
    }

    static int ifn_band_3072(ifn_projection_case *d, const float *x, bool round, cudaStream_t s) {
        return round ? ifn_checked_band_project(d->index,groups,d->words,x,d->actual,rows,s)
                     : ifn_checked_band_logits(d->index,groups,d->words,x,d->actual,rows,s);
    }

    static bool verify(ifn_projection_case *d, cudaStream_t s) {
        float a[rows], b[rows];
        return !cudaMemcpyAsync(a,d->reference,sizeof a,cudaMemcpyDeviceToHost,s) &&
               !cudaMemcpyAsync(b,d->actual,sizeof b,cudaMemcpyDeviceToHost,s) &&
               !cudaStreamSynchronize(s) && !std::memcmp(a,b,sizeof a);
    }
};

using ifn_gate_case = ifn_projection_case<512,3072>;
using ifn_down_case = ifn_projection_case<768,3072>;
using ifn_up_case = ifn_projection_case<3072,768>;
struct ifn_projection_rows {
    ifn_gate_case gate;
    ifn_down_case down;
    ifn_up_case up;
};

struct ifn_projection_bank {
    float x[3072];
    ifn_projection_rows blocks[28];
};

static bool ifn_band_trial(const ifn_nano_text &text, ifn_projection_bank *d, cudaStream_t s,
                            cudaEvent_t begin, cudaEvent_t end) {
    unsigned used = 0;
    for (const auto &block : text.blocks) {
        if (block.ffn != 'E')
            continue;
        if (used == 28)
            return false;
        auto *p = d->blocks + used++;
        const auto &r = block.router;
        if (!ifn_gate_case::prepare(&p->gate,r.gate,s) ||
            !ifn_down_case::prepare(&p->down,r.down,s) ||
            !ifn_up_case::prepare(&p->up,r.up,s))
            return false;
    }
    if (used != 28)
        return false;
    // Keep the other two matrices in the rotation to avoid a hot gate cache.
    auto launch = [&](unsigned mask) {
        for (unsigned i=0; i<28; ++i) {
            auto *p = d->blocks + i;
            if (!ifn_gate_case::launch(&p->gate,d->x,false,mask&1,s) ||
                !ifn_down_case::launch(&p->down,d->x,true,mask&2,s) ||
                !ifn_up_case::launch(&p->up,d->x,true,mask&4,s))
                return false;
        }
        return true;
    };
    float x[3072];
    for (unsigned probe=0; probe<4; ++probe) {
        for (unsigned i=0; i<3072; ++i)
            x[i] = float(int((i*(71+probe)+7)%251)-125)/64;
        if (cudaMemcpyAsync(d->x,x,sizeof x,cudaMemcpyHostToDevice,s) || !launch(0) || !launch(7))
            return false;
        for (unsigned i=0; i<28; ++i) {
            auto *p = d->blocks + i;
            if (!ifn_gate_case::verify(&p->gate,s) || !ifn_down_case::verify(&p->down,s) ||
                !ifn_up_case::verify(&p->up,s))
                return false;
        }
    }
    std::puts("84 matrices exact on four inputs, all undersized payloads rejected");
    for (unsigned mask : {0u,1u,0u,2u,0u,4u,0u,7u,0u}) {
        float samples[9];
        for (unsigned rep=0; rep<10; ++rep) {
            if (cudaEventRecord(begin,s))
                return false;
            for (unsigned it=0; it<16; ++it)
                if (!launch(mask))
                    return false;
            float ms = 0;
            if (cudaEventRecord(end,s) || cudaEventSynchronize(end) ||
                cudaEventElapsedTime(&ms,begin,end))
                return false;
            if (rep)
                samples[rep-1] = ms*1000/16;
        }
        std::sort(samples,samples+9);
        std::printf("packed mask %u us %.4f\n",mask,samples[4]);
    }
    return true;
}
} // namespace ifn_cuda

int main(int argc, char **argv) {
    using namespace ifn_cuda;
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {};
    ifn_nano_text text = {};
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1,nullptr};
    void *s = nullptr, *storage = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    int failed = ifn_nano_open(argv[1],1,nullptr,&owner) || ifn_nano_bind_text(&owner,&text) ||
                 b.enter(b.context,0,&scope) || b.stream_create(b.context,&s) ||
                 b.allocate(b.context,&storage,sizeof(ifn_projection_bank)) ||
                 cudaEventCreate(&begin) || cudaEventCreate(&end) ||
                 !ifn_band_trial(text,static_cast<ifn_projection_bank *>(storage),
                                 static_cast<cudaStream_t>(s),begin,end);
    if (s && b.sync(b.context,s)) failed=1;
    if (end && cudaEventDestroy(end)) failed=1;
    if (begin && cudaEventDestroy(begin)) failed=1;
    if (storage && b.release(b.context,storage)) failed=1;
    if (s && b.stream_destroy(b.context,s)) failed=1;
    if (scope.device>=0 && b.leave(b.context,&scope)) failed=1;
    ifn_nano_close(&owner);
    return failed;
}
