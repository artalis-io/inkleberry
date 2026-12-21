// SPDX-License-Identifier: Apache-2.0
// Standalone replay only. One private descriptor packet and prompt workspace per slot.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <algorithm>
#include <numeric>
#include <cstring>

struct ifn_packet {
    ifn_small_route routes[2];
    float input[2 * ifn_small_width];
    int order[16];
    ifn_small_resident_weights table[ifn_small_router_experts];
};

struct ifn_slot {
    ifn_small_cuda_work work{};
    ifn_packet *host = nullptr;
    cudaEvent_t done = nullptr;
    bool pending = false;
};

extern "C" int ifn_slot_close(ifn_slot *s) {
    if (!s || s->pending)
        return cudaErrorInvalidValue;
    auto &w = s->work;
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(w.stream));
    IFN_SMALL_CUDA_TRY(cudaFree(w.prompt));
    IFN_SMALL_CUDA_TRY(cudaFree(w.expert_table));
    IFN_SMALL_CUDA_TRY(cudaFreeHost(s->host));
    IFN_SMALL_CUDA_TRY(cudaEventDestroy(s->done));
    delete s;
    return 0;
}

extern "C" int ifn_slot_create(ifn_slot **out, cudaStream_t stream) {
    auto *s = new (std::nothrow) ifn_slot;
    if (!s)
        return cudaErrorMemoryAllocation;
    auto &w = s->work;
    w.stream = stream;
    w.reuse = 4;
    IFN_SMALL_CUDA_TRY(cudaEventCreateWithFlags(&s->done, cudaEventDisableTiming));
    IFN_SMALL_CUDA_TRY(cudaMallocHost(&s->host, sizeof(ifn_packet)));
    IFN_SMALL_CUDA_TRY(cudaMalloc(&w.prompt, sizeof(*w.prompt)));
    IFN_SMALL_CUDA_TRY(cudaMalloc(&w.expert_table, sizeof(s->host->table)));
    std::memset(s->host, 0, sizeof(ifn_packet));
    *out = s;
    return 0;
}

extern "C" int ifn_slot_retire(ifn_slot *s) {
    if (s->pending) {
        IFN_SMALL_CUDA_TRY(cudaEventSynchronize(s->done));
        s->pending = false;
    }
    return 0;
}

extern "C" int ifn_slot_start(ifn_slot *s, int layer, int index, const int *picks,
                              const unsigned char *const *banks, const float *factors, float *out) {
    if (s->pending)
        return cudaErrorNotReady;
    auto &w = s->work;
    auto *p = w.prompt;
    auto &h = *s->host;
    const bool nv = layer < 40;
    const size_t n = ifn_small_width * ifn_small_intermediate;
    const size_t up = nv ? n : 2*n, scales = nv ? n/8 : n/16;
    for (int i = 0; i < 16; ++i) {
        const int e = picks[i];
        if (e < 0 || e >= ifn_small_router_experts)
            return cudaErrorInvalidValue;
        const auto *b = banks[i];
        h.table[e] = {b, b+up, b+up+scales, b+up+scales+up/2, factors[2*e], factors[2*e+1], nv};
        w.ids[i] = h.routes[i/8].ids[i%8] = e;
        h.routes[i/8].coefficients[i%8] = (1.f + i%8) / 36.f;
    }
    for (int i = 0; i < 2*ifn_small_width; ++i)
        h.input[i] = float((i*73+index*29)%509 - 254) / 256.f;
    std::iota(h.order, h.order+16, 0);
    std::stable_sort(h.order, h.order+16, [&](int a, int b) { return picks[a] < picks[b]; });
    auto tiles = ifn_small_pack_tiles(&w, h.order, 16, w.order);
    std::copy_n(w.order, 16, h.order);
    s->pending = true;
    const auto stream = w.stream;
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->input, h.input, sizeof(h.input), cudaMemcpyHostToDevice, stream));
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->routes, h.routes, sizeof(h.routes), cudaMemcpyHostToDevice, stream));
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->order, h.order, sizeof(h.order), cudaMemcpyHostToDevice, stream));
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(w.expert_table, h.table, sizeof(h.table), cudaMemcpyHostToDevice, stream));
    IFN_SMALL_CUDA_TRY(nv ? ifn_small_project_prompt<true>(p, w.expert_table, 0, 16, tiles, stream, 2)
                          : ifn_small_project_prompt<false>(p, w.expert_table, 0, 16, tiles, stream, 2));
    ifn_small_accumulate_selected<<<dim3(ifn_small_width/128, 2), 128, 0, stream>>>(
        out, p->output, p->routes);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    return cudaEventRecord(s->done, stream);
}
