/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private stream-capture probe. One synthetic bank, 28 disjoint ten-ID
 * selections. No request capture, hidden session state or model weights. */
#include "engine/device_cuda.h"
#include "engine/ordered/experts.h"
extern "C" {
#include "platform/host_clock.h"
#include "core/sha256.h"
}
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

namespace ifn_cuda {
struct ifn_pair {
    uint8_t w1[4096 * 384], s1[4096 * 24], w2[768 * 2048], s2[768 * 128];
};
struct ifn_inputs {
    alignas(16) float latent[28][768];
    ifn_route_work routes[28];
};
struct ifn_outputs {
    float rows[28][10 * 768];
    unsigned invalid;
};
struct ifn_fixture {
    ifn_pair bank[512];
    ifn_inputs x;
    alignas(16) float hidden[10 * 4096];
    ifn_outputs y;
};

static __global__ void ifn_fill_bank(ifn_pair *bank) {
    unsigned id = blockIdx.x;
    for (unsigned j = threadIdx.x; j < sizeof bank->w1; j += blockDim.x) {
        unsigned r = (id * 719u + j) * 2654435761u;
        r ^= r >> 15;
        r *= 2246822519u;
        bank[id].w1[j] = r >> 24;
        bank[id].w2[j] = r >> 8;
    }
    for (unsigned j = threadIdx.x; j < sizeof bank->s1; j += blockDim.x) {
        bank[id].s1[j] = 119 + ((j + id) % 4);
        bank[id].s2[j] = 118 + ((j * 17 + id) % 4);
    }
}

static int ifn_submit(ifn_fixture *d, cudaStream_t s) {
    const auto *bank = reinterpret_cast<const uint8_t *>(&d->bank);
    auto view = [&](size_t w, size_t scale) {
        return ifn_mxfp4_bank{bank + w, bank + scale, sizeof d->bank - w,
                              sizeof d->bank - scale, sizeof(ifn_pair), sizeof(ifn_pair), 512};
    };
    auto first = view(offsetof(ifn_pair, w1), offsetof(ifn_pair, s1));
    auto second = view(offsetof(ifn_pair, w2), offsetof(ifn_pair, s2));
    for (unsigned i = 0; i < 28; ++i) {
        auto *route = d->x.routes + i;
        if (ifn_checked_mxfp4_indexed(&first, route, 10, d->x.latent[i], 768, d->hidden,
                                      40960, 768, 4096, &d->y.invalid, s) ||
            ifn_checked_capped_square(d->hidden, 40960, 16, s) ||
            ifn_checked_mxfp4_indexed(&second, route, 10, d->hidden, 40960, d->y.rows[i],
                                      7680, 4096, 768, &d->y.invalid, s))
            return 1;
    }
    return 0;
}

static int ifn_inspect(cudaGraph_t graph) {
    cudaGraphNode_t nodes[84];
    size_t count = 0;
    if (cudaGraphGetNodes(graph, nullptr, &count) || count != 84 ||
        cudaGraphGetNodes(graph, nodes, &count))
        return 1;
#ifdef IFN_MX4_FOUR_CONTROL
    constexpr unsigned first_grid = 64, second_grid = 48;
#elif defined(IFN_MX4_PAIR_CONTROL)
    constexpr unsigned first_grid = 128, second_grid = 96;
#else
    constexpr unsigned first_grid = 256, second_grid = 192;
#endif
    unsigned w1 = 0, w2 = 0;
    for (auto node : nodes) {
        cudaKernelNodeParams p{};
        if (cudaGraphKernelNodeGetParams(node, &p))
            return 1;
        if (p.gridDim.y != 10)
            continue;
        if (p.gridDim.x != first_grid && p.gridDim.x != second_grid)
            return 1;
        if ((p.gridDim.x == first_grid ? w1++ : w2++) != 0)
            continue;
        cudaFuncAttributes f{};
        int active = 0;
        if (cudaFuncGetAttributes(&f, p.func) ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, p.func, p.blockDim.x,
                                                           p.sharedMemBytes))
            return 1;
        std::printf("grid %u threads %u registers %d shared %zu active blocks/SM limit %d\n",
                    p.gridDim.x, p.blockDim.x, f.numRegs, f.sharedSizeBytes, active);
    }
    return w1 != 28 || w2 != 28;
}

struct ifn_host_rows {
    ifn_inputs x;
    ifn_outputs eager, replay;
};

static int ifn_compare(ifn_device_backend &b, ifn_fixture *d, ifn_host_rows &h, cudaStream_t s,
                       cudaGraphExec_t exec) {
    for (unsigned i = 0; i < 28; ++i)
        for (unsigned j = 0; j < 768; ++j)
            h.x.latent[i][j] = float(int((i + j * 7) % 31) - 15) / 16;
    float first = 0;
    for (unsigned trial = 0; trial < 5; ++trial) {
        for (unsigned i = 0; i < 28; ++i) {
            h.x.routes[i].invalid = trial == 3 && i == 7;
            for (unsigned j = 0; j < 10; ++j)
                h.x.routes[i].ids[j] = ((10 * i + j) * 157 + (trial ? 1 : 0)) % 512;
        }
        if (trial == 2)
            h.x.routes[7].ids[3] = 512;
        if (b.copy(b.context, &d->x, &h.x, sizeof h.x, IFN_COPY_H2D, s))
            return 1;
        for (unsigned arm = 0; arm < 2; ++arm) {
            auto *out = arm ? &h.replay : &h.eager;
            if (cudaMemsetAsync(&d->y, arm ? 0xff : 0, sizeof d->y, s) ||
                cudaMemsetAsync(&d->y.invalid, 0, sizeof(unsigned), s) ||
                (arm ? int(cudaGraphLaunch(exec, s)) : ifn_submit(d, s)) ||
                b.copy(b.context, out, &d->y, sizeof *out, IFN_COPY_D2H, s) ||
                b.sync(b.context, s))
                return 1;
        }
        if (h.eager.invalid != unsigned(trial == 2 || trial == 3) ||
            std::memcmp(&h.eager, &h.replay, sizeof h.eager))
            return 1;
        for (auto &row : h.eager.rows)
            for (float v : row)
                if (!std::isfinite(v))
                    return 1;
        unsigned char digest[32];
        char hex[65];
        if (!ifn_sha256_hash(&h.eager, sizeof h.eager, digest))
            return 1;
        ifn_sha256_hex(digest, hex);
        std::printf("trial %u %s\n", trial, hex);
        if (!trial)
            first = h.eager.rows[0][0];
        else if (first == h.eager.rows[0][0])
            return 1;
    }
    return 0;
}

static int ifn_measure(ifn_fixture *d, cudaStream_t s, cudaGraphExec_t exec) {
    for (unsigned arm = 0; arm < 3; ++arm) {
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < 32; ++i)
                if (arm == 1 ? int(cudaGraphLaunch(exec, s)) : ifn_submit(d, s))
                    return 1;
            uint64_t submitted = ifn_host_now_ns();
            if (cudaStreamSynchronize(s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || submitted < start || end < submitted || end == start)
                return 1;
            if (rep)
                std::printf("arm %u submit_us %.3f complete_us %.3f\n", arm,
                            double(submitted - start) / 32000, double(end - start) / 32000);
        }
    }
    return 0;
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto host = std::make_unique<ifn_host_rows>();
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
                 b.allocate(b.context, &storage, sizeof(ifn_fixture));
    auto s = static_cast<cudaStream_t>(stream);
    auto *d = static_cast<ifn_fixture *>(storage);
    if (!failed) {
        ifn_fill_bank<<<512, 256, 0, s>>>(d->bank);
        failed = cudaGetLastError() != cudaSuccess || b.sync(b.context, stream) ||
                 cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess;
    }
    if (!failed) {
        failed = ifn_submit(d, s);
        if (cudaStreamEndCapture(s, &graph) != cudaSuccess || !graph)
            failed = 1;
    }
    if (!failed)
        failed = ifn_inspect(graph) || cudaGraphInstantiate(&exec, graph, 0) ||
                 ifn_compare(b, d, *host, s, exec) || ifn_measure(d, s, exec);
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (exec && cudaGraphExecDestroy(exec))
        failed = 1;
    if (graph && cudaGraphDestroy(graph))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
