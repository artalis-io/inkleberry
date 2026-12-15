// SPDX-License-Identifier: Apache-2.0
// Test-only, one CUDA submission owner. CPU helpers touch host memory only.
// Two four-expert slots per device, sized for the larger MXFP8 payload.
struct ifn_stage_ring {
    static constexpr int batch = 4;
    static constexpr size_t capacity = ifn_host_layer::capacity / 384;
    struct slot {
        uint8_t *base;
        cudaEvent_t done;
    };
    slot slots[2]{};

    void init() {
        for (auto &s : slots) {
            ifn_check(cudaHostAlloc(&s.base, capacity * batch, cudaHostAllocPortable));
            ifn_check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
        }
    }

    void release() {
        for (auto &s : slots) {
            ifn_check(cudaEventSynchronize(s.done));
            ifn_check(cudaEventDestroy(s.done));
            ifn_check(cudaFreeHost(s.base));
        }
    }

    template<class Device>
    void queue(Device &d, const ifn_host_layer &host, const int *ids, int count, int turn, bool nv) {
        d.select();
        auto &s = slots[turn % 2];
        ifn_check(cudaEventSynchronize(s.done));
        // Preserve the original four DMA slices. Parallelize host copies
        // within each batch so helpers can saturate DRAM on large matrices.
        constexpr size_t tile = 65536;
        const int chunks = int((host.sizes[0] + tile - 1) / tile);
#pragma omp parallel for schedule(static, 1)
        for (int part = 0; part < count * 4 * chunks; ++part) {
            const size_t offset = (part % chunks) * tile;
            const int i = part / chunks % 4, item = part / chunks / 4;
            if (offset >= host.sizes[i])
                continue;
            const auto *src = host.data + host.offsets[i] + ids[item] * host.sizes[i];
            auto *dst = s.base + item * capacity + host.offsets[i] / 384;
            std::memcpy(dst + offset, src + offset, std::min(tile, host.sizes[i] - offset));
        }
        for (int item = 0; item < count; ++item)
            d.upload(host, nv, ids[item], s.base + item * capacity);
        ifn_check(cudaEventRecord(s.done, d.stream));
    }
};

template<class Device>
void ifn_stage_both(Device &owner, Device &peer, const ifn_host_layer &host, bool nv, const int *map) {
    int ids[2][384], count[2]{};
    for (int expert : host.misses) {
        const int gpu = map[expert];
        ids[gpu][count[gpu]++] = expert;
    }
    constexpr int batch = ifn_stage_ring::batch;
    for (int start = 0; start < std::max(count[0], count[1]); start += batch)
        for (auto *d : {&owner, &peer})
            if (start < count[d->id])
                d->ring.queue(*d, host, ids[d->id] + start, std::min(batch, count[d->id] - start), start / batch, nv);
}
