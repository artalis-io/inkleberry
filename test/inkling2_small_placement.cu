// SPDX-License-Identifier: Apache-2.0
// Isolated two-device replay of recorded Small expert windows. An optional
// checkpoint layout adds first-use uploads from one host layer.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <vector>
#if defined(IFN_SMALL_PLACEMENT_STAGING) && defined(IFN_SMALL_PLACEMENT_CONCURRENT)
#error "Select one pageable upload comparison"
#endif
#if defined(IFN_SMALL_PLACEMENT_STAGING) || defined(IFN_SMALL_PLACEMENT_CONCURRENT)
#define IFN_SMALL_PAGEABLE_LAYER
#include <omp.h>
#endif
#ifdef IFN_SMALL_PLACEMENT_PROFILE
#include <nvtx3/nvToolsExt.h>
#endif

namespace {
#ifdef IFN_SMALL_PLACEMENT_DECODE
#ifndef IFN_SMALL_PLACEMENT_ROWS
#error "Decode replay requires the resident row comparison"
#endif
constexpr int rows = 8, windows_per_layer = 127;
#else
constexpr int rows = IFN_SMALL_PROMPT_ROWS, windows_per_layer = 8;
static_assert(rows == 1024);
#endif
constexpr int picks = rows * 8, width = ifn_small_width;
static_assert(ifn_small_router_top == 8);

void ifn_require(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", why);
        std::exit(1);
    }
}

void ifn_check(cudaError_t status) {
    ifn_require(status == cudaSuccess, cudaGetErrorString(status));
}

// Return the individual remote contributions. Only the original layer
// owner performs the final, slot-ordered FP32 reduction.
template<bool Gather>
__global__ void ifn_transfer_slots(float *compact, float *full, const int *order) {
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * width + offset;
    const int j = order[blockIdx.y] * width + offset;
    if constexpr (Gather)
        compact[i] = full[j];
    else
        full[j] = compact[i];
}

// Host layout follows the four checkpoint tensors. Device layout keeps
// each expert's two matrices adjacent, as in the resident replay.
struct ifn_host_layer {
    static constexpr size_t elements = size_t(width) * width;
    static constexpr size_t capacity = 384 * (elements + elements / 2) * 33 / 32;
    uint8_t *data = nullptr;
    size_t offsets[4], sizes[4];
    float factors[2][384]{};
    bool seen[384]{};
    bool poison = false;
    std::vector<int> misses;

    void read(std::istream &layout, bool nv) {
        if (!data) {
#ifdef IFN_SMALL_PAGEABLE_LAYER
            data = new uint8_t[capacity];
#else
            ifn_check(cudaHostAlloc(&data, capacity, cudaHostAllocPortable));
#endif
        }
        const auto start = std::chrono::steady_clock::now();
        size_t used = 0;
        for (int i = 0; i < 4; ++i) {
            std::string path;
            size_t offset, bytes;
            const size_t count = elements / (i < 2 ? 1 : 2);
            const int divisor = i % 2 ? (nv ? 16 : 32) : (nv ? 2 : 1);
            sizes[i] = count / divisor;
            ifn_require((layout >> std::quoted(path) >> offset >> bytes) && bytes == sizes[i] * 384 &&
                        bytes <= capacity - used, "Incorrect expert tensor size");
            offsets[i] = used;
            std::ifstream shard(path, std::ios::binary);
            ifn_require(bool(shard.seekg(offset).read(reinterpret_cast<char *>(data + used), bytes)),
                        "Short checkpoint read");
            used += bytes;
        }
        if (nv)
            for (auto &bank : factors)
                for (float &value : bank)
                    ifn_require((layout >> value) && std::isfinite(value) && value >= 0, "Invalid expert scale");
        std::fprintf(stderr, "layer_read %zu %.6f\n", used,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }

    void select(const std::vector<ifn_small_route> &routes) {
        misses.clear();
        for (const auto &row : routes)
            for (int id : row.ids)
                if (!seen[id]) {
                    misses.push_back(id);
                    seen[id] = true;
                }
    }

    ~ifn_host_layer() {
#ifdef IFN_SMALL_PAGEABLE_LAYER
        delete[] data;
#else
        if (data)
            ifn_check(cudaFreeHost(data));
#endif
    }
};

#ifdef IFN_SMALL_PLACEMENT_STAGING
#include "inkling2_small_staging.cuh"
#endif

struct ifn_device {
#ifdef IFN_SMALL_PLACEMENT_STAGING
    ifn_stage_ring ring;
#endif
    int id;
    cudaStream_t stream;
    ifn_small_prompt_work *p;
    ifn_small_resident_weights *tables[2];
    std::vector<ifn_small_resident_weights> descriptors[2];
    uint8_t *packed[2], *scale_bytes[2];
    float *compact, *sum;
    int *returned;
    std::vector<void *> buffers;

    void select() const { ifn_check(cudaSetDevice(id)); }

    template<class T> T *allocate(size_t n) {
        T *ptr;
        ifn_check(cudaMalloc(&ptr, n * sizeof(T)));
        buffers.push_back(ptr);
        return ptr;
    }

    explicit ifn_device(int gpu) : id(gpu) {
        select();
#ifdef IFN_SMALL_PLACEMENT_STAGING
        ring.init();
#endif
        int peer;
        ifn_check(cudaDeviceCanAccessPeer(&peer, id, 1-id));
        ifn_require(peer, "Direct peer access required");
        ifn_check(cudaDeviceEnablePeerAccess(1-id, 0));
        ifn_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        p = allocate<ifn_small_prompt_work>(1);
        compact = allocate<float>(picks * width);
        returned = allocate<int>(picks);
        sum = allocate<float>(rows * width);
        for (int nv : {0, 1}) {
            auto &bank = descriptors[nv];
            const size_t up = size_t(width) * width, down = up / 2;
            const int divisor = nv ? 2 : 1, scale = nv ? 16 : 32;
            auto *weights = allocate<uint8_t>(384 * (up + down) / divisor);
            auto *scales = allocate<uint8_t>(384 * (up + down) / scale);
            packed[nv] = weights;
            scale_bytes[nv] = scales;
            ifn_check(cudaMemset(scales, nv ? 0x38 : 117, 384 * (up + down) / scale));
            for (int i = 0; i < 384; ++i) {
                auto *w = weights + i * (up + down) / divisor;
                auto *s = scales + i * (up + down) / scale;
                ifn_check(cudaMemset(w, (nv ? 0x21 : 0x30) + i % 17, (up + down) / divisor));
                bank.push_back({w, s, w + up / divisor, s + up / scale, 0.001f, 0.001f, nv});
            }
            tables[nv] = allocate<ifn_small_resident_weights>(384);
            ifn_check(cudaMemcpy(tables[nv], bank.data(), bank.size() * sizeof(bank[0]), cudaMemcpyHostToDevice));
        }
        ifn_check(cudaDeviceSynchronize());
    }

    void bind(const ifn_host_layer &host, bool nv) {
        select();
        auto &bank = descriptors[nv];
        for (int i = 0; i < 384; ++i) {
            bank[i].up_outer = nv ? host.factors[0][i] : 0;
            bank[i].down_outer = nv ? host.factors[1][i] : 0;
        }
        ifn_check(cudaMemcpy(tables[nv], bank.data(), bank.size() * sizeof(bank[0]), cudaMemcpyHostToDevice));
        ifn_check(cudaDeviceSynchronize());
    }

    void upload(const ifn_host_layer &host, bool nv, int expert, const uint8_t *slot) {
        for (int i = 0; i < 4; ++i) {
            const int part = i % 2;
            auto *base = part ? scale_bytes[nv] : packed[nv];
            const size_t stride = host.sizes[part] + host.sizes[part + 2];
            auto *dst = base + expert * stride + (i >= 2 ? host.sizes[part] : 0);
            const auto *src = slot ? slot + host.offsets[i] / 384
                                   : host.data + host.offsets[i] + expert * host.sizes[i];
            ifn_check(cudaMemcpyAsync(dst, src, host.sizes[i], cudaMemcpyHostToDevice, stream));
        }
    }

    void stage(const ifn_host_layer &host, bool nv, const int *map) {
        select();
        for (int expert : host.misses)
            if (map[expert] == id)
                upload(host, nv, expert, nullptr);
    }

    ~ifn_device() {
        select();
#ifdef IFN_SMALL_PLACEMENT_STAGING
        ring.release();
#endif
        ifn_check(cudaStreamDestroy(stream));
        for (auto *ptr : buffers)
            ifn_check(cudaFree(ptr));
        ifn_check(cudaDeviceDisablePeerAccess(1-id));
    }
};

struct ifn_group {
    ifn_small_cuda_work work{};
    int count = 0;
    ifn_small_tiles tiles{};

    void pack(const std::vector<ifn_small_route> &routes, const int *map, int gpu) {
        work.reuse = 4;
        for (int i = 0; i < int(routes.size()) * 8; ++i) {
            work.ids[i] = routes[i / 8].ids[i % 8];
            if (map[work.ids[i]] == gpu)
                work.order[count++] = i;
        }
        std::stable_sort(work.order, work.order + count, [&](int i, int j) { return work.ids[i] < work.ids[j]; });
        tiles = ifn_small_pack_tiles(&work, work.order, count, work.order);
    }

    void launch(ifn_device &d, bool nv, int active) const {
        if (!count)
            return;
        d.select();
        ifn_check(nv ? ifn_small_project_prompt<true>(d.p, d.tables[1], 0, count, tiles, d.stream, active)
                     : ifn_small_project_prompt<false>(d.p, d.tables[0], 0, count, tiles, d.stream, active));
    }
};

double ifn_run(ifn_device &owner, ifn_device &peer, const std::vector<ifn_small_route> &routes,
               const int *map, bool nv, const ifn_host_layer &host, int policy) {
    const int active = int(routes.size());
    ifn_require(active > 0 && active <= rows, "Invalid expert row count");
    const size_t input_bytes = active * width * sizeof(float);
    ifn_group local, remote;
    local.pack(routes, map, owner.id);
    remote.pack(routes, map, peer.id);
    // Control metadata preloaded identically before each timed computation.
    auto upload = [&](ifn_device &d, const ifn_group &g) {
        d.select();
        ifn_check(cudaMemcpy(d.p->routes, routes.data(), active * sizeof(d.p->routes[0]), cudaMemcpyHostToDevice));
        ifn_check(cudaMemcpy(d.p->order, g.work.order, g.count * sizeof(int), cudaMemcpyHostToDevice));
        if (d.id == peer.id)
            ifn_check(cudaMemset(d.p->input, 0xff, input_bytes));
        else
            ifn_check(cudaMemcpy(d.returned, remote.work.order, remote.count * sizeof(int), cudaMemcpyHostToDevice));
        ifn_check(cudaMemset(d.p->output, 0xff, 8 * input_bytes));
        // A previous policy can leave the correct payload in this slot.
        // Overwrite every miss before each captured correctness check.
        if (host.poison) {
            const size_t weights = host.sizes[0] + host.sizes[2];
            const size_t scales = host.sizes[1] + host.sizes[3];
            for (int id : host.misses) {
                if (map[id] != d.id)
                    continue;
                ifn_check(cudaMemsetAsync(d.packed[nv] + id * weights, 0, weights, d.stream));
                ifn_check(cudaMemsetAsync(d.scale_bytes[nv] + id * scales, 0xff, scales, d.stream));
            }
        }
        ifn_check(cudaDeviceSynchronize());
    };
    upload(peer, remote);
    upload(owner, local);
#ifdef IFN_SMALL_PLACEMENT_PROFILE
#ifdef IFN_SMALL_PLACEMENT_CONCURRENT
    constexpr const char *names[] = {"ifn_ep_layer", "ifn_ep_stripe", "ifn_ep_concurrent"};
#elif defined(IFN_SMALL_PLACEMENT_STAGING)
    constexpr const char *names[] = {"ifn_ep_layer", "ifn_ep_stripe", "ifn_ep_staged"};
#else
    constexpr const char *names[] = {"ifn_ep_layer", "ifn_ep_stripe", "ifn_ep_balanced"};
#endif
    nvtxRangePushA(names[policy]);
#else
    (void)policy;
#endif
    const auto begin = std::chrono::steady_clock::now();
#ifdef IFN_SMALL_PLACEMENT_CONCURRENT
    // Pageable copies can block the submitting thread. Give each stream
    // its own submitter, joining before the unchanged compute launches.
    if (policy == 2 && remote.count && !host.misses.empty()) {
#pragma omp parallel num_threads(2)
        {
            ifn_require(omp_get_num_threads() == 2, "Two upload workers required");
            auto &device = omp_get_thread_num() == 0 ? owner : peer;
            device.stage(host, nv, map);
        }
    } else
#elif defined(IFN_SMALL_PLACEMENT_STAGING)
    if (policy == 2)
        ifn_stage_both(owner, peer, host, nv, map);
    else
#endif
    if (host.data) {
        // Each stream orders reads after its own DMA. Both streams drain
        // before any host layer can be reused.
        if (remote.count)
            peer.stage(host, nv, map);
        owner.stage(host, nv, map);
    }
    if (remote.count) {
        peer.select();
        ifn_check(cudaMemcpyPeerAsync(peer.p->input, peer.id, owner.p->input, owner.id,
                                      input_bytes, peer.stream));
        remote.launch(peer, nv, active);
        ifn_transfer_slots<true><<<dim3(width / 128, remote.count), 128, 0, peer.stream>>>(
            peer.compact, peer.p->output, peer.p->order);
        ifn_check(cudaGetLastError());
        ifn_check(cudaMemcpyPeerAsync(owner.compact, owner.id, peer.compact, peer.id,
                                      size_t(remote.count) * width * sizeof(float), peer.stream));
    }
    local.launch(owner, nv, active);
    if (remote.count) {
        peer.select();
        ifn_check(cudaStreamSynchronize(peer.stream));
        owner.select();
        ifn_transfer_slots<false><<<dim3(width / 128, remote.count), 128, 0, owner.stream>>>(
            owner.compact, owner.p->output, owner.returned);
        ifn_check(cudaGetLastError());
    }
    ifn_small_accumulate_selected<<<dim3(width / 128, active), 128, 0, owner.stream>>>(
        owner.sum, owner.p->output, owner.p->routes);
    ifn_check(cudaGetLastError());
    ifn_check(cudaStreamSynchronize(owner.stream));
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
#ifdef IFN_SMALL_PLACEMENT_PROFILE
    nvtxRangePop();
#endif
    return seconds;
}
#ifdef IFN_SMALL_PLACEMENT_ROWS
#include "inkling2_small_placement_rows.cuh"
#endif

void ifn_read_window(std::istream &input, int layer, std::vector<float> &x,
                     std::vector<ifn_small_route> &routes, std::vector<float> &expected) {
    auto read = [&](void *dst, size_t bytes) {
        ifn_require(bool(input.read(static_cast<char *>(dst), bytes)), "Incomplete expert capture");
    };
    uint32_t header[2];
    read(header, sizeof(header));
    ifn_require(header[0] == unsigned(layer) && header[1] == rows, "Unexpected expert window");
    read(x.data(), x.size() * sizeof(float));
    for (auto &row : routes) {
        int ids[8];
        read(ids, sizeof(ids));
        ifn_require(!std::memcmp(ids, row.ids, sizeof(ids)), "Captured route mismatch");
        read(row.coefficients, sizeof(row.coefficients));
    }
    read(expected.data(), expected.size() * sizeof(float));
}

} // namespace

int main(int argc, char **argv) {
    ifn_require(argc >= 4 && argc <= 6, "usage: placement TRACE STRIPE_MAP BALANCED_MAP [LAYOUT [CAPTURE]]");
    int maps[3][48][384];
    for (int policy = 0; policy < 3; ++policy) {
        std::ifstream input;
        if (policy)
            input.open(argv[policy+1]);
        for (int layer = 0; layer < 48; ++layer) {
            for (int &gpu : maps[policy][layer]) {
                gpu = layer >= 24;
                if (policy)
                    ifn_require((input >> gpu) && (gpu == 0 || gpu == 1), "Invalid placement");
            }
        }
        if (policy)
            ifn_require((input >> std::ws).eof(), "Trailing placement");
    }
#ifdef IFN_SMALL_PAGEABLE_LAYER
    ifn_require(argc >= 5, "Pageable comparison requires a checkpoint layout");
    std::memcpy(maps[2], maps[1], sizeof(maps[1]));
#endif
#ifdef IFN_SMALL_PLACEMENT_STAGING
    int threads = 0;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
    ifn_require(threads == 8, "Staging requires eight CPU threads");
    std::fprintf(stderr, "staging threads=%d pinned_bytes=%zu\n", threads,
                 4 * ifn_stage_ring::batch * ifn_stage_ring::capacity);
#endif
    std::ifstream input(argv[1]);
    std::vector<std::vector<ifn_small_route>> windows(48 * windows_per_layer, std::vector<ifn_small_route>(rows));
    for (int i = 0; i < 48 * windows_per_layer; ++i) {
        int layer;
        ifn_require((input >> layer) && layer == i/windows_per_layer, "Expected layer-major capture");
        for (auto &row : windows[i]) {
            for (int k = 0; k < 8; ++k) {
                int &id = row.ids[k];
                ifn_require((input >> id) && id >= 0 && id < 384 && (!k || row.ids[k-1] < id), "Invalid route");
                row.coefficients[k] = (k+1.f) / 36.f;
            }
        }
    }
    ifn_require((input >> std::ws).eof(), "Trailing routes");
    ifn_device first(0), second(1);
    ifn_host_layer host;
    std::ifstream layout;
    const bool streaming = argc >= 5;
    if (streaming)
        layout.open(argv[4]);
    std::ifstream capture;
    std::vector<float> expected;
    if (argc == 6) {
        host.poison = true;
        capture.open(argv[5], std::ios::binary);
        expected.resize(rows * width);
    }
    std::vector<float> x(rows * width), reference(x.size()), result(x.size());
    unsigned seed = 127;
    for (float &value : x) {
        seed = 1664525u * seed + 1013904223u;
        value = float(int(seed >> 16) - 32768) / 32768.f;
    }
    const size_t bytes = x.size() * sizeof(float);
#ifdef IFN_SMALL_PLACEMENT_ROWS
    ifn_require(argc == 6, "Small groups require captured activations");
    std::puts("repeat,window,rows,policy,seconds");
#elif defined(IFN_SMALL_PLACEMENT_CONCURRENT)
    std::puts("repeat,window,concurrent_policy,seconds");
#elif defined(IFN_SMALL_PLACEMENT_STAGING)
    std::puts("repeat,window,staging_policy,seconds");
#else
    std::puts("repeat,window,policy,seconds");
#endif
    // With a real checkpoint, finish all repetitions for the current
    // layer before replacing its bounded host backing.
#ifdef IFN_SMALL_PLACEMENT_PROFILE
    constexpr int passes = 1; // One complete diagnostic pass, no throughput samples.
#else
    const int passes = argc == 6 ? 1 : 7;
#endif
    const int per_layer = passes * windows_per_layer;
    for (int step = 0; step < per_layer * 48; ++step) {
        const int rep = (streaming ? step / windows_per_layer % passes : step / (48 * windows_per_layer)) - 1;
        const int i = streaming ? step / per_layer * windows_per_layer + step % windows_per_layer : step % (48 * windows_per_layer);
        const int layer = i / windows_per_layer;
        if (streaming) {
            if (step % per_layer == 0) {
                host.read(layout, layer < 40);
                first.bind(host, layer < 40);
                second.bind(host, layer < 40);
            }
            if (i % windows_per_layer == 0)
                std::fill_n(host.seen, 384, false);
            host.select(windows[i]);
        }
        if (!expected.empty())
            ifn_read_window(capture, layer, x, windows[i], expected);
        auto &owner = layer < 24 ? first : second;
        auto &peer = layer < 24 ? second : first;
        owner.select();
        ifn_check(cudaMemcpy(owner.p->input, x.data(), bytes, cudaMemcpyHostToDevice));
        ifn_check(cudaDeviceSynchronize());
        for (int side = 0; side < 3; ++side) {
            const int policy = (i + rep + 1 + side) % 3;
            const double elapsed = ifn_run(owner, peer, windows[i], maps[policy][layer], layer < 40, host, policy);
            auto &y = side ? result : reference;
            ifn_check(cudaMemcpy(y.data(), owner.sum, bytes, cudaMemcpyDeviceToHost));
            if (!expected.empty())
                ifn_require(!std::memcmp(y.data(), expected.data(), bytes), "Captured expert sum drift");
            if (!side && rep < 0)
                for (float value : y)
                    ifn_require(std::isfinite(value), "Nonfinite control output");
            if (side)
                ifn_require(!std::memcmp(reference.data(), result.data(), bytes), "Placement drift");
#ifndef IFN_SMALL_PLACEMENT_ROWS
            std::printf("%d,%d,%d,%.9f\n", rep, i, policy, elapsed);
#else
            (void)elapsed;
#endif
        }
#ifdef IFN_SMALL_PLACEMENT_ROWS
        // Qualify every step. Time eight evenly spaced samples per layer.
        constexpr int interval = (windows_per_layer + 7) / 8;
        if ((i % windows_per_layer) % interval == 0)
            ifn_measure_rows(owner, peer, layer * 8 + (i % windows_per_layer) / interval,
                             maps, windows[i], x, expected);
#endif
        if ((i + 1) % windows_per_layer == 0)
            std::fflush(stdout);
    }
    if (!expected.empty())
        ifn_require(capture.peek() == std::char_traits<char>::eof() && !capture.bad(), "Trailing expert capture");
}
