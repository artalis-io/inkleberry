// SPDX-License-Identifier: Apache-2.0
// Standalone qualification only. Include the private Small dispatchers in
// this translation unit so the benchmark needs no new production exports.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int ifn_banks = 64;
constexpr int ifn_steps = 32;
static_assert(ifn_cuda::IFN_CUDA_TOP_K == 8 && ifn_small_router_top == 8);

void ifn_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct ifn_storage {
    std::vector<void *> buffers;

    template<class T> T *allocate(size_t count, int fill = 0) {
        T *ptr;
        ifn_check(cudaMalloc(&ptr, count * sizeof(T)));
        buffers.push_back(ptr);
        ifn_check(cudaMemset(ptr, fill, count * sizeof(T)));
        return ptr;
    }

    template<class T> T *copy(const std::vector<T> &data) {
        auto *ptr = allocate<T>(data.size());
        ifn_check(cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }

    ~ifn_storage() {
        for (auto *ptr : buffers)
            ifn_check(cudaFree(ptr));
    }
};

// Exact powers of two keep weight decoding independent of scale rounding.
// Vary each expert's coefficient and each input row to detect lane mixups.
struct ifn_panel {
    ifn_storage storage;
    bool nv;
    int rows, unique;
    ifn_cuda::ifn_cuda_expert_bank up, down;
    int *ids;
    float *coeff, *out;
    __half *input, *activation;
    ifn_small_cuda_work work{};
    ifn_small_resident_weights *table;
    ifn_small_tiles tiles{};
    cudaStream_t stream;

    ifn_cuda::ifn_cuda_expert_bank weights(int width, int cols) {
        ifn_cuda::ifn_cuda_expert_bank w;
        w.is_nvfp4 = nv;
        w.n_experts = ifn_banks;
        w.rows = width;
        w.cols = cols;
        const size_t n = size_t(ifn_banks) * width * cols;
        w.data = storage.allocate<uint8_t>(n / (nv ? 2 : 1), nv ? 0x22 : 0x38);
        // Odd experts use 1.5 instead of 1 in the up projection.
        if (cols == width) {
            const size_t stride = size_t(cols) * width / (nv ? 2 : 1);
            for (int i = 1; i < ifn_banks; i += 2)
                ifn_check(cudaMemset(w.data + i * stride, nv ? 0x33 : 0x3c, stride));
        }
        w.scales = storage.allocate<uint8_t>(n / (nv ? 16 : 32), nv ? 0x38 : 117);
        w.expert_scale = storage.copy(std::vector<float>(ifn_banks, 1.f / 1024));
        return w;
    }

    ifn_cuda::ifn_cuda_expert_bank offset(ifn_cuda::ifn_cuda_expert_bank w, int base) const {
        const size_t n = size_t(base) * w.rows * w.cols;
        w.data += n / (nv ? 2 : 1);
        w.scales += n / (nv ? 16 : 32);
        w.expert_scale += base;
        w.n_experts -= base;
        return w;
    }

    ifn_panel(bool small, bool fp4, int batch, int reuse, cudaStream_t s)
        : nv(fp4), rows(batch), unique(rows * 8 / reuse), stream(s) {
        const int h = small ? ifn_small_width : ifn_cuda::IFN_CUDA_HIDDEN;
        const int m = small ? ifn_small_intermediate : ifn_cuda::IFN_CUDA_INTERMEDIATE;
        up = weights(h, h);
        down = weights(h, m);
        out = storage.allocate<float>(rows * h);
        std::vector<float> x(rows * h), scores;
        std::vector<int> picks;
        std::vector<ifn_small_route> routes(rows);
        for (int i = 0; i < rows; ++i) {
            std::fill_n(x.data() + i * h, h, (i + 1.f) / 32);
            for (int k = 0; k < 8; ++k) {
                picks.push_back(routes[i].ids[k] = (i / reuse) * 8 + k);
                scores.push_back(routes[i].coefficients[k] = (k + 1.f) / 8);
            }
        }
        if (!small) {
            ids = storage.copy(picks);
            coeff = storage.copy(scores);
            input = storage.copy(std::vector<__half>(x.begin(), x.end()));
            activation = storage.allocate<__half>(rows * 8 * m);
            return;
        }
        std::vector<ifn_small_resident_weights> descriptors;
        for (int i = 0; i < ifn_banks; ++i) {
            auto a = offset(up, i), b = offset(down, i);
            descriptors.push_back({a.data, a.scales, b.data, b.scales, 1.f / 1024, 1.f / 1024, nv});
        }
        table = storage.copy(descriptors);
        work.stream = stream;
        work.sum = out;
        if (rows == 1) {
            work.input = storage.copy(x);
            work.route = storage.copy(routes);
            work.up = storage.allocate<float>(8 * h);
            work.activation = storage.allocate<float>(8 * m);
            work.output = storage.allocate<float>(8 * h);
        } else {
            auto *p = storage.allocate<ifn_small_prompt_work>(1);
            work.prompt = p;
#ifdef IFN_SMALL_MMA_DOWN
            work.reuse = 8;
#else
            work.reuse = 4;
#endif
            std::vector<int> order(picks.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return picks[a] < picks[b]; });
            std::copy(picks.begin(), picks.end(), work.ids);
            tiles = ifn_small_pack_tiles(&work, order.data(), rows * 8, work.order);
#ifdef IFN_SMALL_MMA_DOWN
            ifn_check(cudaMemcpy(p->ranges, work.ranges, tiles.masked * sizeof(int2), cudaMemcpyHostToDevice));
#endif
            ifn_check(cudaMemcpy(p->order, work.order, picks.size() * sizeof(int), cudaMemcpyHostToDevice));
            ifn_check(cudaMemcpy(p->input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
            ifn_check(cudaMemcpy(p->routes, routes.data(), rows * sizeof(ifn_small_route), cudaMemcpyHostToDevice));
        }
    }

    void launch(bool small, int step) {
        // Sweep 64 experts before reusing a slice, including in the shared case.
        const int base = (step * unique) % ifn_banks;
        if (!small) {
            ifn_cuda::ifn_cuda_launch_moe_gate_up_h(offset(up, base), input, ids, nullptr, activation, rows, stream);
            ifn_cuda::ifn_cuda_launch_moe_down_h(offset(down, base), activation, ids, coeff, nullptr, out, rows, stream);
            ifn_check(static_cast<cudaError_t>(ifn_cuda::ifn_cuda_take_error()));
        } else if (rows == 1) {
            ifn_check(nv ? ifn_small_launch_selected<true>(&work, table + base)
                         : ifn_small_launch_selected<false>(&work, table + base));
        } else {
            auto *p = work.prompt;
            ifn_check(nv ? ifn_small_project_prompt<true>(p, table + base, 0, rows * 8, tiles, stream, rows)
                         : ifn_small_project_prompt<false>(p, table + base, 0, rows * 8, tiles, stream, rows));
            ifn_small_accumulate_selected<<<dim3(ifn_small_width / 128, rows), 128, 0, stream>>>(
                out, p->output, p->routes);
            ifn_check(cudaGetLastError());
        }
    }

    void check_output(bool small) {
        std::vector<float> y(rows * up.rows);
        ifn_check(cudaMemcpy(y.data(), out, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i) {
            const double x = up.cols * (i + 1.) / (32 * 1024);
            auto act = [](double v) {
                return 4 * std::tanh(v / 4) * 25 * std::tanh(v / 25) / (1 + std::exp(-v));
            };
            // Only the dual-MMA profile rounds down-projection inputs.
            auto operand = [&](double value) -> double {
#ifdef IFN_SMALL_MMA_DOWN
                if (small)
                    return nv ? __half2float(__float2half_rn(float(value)))
                              : __bfloat162float(__float2bfloat16_rn(float(value)));
#endif
                return value;
            };
            const double expected = (2 * operand(act(x)) + 2.5 * operand(act(1.5 * x))) * down.cols / 1024;
            for (int j = 0; j < up.rows; ++j) {
                const double actual = y[i * up.rows + j];
                if (!(std::abs(actual - expected) <= expected * (small ? 0.0002 : 0.006))) {
                    std::fprintf(stderr, "row %d channel %d: %.9g vs %.9g\n", i, j, actual, expected);
                    std::exit(1);
                }
            }
        }
    }
};

#if defined(IFN_SMALL_EXPERT_CHANNELS) && !defined(IFN_SMALL_MMA_UP)
void ifn_randomize_panel(ifn_panel &panel) {
    auto *p = panel.work.prompt;
    const int picks = panel.rows * ifn_small_router_top;
    unsigned seed = 127;
    auto randomize = [&](auto *dst, size_t count, auto value) {
        using T = decltype(value(0u));
        std::vector<T> host(count);
        for (auto &x : host) {
            seed = 1664525u * seed + 1013904223u;
            x = value(seed >> 16);
        }
        ifn_check(cudaMemcpy(dst, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    };
    for (auto w : {panel.up, panel.down}) {
        const size_t n = size_t(panel.unique) * w.rows * w.cols;
        randomize(w.data, n / 2, [](unsigned a) { return uint8_t(a); });
        randomize(w.scales, n / 16, [](unsigned a) { return uint8_t(36 + a % 32); });
    }
    auto sample = [](unsigned a) { return (int(a) - 32768) / 32768.f; };
    randomize(p->input, panel.rows * ifn_small_width, sample);
    randomize(p->activation, picks * ifn_small_intermediate, sample);
}

#ifdef IFN_SMALL_SHARED_SCREEN
#include "inkling2_small_shared_screen.cuh"
#endif

// The timing panel has constant rows. Vary every channel here so a
// scatter permutation cannot hide behind equal outputs or cancellation.
void ifn_check_channels(cudaStream_t stream) {
    ifn_panel panel(true, true, 8, 4, stream);
    auto *p = panel.work.prompt;
    constexpr int picks = 8 * ifn_small_router_top;
    ifn_randomize_panel(panel);
    const size_t elements = picks * ifn_small_width;
    auto *control = panel.storage.allocate<float>(elements);
    std::vector<float> a(elements), b(elements);
    ifn_check(cudaDeviceSynchronize());
    for (bool down : {false, true}) {
        const dim3 grid(ifn_small_width / ifn_small_expert_warps, picks / 4);
        const dim3 block(32, ifn_small_expert_warps);
        ifn_small_exact_expert_linear<true, true, true, 4><<<grid, block, 0, stream>>>(
            nullptr, nullptr, down ? p->activation : p->input, control,
            down ? ifn_small_intermediate : ifn_small_width, 0.f, panel.table, p->routes, down, p->order);
        ifn_check(cudaGetLastError());
        ifn_check(ifn_small_prompt_linear<true, 4>(p, panel.table, p->order, picks / 4, down, stream));
        ifn_check(cudaStreamSynchronize(stream));
        const size_t bytes = elements * sizeof(float);
        ifn_check(cudaMemcpy(a.data(), control, bytes, cudaMemcpyDeviceToHost));
        ifn_check(cudaMemcpy(b.data(), down ? p->output : p->up, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), bytes)) {
            std::fprintf(stderr, "NVFP4 %s projection differs from single-channel control\n", down ? "down" : "up");
            std::exit(1);
        }
    }
}
#endif

void ifn_measure(bool nv, int rows, int reuse, cudaStream_t stream) {
    ifn_panel mini(false, nv, rows, reuse, stream), small(true, nv, rows, reuse, stream);
    cudaEvent_t start, stop;
    ifn_check(cudaEventCreate(&start));
    ifn_check(cudaEventCreate(&stop));
    ifn_check(cudaDeviceSynchronize());
    for (int rep = -3; rep < 12; ++rep) {
        for (int side = 0; side < 2; ++side) {
            const bool large = (rep + 1 + side) % 2;
            auto &panel = large ? small : mini;
            ifn_check(cudaEventRecord(start, stream));
            for (int i = 0; i < ifn_steps; ++i)
                panel.launch(large, i);
            ifn_check(cudaEventRecord(stop, stream));
            ifn_check(cudaEventSynchronize(stop));
            float ms;
            ifn_check(cudaEventElapsedTime(&ms, start, stop));
            panel.check_output(large);
            if (rep >= 0)
                std::printf("%s,%d,%d,%d,%s,%d,%.6f\n", nv ? "nvfp4" : "mxfp8",
                            rows, reuse, rep, large ? "small" : "mini", panel.up.rows,
                            1000 * ms / ifn_steps);
        }
    }
    ifn_check(cudaEventDestroy(stop));
    ifn_check(cudaEventDestroy(start));
}

} // namespace

int main(int argc, char **argv) {
    (void)argv;
    if (argc > 1) {
#ifdef IFN_SMALL_SHARED_SCREEN
        if (argc != 2 || (std::strcmp(argv[1], "--screen") && std::strcmp(argv[1], "--check")))
#endif
            return 2;
    }
    cudaStream_t stream;
    ifn_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#if defined(IFN_SMALL_EXPERT_CHANNELS) && !defined(IFN_SMALL_MMA_UP)
    ifn_check_channels(stream);
#ifdef IFN_SMALL_SHARED_SCREEN
    if (argc == 2) {
        ifn_shared_screen(stream, !std::strcmp(argv[1], "--screen"));
        ifn_check(cudaStreamDestroy(stream));
        return 0;
    }
#endif
#endif
    std::puts("format,rows,reuse,rep,model,width,microseconds");
    for (bool nv : {true, false}) {
        ifn_measure(nv, 1, 1, stream);
        for (int reuse : {1, 2, 4, 8})
            ifn_measure(nv, 8, reuse, stream);
    }
    ifn_check(cudaStreamDestroy(stream));
}
