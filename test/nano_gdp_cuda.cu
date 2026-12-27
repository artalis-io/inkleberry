/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* GPU differential consumer. Always use tools/run_cuda_smoke.py. */
#include "cuda/ordered_gdp.hpp"
#include "cuda/ordered_bf16.hpp"
#include "engine/device_cuda.h"
extern "C" {
#include "cpu/nemochonk/mixer.h"
#include "engine/nemochonk/history.h"
#include "engine/nemochonk/gdp_weights.h"
#include "cuda_abi.h"
}
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

struct ifn_gdp_buffers {
    ifn_cuda::ifn_gdp_coefficients weights;
    float input[3072], output[3072];
    ifn_cuda::ifn_gdp_input x;
    ifn_cuda::ifn_gdp_result result;
};

static bool ifn_decode(const uint8_t *data, float *out, size_t count) {
    for (size_t i = 0; i < count; i++)
        if (ifn_cpu_decode_bf16(data + 2 * i, out + i))
            return false;
    return true;
}

static bool ifn_coefficients(const ifn_nano_gdp &g, ifn_cuda::ifn_gdp_coefficients &w) {
    for (size_t i = 0; i < 16896; i++) {
        const uint8_t *taps = i < 3072    ? g.q_taps + 8 * i
                              : i < 12288 ? g.k_taps + 8 * (i - 3072)
                                          : g.v_taps + 8 * (i - 12288);
        if (!ifn_decode(taps, w.taps[i], 4))
            return false;
    }
    return ifn_decode(g.a_log, w.a_log, 24) && ifn_decode(g.dt, w.bias, 24) &&
           ifn_decode(g.gain, w.gain, 1536);
}

template <size_t Rows, size_t Cols>
static bool ifn_project(const uint16_t (&matrix)[Rows][Cols], const float *input, float *output,
                        void *stream) {
    return ifn_cuda::ifn_ordered_linear(matrix, sizeof matrix, input, Cols, output, Rows, stream,
                                        true) != cudaSuccess;
}

static int ifn_replay(const ifn_nano_gdp &g, const ifn_device_backend &b, void *stream,
                      ifn_gdp_buffers *device, ifn_gdp_buffers &host, ifn_nano_history *lanes,
                      ifn_nano_workspace &w, ifn_nano_device_history &history,
                      ifn_nano_gdp_matrices *m) {
    auto state = std::make_unique<ifn_cuda::ifn_gdp_state>();
    if (ifn_nano_upload_gdp_matrices(&b, stream, &g, m, sizeof *m - 1) != IFN_INVALID_ARGUMENT ||
        ifn_nano_upload_gdp_matrices(&b, stream, &g, m, sizeof *m))
        return 1;
    if (!ifn_coefficients(g, host.weights) || b.copy(b.context, &device->weights, &host.weights,
                                                     sizeof host.weights, IFN_COPY_H2D, stream))
        return 1;
    const size_t channels[] = {0, 31, 32, 1536, 3071, 0};
    double maximum = 0, total = 0;
    size_t bad = 0, conv = 0, gate = 0;
    for (size_t t = 0; t < 6; t++) {
        if (t == 0 || t == 5) {
            std::memset(lanes, 0, 2 * sizeof *lanes);
            if (t && ifn_nano_history_reset(&history))
                return 1;
        }
        size_t old = history.position % 2, fresh = 1 - old;
        const void *current = nullptr;
        void *next = nullptr;
        if (ifn_nano_history_gdp(&history, 0, sizeof *state, &current, &next))
            return 1;
        auto src = static_cast<const ifn_cuda::ifn_gdp_state *>(current);
        auto dst = static_cast<ifn_cuda::ifn_gdp_state *>(next);
        float input[3072] = {};
        input[channels[t]] = 1;
        if (ifn_nano_mixer(&g, ifn_cpu_bf16_dot, input, lanes + old, lanes + fresh, &w, false))
            return 1;
        auto launch = [&](ifn_cuda::ifn_gdp_state *dest) {
            return ifn_cuda::ifn_ordered_gdp(&device->weights, &device->x, src, dest,
                                             &device->result, stream);
        };
        if (t == 2) {
            // Cancel a different input after the device has written its candidate.
            // Retrying must read the previously committed bank.
            auto cancel = [](void *) { return true; };
            if (ifn_cuda_memset_async(&device->x, 0, sizeof host.x, stream) ||
                launch(dst) != cudaSuccess ||
                ifn_nano_history_finish(&history, cancel, nullptr) != IFN_CANCELLED ||
                history.position != t ||
                ifn_nano_history_gdp(&history, 0, sizeof *state, &current, &next) ||
                current != src || next != dst)
                return 1;
        }
        auto &x = device->x;
        if (b.copy(b.context, device->input, input, sizeof input, IFN_COPY_H2D, stream) ||
            ifn_project(m->q, device->input, x.projected, stream) ||
            ifn_project(m->k, device->input, x.projected + 3072, stream) ||
            ifn_project(m->v, device->input, x.projected + 12288, stream) ||
            ifn_project(m->gate, device->input, x.gate, stream) ||
            ifn_project(m->decay, device->input, x.decay, stream) ||
            ifn_project(m->beta, device->input, x.beta, stream) ||
            launch(const_cast<ifn_cuda::ifn_gdp_state *>(src)) != cudaErrorInvalidValue ||
            launch(dst) != cudaSuccess ||
            ifn_project(m->out, device->result.output, device->output, stream) ||
            b.copy(b.context, &host.x, &x, sizeof host.x, IFN_COPY_D2H, stream) ||
            b.copy(b.context, host.output, device->output, sizeof host.output, IFN_COPY_D2H,
                   stream) ||
            b.copy(b.context, state.get(), dst, sizeof *state, IFN_COPY_D2H, stream) ||
            b.copy(b.context, &host.result, &device->result, sizeof host.result, IFN_COPY_D2H,
                   stream) ||
            ifn_nano_history_finish(&history, nullptr, nullptr) ||
            history.position != (t == 5 ? 1 : t + 1))
            return 1;
        if (std::memcmp(host.x.projected, w.projected, sizeof w.projected) ||
            std::memcmp(host.x.gate, w.gate, sizeof w.gate) ||
            std::memcmp(host.x.beta, w.beta, sizeof w.beta) ||
            std::memcmp(host.x.decay, w.decay, sizeof w.decay) ||
            std::memcmp(host.output, w.output, sizeof w.output)) {
            std::fprintf(stderr, "GDP projected input or output mismatch at step %zu\n", t);
            return 1;
        }
        for (size_t i = 0; i < 16896; i++)
            conv += host.result.conv[i] != w.conv[i];
        for (size_t i = 0; i < 1536; i++)
            gate += host.result.output[i] != w.gated[i];
        for (size_t h = 0; h < 24; h++)
            for (size_t r = 0; r < 64; r++)
                for (size_t k = 0; k < 128; k++) {
                    double error =
                        std::fabs((double)state->state[h][r][k] - lanes[fresh].state[h][r][k]);
                    if (!std::isfinite(error))
                        return 1;
                    bad += error > 2e-6;
                    maximum = std::fmax(maximum, error);
                    total += error;
                }
    }
    std::printf("GDP state max %.9g mean %.9g misses %zu conv %zu gate %zu\n", maximum,
                total / (6 * 24 * 64 * 128), bad, conv, gate);
    return bad || conv || gate;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    auto host = std::make_unique<ifn_gdp_buffers>();
    auto lanes = std::make_unique<ifn_nano_history[]>(2);
    auto work = std::make_unique<ifn_nano_workspace>();
    ifn_nano_checkpoint owner = {};
    ifn_nano_gdp g = {};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr, *matrices = nullptr;
    ifn_nano_device_history history = {};
    int failed =
        ifn_nano_open(argv[1], 6, nullptr, &owner) || ifn_nano_bind_gdp(owner.shards, 4, 0, &g) ||
        b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
        b.allocate(b.context, &storage, sizeof *host) ||
        b.allocate(b.context, &matrices, sizeof(ifn_nano_gdp_matrices)) ||
        ifn_nano_history_prepare(&history, 5, 64u << 20, &b, stream, ifn_cuda_memset_async) ||
        ifn_replay(g, b, stream, static_cast<ifn_gdp_buffers *>(storage), *host, lanes.get(), *work,
                   history, static_cast<ifn_nano_gdp_matrices *>(matrices));
    if (ifn_nano_history_close(&history))
        return 1;
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (matrices && b.release(b.context, matrices))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    ifn_nano_close(&owner);
    return failed;
}
