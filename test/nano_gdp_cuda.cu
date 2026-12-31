/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* GPU differential consumer. Always use tools/run_cuda_smoke.py. */
#include "engine/ordered/checked.h"
#include "engine/ordered/scaled.h"
#include <cuda_bf16.h>
#include <vector>
#include <cuda_runtime.h>
#include "engine/device_cuda.h"
extern "C" {
#include "cpu/nemochonk/mixer.h"
#include "cpu/nemochonk/block.h"
#include "cpu/nemochonk/round.h"
#include "engine/nemochonk/scaled_step.h"
#include "engine/nemochonk/residual_step.h"
#include "engine/nemochonk/history.h"
#include "engine/nemochonk/gdp_step.h"
#include "cuda_abi.h"
}
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

struct ifn_gdp_buffers {
    ifn_gdp_coefficients weights;
    uint16_t staging[9216 * 4];
    float input[3072], output[3072];
    ifn_gdp_input x;
    ifn_gdp_result result;
    ifn_nano_residual_scratch scratch;
    ifn_nano_device_rows embedding, mixed;
    float feed[3072];
    ifn_nano_dense_scratch dense;
    ifn_nano_device_rows final_rows;
};

/* Keep the original CUDA float expression as a diagnostic control. */
static __global__ void ifn_float_control(float *v) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float y = fmaxf(0, 16 * tanhf(v[i] / 16));
    v[i] = __bfloat162float(__float2bfloat16_rn(y * y));
}

static int ifn_activation_check(const ifn_device_backend &b, void *s, ifn_nano_scaled_scratch *w) {
    float *scratch = w->divisors;
    constexpr unsigned n = 0x7f80;
    std::vector<float> x(n), old(n), actual(n), exact(n);
    for (unsigned i = 0; i < n; i++) {
        uint32_t bits = i << 16;
        std::memcpy(&x[i], &bits, sizeof bits);
    }
    if (b.copy(b.context, scratch, x.data(), n * sizeof(float), IFN_COPY_H2D, s))
        return 1;
    ifn_float_control<<<n / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(scratch);
    if (cudaGetLastError() ||
        b.copy(b.context, old.data(), scratch, n * sizeof(float), IFN_COPY_D2H, s) ||
        b.sync(b.context, s) ||
        b.copy(b.context, scratch, x.data(), n * sizeof(float), IFN_COPY_H2D, s) ||
        ifn_checked_dense_square(scratch, n, 16, s) ||
        b.copy(b.context, actual.data(), scratch, n * sizeof(float), IFN_COPY_D2H, s) ||
        b.sync(b.context, s))
        return 1;
    if (ifn_nano_prepare_curve(&b, s, w) ||
        b.copy(b.context, scratch, x.data(), n * sizeof(float), IFN_COPY_H2D, s) ||
        ifn_checked_curve_square(scratch, n, w->curve, n - 1, s) != cudaErrorInvalidValue ||
        ifn_checked_curve_square(scratch, n, w->curve, n, s) ||
        b.copy(b.context, exact.data(), scratch, n * sizeof(float), IFN_COPY_D2H, s) ||
        b.sync(b.context, s))
        return 1;
    unsigned prior = 0, scalar = 0, errors = 0, curve_errors = 0;
    for (unsigned i = 0; i < n; ++i) {
        float a = 16 * std::tanh(x[i] / 16);
        float y = 16 * (float)std::tanh((double)x[i] / 16);
        float expected = ifn_nano_round(y * y);
        curve_errors += exact[i] != ifn_nano_round(a * a);
        prior += old[i] != expected;
        scalar += ifn_nano_round(a * a) != expected;
        errors += actual[i] != expected;
        if (x[i] == 5.53125f)
            std::printf("dense midpoint %.9g previous %.9g scalar %.9g current %.9g\n",
                        (double)x[i], (double)old[i], (double)ifn_nano_round(a * a),
                        (double)actual[i]);
    }
    std::printf("dense activation vs double tanh %u previous %u scalar %u current %u\n", n, prior,
                scalar, errors);
    std::printf("dense activation vs host tanhf %u curve misses %u\n", n, curve_errors);
    return errors != 0 || curve_errors != 0;
}

static bool ifn_decode(const uint8_t *data, float *out, size_t count) {
    for (size_t i = 0; i < count; i++)
        if (ifn_cpu_decode_bf16(data + 2 * i, out + i))
            return false;
    return true;
}

static bool ifn_coefficients(const ifn_nano_gdp &g, ifn_gdp_coefficients &w) {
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

static int ifn_replay(const ifn_nano_gdp &g, const ifn_device_backend &b, void *stream,
                      ifn_gdp_buffers *device, ifn_gdp_buffers &host, ifn_nano_history *lanes,
                      ifn_nano_workspace &w, ifn_nano_device_history &history,
                      ifn_nano_gdp_matrices *m) {
    auto state = std::make_unique<ifn_gdp_state>();
    if (ifn_nano_upload_gdp_matrices(&b, stream, &g, m, sizeof *m - 1) != IFN_INVALID_ARGUMENT ||
        ifn_nano_upload_gdp_matrices(&b, stream, &g, m, sizeof *m))
        return 1;
    auto expected = std::make_unique<ifn_gdp_coefficients>();
    if (!ifn_coefficients(g, *expected) ||
        ifn_nano_upload_gdp_coefficients(&b, stream, &g, device->staging, 9216 * 4 - 1,
                                         &device->weights) != IFN_LIMIT ||
        ifn_nano_upload_gdp_coefficients(&b, stream, &g, device->staging, 9216 * 4,
                                         &device->weights) ||
        b.copy(b.context, &host.weights, &device->weights, sizeof host.weights, IFN_COPY_D2H,
               stream) ||
        b.sync(b.context, stream) ||
        std::memcmp(&host.weights, expected.get(), sizeof host.weights))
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
        auto src = static_cast<const ifn_gdp_state *>(current);
        auto dst = static_cast<ifn_gdp_state *>(next);
        float input[3072] = {};
        input[channels[t]] = 1;
        if (ifn_nano_mixer(&g, ifn_cpu_bf16_dot, input, lanes + old, lanes + fresh, &w, false))
            return 1;
        auto launch = [&](size_t mixer) {
            return ifn_nano_gdp_step(&history, mixer, m, &device->weights, device->input,
                                     &device->x, &device->result, device->output);
        };
        if (launch(32) != IFN_INVALID_ARGUMENT ||
            ifn_checked_gdp(&device->weights, &device->x, src, const_cast<ifn_gdp_state *>(src),
                            &device->result, stream) != cudaErrorInvalidValue)
            return 1;
        if (t == 2) {
            // Cancel a different input after the device has written its candidate.
            // Retrying must read the previously committed bank.
            auto cancel = [](void *) { return true; };
            if (ifn_cuda_memset_async(device->input, 0, sizeof input, stream) ||
                launch(0) != IFN_OK ||
                ifn_nano_history_finish(&history, cancel, nullptr) != IFN_CANCELLED ||
                history.position != t ||
                ifn_nano_history_gdp(&history, 0, sizeof *state, &current, &next) ||
                current != src || next != dst)
                return 1;
        }
        auto &x = device->x;
        if (b.copy(b.context, device->input, input, sizeof input, IFN_COPY_H2D, stream) ||
            launch(0) != IFN_OK ||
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

static int ifn_match(const char *label, unsigned t, const float *actual, const float *expected,
                     size_t count) {
    size_t bad = 0;
    double peak = 0, mean = 0;
    for (size_t i = 0; i < count; ++i) {
        double err = std::fabs((double)actual[i] - expected[i]);
        if (!std::isfinite(err))
            return 1;
        peak = std::fmax(peak, err);
        mean += err / (double)count;
        bad += actual[i] != expected[i];
    }
    std::printf("token %u %s misses %zu/%zu max %.9g mean %.9g\n", t, label, bad, count, peak,
                mean);
    return bad != 0;
}

/* Reuse the already uploaded layer-zero weights after the basis controls. */
static int ifn_connected(const ifn_nano_text &text, ifn_nano_device_history &h, ifn_gdp_buffers *d,
                         ifn_gdp_buffers &host, ifn_nano_gdp_matrices *m, ifn_nano_workspace &ref,
                         ifn_nano_history *lanes, ifn_nano_scaled_scratch *scaled,
                         unsigned *invalid) {
    auto f = std::make_unique<ifn_nano_feed>();
    auto &b = h.memory;
    auto &block = text.blocks[0];
    const uint32_t ids[] = {1, 42};
    if (ifn_nano_history_reset(&h) || ifn_nano_device_embed(&h, &text, 262144, &d->scratch,
                                                            &d->embedding) != IFN_INVALID_ARGUMENT)
        return 1;
    std::memset(lanes, 0, 2 * sizeof *lanes);
    for (unsigned t = 0; t < 2; ++t) {
        ifn_nano_streams embedding, mixed, final_rows;
        float input[3072], feed[3072];
        if (ifn_nano_embed(&text, ids[t], &embedding) ||
            ifn_nano_read(&block.attention, &embedding, input) ||
            ifn_nano_mixer(&block.gdp, ifn_cpu_bf16_dot, input, lanes + t, lanes + 1 - t, &ref,
                           false) ||
            ifn_nano_write(&block.attention, &embedding, ref.output, nullptr, &mixed) ||
            ifn_nano_read(&block.feed, &mixed, feed) ||
            ifn_nano_finish(text.owner, &block, &embedding, ref.output, f.get(), &final_rows,
                            false))
            return 1;
        if (ifn_nano_device_embed(&h, &text, ids[t], &d->scratch, &d->embedding) ||
            ifn_nano_device_read(&h, &block.attention, &d->scratch, &d->embedding, d->input) ||
            ifn_nano_gdp_step(&h, 0, m, &d->weights, d->input, &d->x, &d->result, d->output) ||
            ifn_nano_device_write(&h, &block.attention, &d->scratch, &d->embedding, d->output,
                                  nullptr, &d->mixed) ||
            ifn_nano_device_read(&h, &block.feed, &d->scratch, &d->mixed, d->feed) ||
            ifn_nano_device_dense(&h, &block, d->feed, &d->dense, scaled, invalid) ||
            ifn_nano_device_write(&h, &block.feed, &d->scratch, &d->mixed, d->dense.shared, nullptr,
                                  &d->final_rows) ||
            b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, h.stream) ||
            b.sync(b.context, h.stream))
            return 1;
        int failed = ifn_match("embedding", t, host.embedding.data, embedding.x[0], 3072);
        for (size_t j = 1; j < 3; j++)
            failed |=
                ifn_match("broadcast", t, host.embedding.data + 3072 * j, embedding.x[j], 3072);
        failed |= ifn_match("normalized", t, host.input, input, 3072);
        failed |= ifn_match("conv", t, host.result.conv, ref.conv, 16896);
        failed |= ifn_match("gated", t, host.result.output, ref.gated, 1536);
        failed |= ifn_match("mixer", t, host.output, ref.output, 3072);
        for (size_t j = 0; j < 3; j++)
            failed |= ifn_match("mixed", t, host.mixed.data + 3072 * j, mixed.x[j], 3072);
        failed |= ifn_match("feed", t, host.feed, feed, 3072);
        failed |= ifn_match("activation", t, host.dense.hidden, f->hidden, 12288);
        failed |= ifn_match("dense", t, host.dense.shared, f->shared, 3072);
        for (size_t j = 0; j < 3; j++)
            failed |= ifn_match("final", t, host.final_rows.data + 3072 * j, final_rows.x[j], 3072);
        if (failed || ifn_nano_history_finish(&h, nullptr, nullptr))
            return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    auto host = std::make_unique<ifn_gdp_buffers>();
    auto lanes = std::make_unique<ifn_nano_history[]>(2);
    auto work = std::make_unique<ifn_nano_workspace>();
    ifn_nano_checkpoint owner = {};
    ifn_nano_text text = {};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr, *matrices = nullptr, *scaled = nullptr;
    unsigned invalid = 0;
    ifn_nano_device_history history = {};
    int failed =
        ifn_nano_open(argv[1], 6, nullptr, &owner) || ifn_nano_bind_text(&owner, &text) ||
        b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
        b.allocate(b.context, &storage, sizeof *host) ||
        b.allocate(b.context, &matrices, sizeof(ifn_nano_gdp_matrices)) ||
        b.allocate(b.context, &scaled, sizeof(ifn_nano_scaled_scratch)) ||
        ifn_nano_history_prepare(&history, 5, 64u << 20, &b, stream, ifn_cuda_memset_async) ||
        ifn_activation_check(b, stream, static_cast<ifn_nano_scaled_scratch *>(scaled)) ||
        ifn_replay(text.blocks[0].gdp, b, stream, static_cast<ifn_gdp_buffers *>(storage), *host,
                   lanes.get(), *work, history, static_cast<ifn_nano_gdp_matrices *>(matrices)) ||
        ifn_connected(text, history, static_cast<ifn_gdp_buffers *>(storage), *host,
                      static_cast<ifn_nano_gdp_matrices *>(matrices), *work, lanes.get(),
                      static_cast<ifn_nano_scaled_scratch *>(scaled), &invalid);
    if (ifn_nano_history_close(&history))
        return 1;
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (scaled && b.release(b.context, scaled))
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
