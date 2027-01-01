/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded exact attention control. Keep the CPU reference outside timings. */
#include "engine/device_cuda.h"
#include "engine/ordered/sparse.h"
#include <cuda_runtime.h>
extern "C" {
#include "cpu/nemochonk/sparse.h"
#include "platform/host_clock.h"
#include "core/sha256.h"
}
#ifdef IFN_SPARSE_CLOCK_CONTROL
#include "ordered_sparse.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

struct ifn_grid_rows {
    float index[8192 * 128], keys[8192 * 256], values[8192 * 256];
    float iq[512], weights[4], query[4096];
    ifn_sparse_work work;
    float output[4096];
#ifdef IFN_FIXED_REPLAY_CONTROL
    ifn_step_control control;
#endif
    uint8_t scales[32];
    unsigned invalid;
#ifdef IFN_SPARSE_CLOCK_CONTROL
    unsigned long long ticks[32];
#endif
};

static int ifn_trial(const ifn_device_backend &b, void *s, ifn_grid_rows *d, ifn_grid_rows &h) {
    // Repeated signed scores force ties both inside and across the cutoff.
    // Row-specific values make reordered or incorrectly gathered IDs visible.
    for (unsigned i = 0; i < 8192; ++i) {
        h.index[i * 128] = float(int((i * 71) % 521) - 260);
        for (unsigned j = 0; j < 256; ++j) {
            h.keys[i * 256 + j] = float(int((i * 13 + j) % 37) - 18) / 64;
            h.values[i * 256 + j] = float(int((i + j * 7) % 131) - 65) / 64;
        }
    }
    h.iq[0] = 1;
    h.iq[128] = -1;
    h.weights[0] = 1;
    h.weights[1] = -1;
    for (unsigned i = 0; i < 4096; ++i)
        h.query[i] = float(int(i % 41) - 20) / 32;
    if (b.copy(b.context, d, &h, sizeof h, IFN_COPY_H2D, s) || b.sync(b.context, s))
        return 1;
    auto run = [&](unsigned n) {
        return ifn_checked_sparse(n, d->index, d->iq, d->weights, d->keys, d->values, d->query,
                                  &d->work, d->output, s);
    };
    if (run(0) != cudaErrorInvalidValue || run(8193) != cudaErrorInvalidValue)
        return 1;
    const unsigned lengths[] = {1, 31, 32, 33, 35, 65, 66, 128, 129, 257,
                                2047, 2048, 2049, 4096, 4097, 8064, 8192};
    for (unsigned n : lengths) {
        float scratch[8192], ref[4096];
        uint32_t ids[2048];
        if (ifn_nano_sparse(n, h.index, h.iq, h.weights, h.keys, h.values, h.query, scratch, ids,
                            ref) || run(n) || b.sync(b.context, s))
            return 1;
        uint64_t times[5];
        for (auto &elapsed : times) {
            uint64_t begin = ifn_host_now_ns();
            if (!begin || run(n) || b.sync(b.context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (end <= begin)
                return 1;
            elapsed = end - begin;
        }
        std::sort(times, times + 5);
        // Amortize host synchronization separately from single-call latency.
        if (n == 35 || n == 66 || n == 4096 || n == 8064) {
            uint64_t batches[9];
            for (auto &elapsed : batches) {
                uint64_t start = ifn_host_now_ns();
                for (unsigned j = 0; j < 32; ++j)
                    if (run(n))
                        return 1;
                if (b.sync(b.context, s))
                    return 1;
                uint64_t end = ifn_host_now_ns();
                if (!start || end <= start)
                    return 1;
                elapsed = end - start;
            }
            std::sort(batches, batches + 9);
            std::printf("grid %u us %.4f\n", n, double(batches[4]) / 32000.0);
        }
        if (b.copy(b.context, &h.work, &d->work, sizeof h.work, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.output, d->output, sizeof h.output, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || h.work.invalid ||
            std::memcmp(ids, h.work.ids, std::min(n, 2048u) * sizeof *ids))
            return 1;
#ifdef IFN_FIXED_REPLAY_CONTROL
        unsigned span = 1;
        while (span < n) span *= 2;
        h.control = {{0, float(n-1)}, n, span};
        float fixed[4096];
        if (b.copy(b.context, &d->control, &h.control, sizeof h.control, IFN_COPY_H2D, s) ||
            ifn_checked_sparse_fixed(&d->control, d->index, d->iq, d->weights, d->keys, d->values,
                                     d->query, &d->work, d->output, s) ||
            b.copy(b.context, &h.work, &d->work, sizeof h.work, IFN_COPY_D2H, s) ||
            b.copy(b.context, fixed, d->output, sizeof fixed, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || h.work.invalid || std::memcmp(fixed, h.output, sizeof fixed) ||
            std::memcmp(ids, h.work.ids, std::min(n, 2048u) * sizeof *ids))
            return 1;
#endif
        float peak = 0;
        for (unsigned i = 0; i < 4096; ++i) {
            float error = std::fabs(h.output[i] - ref[i]);
            if (!std::isfinite(error) || error > 5e-5f)
                return 1;
            peak = std::fmax(peak, error);
        }
        unsigned char digest[32];
        char hex[65];
        if (!ifn_sha256_hash(h.output, sizeof h.output, digest))
            return 1;
        ifn_sha256_hex(digest, hex);
        std::printf("visible %u rank misses 0 max %.9g median_us %.3f output %s\n", n,
                    (double)peak, (double)times[2] / 1000, hex);
#ifdef IFN_SPARSE_CLOCK_CONTROL
        auto stream = static_cast<cudaStream_t>(s);
        unsigned count = std::min(n, 2048u);
        for (int rep = 0; rep < 5; ++rep) {
            if (count <= 128)
                ifn_cuda::ifn_head_softmax<16><<<16, 256, 0, stream>>>(
                    d->keys, d->query, count, &d->work, d->values, d->output, d->ticks);
            else
                ifn_cuda::ifn_head_softmax<32><<<16, 256, 0, stream>>>(
                    d->keys, d->query, count, &d->work, d->values, d->output, d->ticks);
            float timed[4096];
            if (cudaGetLastError() != cudaSuccess ||
                b.copy(b.context, h.ticks, d->ticks, sizeof h.ticks, IFN_COPY_D2H, s) ||
                b.copy(b.context, timed, d->output, sizeof timed, IFN_COPY_D2H, s) ||
                b.sync(b.context, s) || std::memcmp(timed, h.output, sizeof timed))
                return 1;
            for (unsigned k = 0; k < 32; k += 2)
                std::printf("phase %u %llu %llu\n", n, h.ticks[k], h.ticks[k+1]);
        }
#endif
    }
    // Each head must contribute independently. The final row loses its
    // middle term under ordered FP32 and ties the zero row after ReLU.
    std::fill_n(h.index, 6 * 128, 0.f);
    std::fill_n(h.iq, 512, 0.f);
    for (unsigned head = 0; head < 4; ++head) {
        const unsigned j = 32 * head + 31;
        h.index[head * 128 + j] = h.iq[head * 128 + j] = 1.f;
        h.weights[head] = float(head + 1);
    }
    h.iq[32] = h.iq[33] = 1.f;
    h.index[5 * 128 + 31] = 16777216.f;
    h.index[5 * 128 + 32] = 1.f;
    h.index[5 * 128 + 33] = -16777216.f;
    const unsigned expected_ids[] = {3, 2, 1, 0, 4, 5};
    auto probe = [&]() {
        return b.copy(b.context, d, &h, sizeof h, IFN_COPY_H2D, s) || run(6) ||
               b.copy(b.context, &h.work, &d->work, sizeof h.work, IFN_COPY_D2H, s) ||
               b.sync(b.context, s);
    };
    if (probe() || h.work.invalid || std::memcmp(expected_ids, h.work.ids, sizeof expected_ids))
        return 1;
    h.iq[511] = -INFINITY;
    if (probe() || !(h.work.invalid & 1u))
        return 1;
    h.work.invalid = 0;
    auto check = [&](unsigned count) {
        return ifn_checked_sparse_status(&d->work, d->scales, count, &d->invalid, s);
    };
    if (check(0) != cudaErrorInvalidValue || check(33) != cudaErrorInvalidValue)
        return 1;
    auto verify = [&](unsigned n, unsigned expected) {
        return check(n) || b.copy(b.context, &h.invalid, &d->invalid, sizeof h.invalid,
                                  IFN_COPY_D2H, s) || b.sync(b.context, s) || h.invalid != expected;
    };
    h.invalid = 2;
    h.scales[8] = 255;
    if (b.copy(b.context, d, &h, sizeof h, IFN_COPY_H2D, s) || verify(8, 2) ||
        verify(9, 3) || verify(8, 3))
        return 1;
    h.invalid = 0;
    h.scales[8] = 254;
    h.scales[31] = 255;
    if (b.copy(b.context, d, &h, sizeof h, IFN_COPY_H2D, s) || verify(31, 0) || verify(32, 1))
        return 1;
    h.invalid = 0;
    h.work.invalid = 4;
    if (b.copy(b.context, d, &h, sizeof h, IFN_COPY_H2D, s) || verify(9, 1))
        return 1;
    return 0;
}

int main() {
    auto host = std::make_unique<ifn_grid_rows>();
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof *host) ||
                 ifn_trial(b, s, static_cast<ifn_grid_rows *>(storage), *host);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
