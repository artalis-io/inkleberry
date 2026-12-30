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
    uint8_t scales[32];
    unsigned invalid;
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
    const unsigned lengths[] = {1, 31, 32, 33, 65, 257, 2047, 2048, 2049, 4097, 8192};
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
        if (b.copy(b.context, &h.work, &d->work, sizeof h.work, IFN_COPY_D2H, s) ||
            b.copy(b.context, h.output, d->output, sizeof h.output, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || h.work.invalid ||
            std::memcmp(ids, h.work.ids, std::min(n, 2048u) * sizeof *ids))
            return 1;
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
