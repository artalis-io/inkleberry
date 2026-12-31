/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded qualification executable. Compare every digest to the original
 * paired adapter before considering timings. Rotate more than 192 MiB. */
#include "engine/device_cuda.h"
#include "engine/ordered/scaled.h"
extern "C" {
#include "core/sha256.h"
#include "platform/host_clock.h"
}
#include <algorithm>
#include "nano_mx8_wave.cuh"
#include <cstring>
#include <cmath>
#include <cstdio>

namespace ifn_cuda {
struct ifn_fixture {
    alignas(32) uint8_t packed[256 * 1024 * 1024];
    float input[12288], source[12288], output[12288], rows[9216], extra[3072], factors[6];
    unsigned invalid;
    uint8_t powers[384];
};

static __global__ void ifn_fill(ifn_fixture *d, unsigned offset, unsigned n, unsigned copies,
                                unsigned q) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 12288)
        d->source[i] = d->input[i] = float(int(i % 27) - 13) / 8;
    if (i < 9216)
        d->rows[i] = float(int(i % 521) - 260) / 16;
    if (i < 3072)
        d->extra[i] = float(int(i % 33) - 16) / 8;
    if (i < 6)
        d->factors[i] = (i + 1) / 7.0f;
    if (!i)
        d->invalid = 0;
    for (unsigned j = i; j < copies * n; j += gridDim.x * blockDim.x) {
        unsigned base = j - j % n, local = j % n;
        unsigned width = n;
        if (q) {
            width = local < q ? q : (n - q) / 2;
            if (local >= q)
                base += q + (local - q) / width * width;
        }
        auto p = d->packed + offset + base / 32 * 33;
        unsigned bits = (j * 2654435761u) ^ (j >> 7);
        p[j - base] = (bits >> 24) & 0xbf;
        if (!(j % 32))
            p[width + (j - base) / 32] = 123 + (bits >> 29);
    }
}

static int ifn_measure(const ifn_device_backend &b, ifn_fixture *d, void *s, unsigned rows,
                       unsigned cols, unsigned offset) {
    unsigned n = rows * cols, bytes = n / 32 * 33;
    unsigned copies = (sizeof d->packed - 32) / bytes;
    unsigned q = rows == 4608 ? 4096 * cols : 0;
    ifn_fill<<<1024, 256, 0, static_cast<cudaStream_t>(s)>>>(d, offset, n, copies, q);
    if (cudaGetLastError() != cudaSuccess)
        return 1;
    auto run = [&](unsigned i, bool trial) -> int {
        constexpr unsigned span = IFN_MX8_THREADS / 32 * IFN_MX8_ROWS;
        static_assert(span <= 8 && 8 % span == 0);
        auto stream = static_cast<cudaStream_t>(s);
        auto x = reinterpret_cast<const float4 *>(d->input);
        if (trial && rows != 3072 && ifn_ordered_dynamic_fp8(
                d->input, cols, 32, 0, d->powers, cols / 32, s, d->source) != cudaSuccess)
            return 1;
        auto w = d->packed + offset + i * bytes;
        if (q) {
            unsigned a = q / 32 * 33, k = (bytes - a) / 2;
            ifn_mxfp8_projection views[] = {{w, a, d->output, 4096},
                {w + a, k, d->output + 4096, 256}, {w + a + k, k, d->output + 4352, 256}};
            if (trial) {
                ifn_mxfp8_triplet<<<rows / span, IFN_MX8_THREADS, 0, stream>>>(
                    views[0], views[1], views[2], x, cols / 32);
                return cudaGetLastError();
            }
            return ifn_checked_mxfp8_triplet(views, d->input, d->source, cols, d->powers, s);
        }
        if (trial) {
            auto weights = reinterpret_cast<const uint4 *>(w);
            if (rows == 3072)
                ifn_mxfp8_write<<<rows / span, IFN_MX8_THREADS, 0, stream>>>(
                    weights, w + n, x, cols / 32, d->output, d->rows, offset ? nullptr : d->extra,
                    d->factors, &d->invalid, d->output + rows);
            else
                ifn_mxfp8_project_rows<IFN_MX8_ROWS><<<rows / span, IFN_MX8_THREADS, 0, stream>>>(
                    weights, w + n, x, d->output, rows, cols / 32);
            return cudaGetLastError();
        }
        if (rows == 3072)
            return ifn_checked_mxfp8_write(w, n, w + n, n / 32, d->input, cols, d->powers,
                d->output, rows, d->rows, offset ? nullptr : d->extra, d->factors, &d->invalid,
                d->output + rows, s);
        return ifn_checked_mxfp8_project(w, n, w + n, n / 32, d->input, d->source, cols,
                                         d->powers, d->output, rows, s);
    };
    float host[12288];
    unsigned size = rows == 3072 ? 12288 : rows, invalid = 1;
    unsigned char hash[32];
    char hex[65];
    float expected[12288];
    if (run(0, false) ||
        b.copy(b.context, expected, d->output, size * sizeof(float), IFN_COPY_D2H, s) ||
        b.sync(b.context, s) ||
        cudaMemsetAsync(d->output, 255, sizeof d->output, static_cast<cudaStream_t>(s)) ||
        run(0, true) || b.copy(b.context, host, d->output, size * sizeof(float), IFN_COPY_D2H, s) ||
        b.copy(b.context, &invalid, &d->invalid, sizeof invalid, IFN_COPY_D2H, s) ||
        b.sync(b.context, s) || invalid || std::memcmp(host, expected, size * sizeof(float)) ||
        !ifn_sha256_hash(host, size * sizeof(float), hash))
        return 1;
    for (unsigned i = 0; i < size; ++i)
        if (!std::isfinite(host[i]))
            return 1;
    ifn_sha256_hex(hash, hex);
    std::printf("exact %u %u %u %s\n", rows, cols, offset, hex);
    if (offset)
        return 0;
    for (unsigned arm = 0; arm < 3; ++arm) {
        double us[9];
        const unsigned batch = copies * 16;
        for (unsigned rep = 0; rep < 10; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < batch; ++i)
                if (run(i % copies, arm == 1))
                    return 1;
            if (b.sync(b.context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                us[rep - 1] = double(end - start) / (1000 * batch);
        }
        std::sort(us, us + 9);
        std::printf("wave %u %u %u %.4f\n", rows, cols, arm, us[4]);
    }
    return 0;
}

static int ifn_run_projection(const ifn_device_backend &b, ifn_fixture *d, void *s) {
    for (unsigned offset : {16u, 0u})
        if (ifn_measure(b, d, s, 3072, 4096, offset) || ifn_measure(b, d, s, 3072, 12288, offset) ||
            ifn_measure(b, d, s, 4096, 3072, offset) || ifn_measure(b, d, s, 12288, 3072, offset) ||
            ifn_measure(b, d, s, 4608, 3072, offset) || ifn_measure(b, d, s, 512, 3072, offset))
            return 1;
    return 0;
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof(ifn_fixture)) ||
                 ifn_run_projection(b, static_cast<ifn_fixture *>(storage), s);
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
