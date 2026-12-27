/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Compare every head against the scalar control on checkpoint basis rows. */
#include "cuda/ordered_sparse.hpp"
#include "engine/device_cuda.h"
extern "C" {
#include "cpu/nemochonk/sparse.h"
}
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>

struct ifn_rows {
    float keys[2049 * 256], values[2049 * 256], index[2049 * 128], q[4096], iq[512], coeff[4];
};

struct ifn_sparse_buffers {
    ifn_rows rows;
    ifn_cuda::ifn_sparse_work work;
    float out[4096];
};

static int ifn_trial(const ifn_device_backend &b, void *stream, ifn_sparse_buffers *device,
                     ifn_sparse_buffers &host) {
    auto &x = host.rows;
    auto &d = device->rows;
    auto launch = [&](unsigned n) {
        return ifn_cuda::ifn_ordered_sparse(n, d.index, d.iq, d.coeff, d.keys, d.values, d.q,
                                            &device->work, device->out, stream);
    };
    if (launch(0) != cudaErrorInvalidValue || launch(8193) != cudaErrorInvalidValue ||
        b.copy(b.context, &d, &x, sizeof x, IFN_COPY_H2D, stream))
        return 1;
    const unsigned lengths[] = {1, 2047, 2048, 2049};
    for (unsigned n : lengths) {
        float scratch[2049], expected[4096];
        uint32_t ids[2048];
        if (ifn_nano_sparse(n, x.index, x.iq, x.coeff, x.keys, x.values, x.q, scratch, ids,
                            expected) ||
            launch(n) != cudaSuccess ||
            b.copy(b.context, &host.work, &device->work, sizeof host.work, IFN_COPY_D2H, stream) ||
            b.copy(b.context, host.out, device->out, sizeof host.out, IFN_COPY_D2H, stream) ||
            b.sync(b.context, stream) || host.work.invalid)
            return 1;
        unsigned count = n > 2048 ? 2048 : n;
        size_t bad = 0;
        for (unsigned i = 0; i < count; i++)
            bad += ids[i] != host.work.ids[i];
        double max_error = 0, mean = 0;
        for (size_t i = 0; i < 4096; i++) {
            double err = std::fabs((double)expected[i] - host.out[i]);
            if (!std::isfinite(err))
                return 1;
            max_error = std::fmax(max_error, err);
            mean += err / 4096;
        }
        std::printf("visible %u rank misses %zu max %.9g mean %.9g\n", n, bad, max_error, mean);
        if (bad || max_error > 5e-5)
            return 1;
    }
    x.index[0] = NAN;
    return b.copy(b.context, d.index, x.index, sizeof(float), IFN_COPY_H2D, stream) ||
           launch(1) != cudaSuccess ||
           b.copy(b.context, &host.work, &device->work, sizeof host.work, IFN_COPY_D2H, stream) ||
           b.sync(b.context, stream) || !(host.work.invalid & 1u);
}

int main() {
    auto host = std::make_unique<ifn_sparse_buffers>();
    static_assert(sizeof(ifn_rows) == 1315972 * sizeof(float));
    if (std::fread(&host->rows, 1, sizeof(ifn_rows), stdin) != sizeof(ifn_rows) ||
        std::fgetc(stdin) != EOF || std::ferror(stdin))
        return 1;
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
                 b.allocate(b.context, &storage, sizeof *host) ||
                 ifn_trial(b, stream, static_cast<ifn_sparse_buffers *>(storage), *host);
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
