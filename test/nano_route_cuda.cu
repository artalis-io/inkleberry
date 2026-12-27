/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded projection and router comparison with the M4d input. */
#include "cuda/ordered_bf16.hpp"
#include "cuda/ordered_route.hpp"
#include "engine/device_cuda.h"
extern "C" {
#include "cpu/nemochonk/routed.h"
#include "cpu/operators.h"
#include "model/nemochonk/text.h"
}
#include <cmath>
#include <cstdio>
#include <cstring>

struct ifn_route_buffers {
    float x[3072], logits[512], bias[512];
    ifn_cuda::ifn_route_work work;
    uint16_t gate[512][3072];
};

static int ifn_trial(const ifn_device_backend &b, void *stream, ifn_route_buffers *d,
                     const ifn_nano_router &r) {
    float x[3072], expected[512], actual[512];
    ifn_nano_routed ref = {};
    ifn_cuda::ifn_route_work result = {};
    for (size_t i = 0; i < 3072; ++i)
        x[i] = (float)((int)(i % 17) - 8) / 8;
    auto run = [&](unsigned count) {
        return ifn_cuda::ifn_ordered_route(d->logits, d->bias, 512, count, 3.16f, &d->work, stream);
    };
    auto collect = [&]() {
        return run(10) != cudaSuccess ||
               b.copy(b.context, &result, &d->work, sizeof result, IFN_COPY_D2H, stream) ||
               b.sync(b.context, stream);
    };
    float tie[512] = {};
    tie[511] = 0x1p-24f;
    if (run(0) != cudaErrorInvalidValue || run(11) != cudaErrorInvalidValue ||
        b.copy(b.context, d->bias, tie, sizeof tie, IFN_COPY_H2D, stream) ||
        b.copy(b.context, d->logits, tie, sizeof tie, IFN_COPY_H2D, stream) || collect() ||
        result.invalid || result.ids[0] != 511)
        return 1;
    for (unsigned j = 1; j < 10; j++)
        if (result.ids[j] != j - 1)
            return 1;
    tie[0] = NAN;
    if (b.copy(b.context, d->bias, tie, sizeof tie, IFN_COPY_H2D, stream) || collect() ||
        !result.invalid)
        return 1;
    if (ifn_cpu_linear(ifn_cpu_bf16_dot, r.gate, 512, x, 3072, expected) ||
        ifn_nano_route(expected, r.bias, &ref) ||
        b.copy(b.context, d->gate, r.gate, sizeof d->gate, IFN_COPY_H2D, stream) ||
        b.copy(b.context, d->bias, r.bias, sizeof d->bias, IFN_COPY_H2D, stream) ||
        b.copy(b.context, d->x, x, sizeof x, IFN_COPY_H2D, stream) ||
        ifn_cuda::ifn_ordered_linear(d->gate, sizeof d->gate, d->x, 3072, d->logits, 512, stream) ||
        collect() || result.invalid ||
        b.copy(b.context, actual, d->logits, sizeof actual, IFN_COPY_D2H, stream) ||
        b.sync(b.context, stream) || std::memcmp(expected, actual, sizeof expected))
        return 1;
    double max_error = 0, mean = 0;
    for (unsigned j = 0; j < 10; j++) {
        double err = std::fabs((double)result.weights[j] - ref.weights[j]);
        if (result.ids[j] != ref.chosen[j] || !std::isfinite(err))
            return 1;
        mean += err / 10;
        max_error = std::fmax(max_error, err);
    }
    std::printf("512 exact logits, 10 ordered IDs, weights max %.9g mean %.9g\\n", max_error, mean);
    return max_error > 2e-7;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {};
    ifn_nano_text text = {};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr;
    int failed =
        ifn_nano_open(argv[1], 1, nullptr, &owner) || ifn_nano_bind_text(&owner, &text) ||
        text.blocks[3].layer != 5 || b.enter(b.context, 0, &scope) ||
        b.stream_create(b.context, &stream) ||
        b.allocate(b.context, &storage, sizeof(ifn_route_buffers)) ||
        ifn_trial(b, stream, static_cast<ifn_route_buffers *>(storage), text.blocks[3].router);
    if (stream && b.sync(b.context, stream))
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
