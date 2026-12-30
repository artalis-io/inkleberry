/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Bitwise comparison of disjoint and in-place conversion, including invalid groups. */
#include "engine/device_cuda.h"
#include "cuda/ordered_mx.hpp"
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
constexpr unsigned ifn_groups = 256 * 4 + 3;
struct ifn_fixture {
    float source[ifn_groups * 128], control[ifn_groups * 128], result[ifn_groups * 128];
    uint8_t expected[ifn_groups], scales[ifn_groups];
};

static int ifn_probe(ifn_device_backend &b, ifn_fixture *d, void *s) {
    auto h = std::make_unique<ifn_fixture>();
    auto data = std::make_unique<ifn_fixture>();
    for (unsigned width : {32u, 128u}) {
        unsigned n = width * ifn_groups;
        auto convert = [&](const float *source) {
            return ifn_cuda::ifn_ordered_dynamic_fp8(d->result, n, width, 0, d->scales,
                                                     ifn_groups, s, source);
        };
        if (convert(d->result + 1) != cudaErrorInvalidValue ||
            convert(reinterpret_cast<float *>(d->scales)) != cudaErrorInvalidValue)
            return 1;
        for (unsigned i = 0; i < ifn_groups; ++i) {
            // Adjacent encodings at the 0.875 frexp boundary, and maximal mantissa.
            unsigned bits = (i / 4 % 256) << 23;
            bits |= i % 4 == 3 ? 0x7fffffu : 0x5fffffu + i % 4;
            if (i >= 1024)
                bits = i == 1024 ? 0 : i == 1025 ? 1 : 0x7f800000u;
            for (unsigned j = 0; j < width; ++j) {
                unsigned v = (j ? bits / (1 + j % 9) : bits) | ((j & 1u) << 31);
                std::memcpy(&h->source[i * width + j], &v, sizeof v);
            }
        }
        std::memcpy(h->control, h->source, n * sizeof(float));
        if (b.copy(b.context, d, h.get(), sizeof *d, IFN_COPY_H2D, s) ||
            ifn_cuda::ifn_ordered_dynamic_fp8(d->control, n, width, 0, d->expected, ifn_groups, s) ||
            convert(d->source) || b.copy(b.context, data.get(), d, sizeof *d, IFN_COPY_D2H, s) ||
            b.sync(b.context, s) || std::memcmp(data->source, h->source, n * sizeof(float)) ||
            std::memcmp(data->control, data->result, n * sizeof(float)) ||
            std::memcmp(data->expected, data->scales, ifn_groups))
            return 1;
        std::printf("width %u: %u exact groups, source intact\n", width, ifn_groups);
    }
    return 0;
}
}

int main() {
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *d = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &d, sizeof(ifn_fixture)) ||
                 ifn_probe(b, static_cast<ifn_fixture *>(d), s);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (d && b.release(b.context, d))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
