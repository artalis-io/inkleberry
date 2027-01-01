/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private fault probes. Check history before recurrence can propagate the fault. */
#include "engine/device_cuda.h"
#include "engine/ordered/bf16_band.h"
#include "engine/ordered/residual.h"
#include "engine/ordered/scaled.h"
#include "ordered_gdp.cuh"
#include <cstdio>
#include <cmath>
#include <initializer_list>

struct ifn_fault {
    ifn_gdp_coefficients w;
    ifn_gdp_input x;
    ifn_gdp_state current, next;
    ifn_gdp_result result;
    alignas(16) float input[1536], projection[3072], rows[9216], out[9216], factors[6];
    unsigned index[3072 * 6], words[128];
    alignas(16) uint8_t packed[3072 * 32], scales[3072], powers[1];
    unsigned flag, scan;
};

static int ifn_probe(ifn_device_backend &b, ifn_fault *d, cudaStream_t s) {
    unsigned initial = 2, actual, expected;
    float poison = NAN;
    auto reset = [&](float *p) {
        return cudaMemsetAsync(d, 0, sizeof *d, s) != cudaSuccess ||
               b.copy(b.context, &d->flag, &initial, sizeof initial, IFN_COPY_H2D, s) ||
               b.copy(b.context, &d->scan, &initial, sizeof initial, IFN_COPY_H2D, s) ||
               (p && b.copy(b.context, p, &poison, sizeof poison, IFN_COPY_H2D, s));
    };
    auto check = [&](const float *values, unsigned count, bool injected) {
        return ifn_checked_finite(values, count, &d->scan, s) ||
               b.copy(b.context, &actual, &d->flag, sizeof actual, IFN_COPY_D2H, s) ||
               b.copy(b.context, &expected, &d->scan, sizeof expected, IFN_COPY_D2H, s) ||
               b.sync(b.context, s) || actual != expected ||
               actual != (initial | unsigned(injected));
    };
    float *locations[] = {nullptr, &d->current.history[1][0], &d->current.history[2][16895],
                          &d->x.projected[16895]};
    for (auto p : locations) {
        if (reset(p))
            return 1;
#ifdef IFN_GDP_FUSE_CONTROL
        ifn_cuda::ifn_gdp_update<<<24, 256, 0, s>>>(&d->w, &d->x, &d->current, &d->next,
                                                     &d->flag, nullptr, &d->result);
#else
        ifn_cuda::ifn_gdp_convolve<<<132, 128, 0, s>>>(&d->w, &d->x, &d->current, &d->next,
                                                       &d->flag, &d->result);
#endif
        if (cudaGetLastError() != cudaSuccess ||
            check(&d->next.history[0][0], 3 * 16896, p != nullptr))
            return 1;
    }
    for (int i : {-1, 0, 127}) {
        if (reset(i < 0 ? nullptr : &d->current.state[23][63][i]))
            return 1;
#ifdef IFN_GDP_FUSE_CONTROL
        ifn_cuda::ifn_gdp_update<<<24, 256, 0, s>>>(&d->w, &d->x, &d->current, &d->next,
                                                     &d->flag, d->result.conv, &d->result);
#else
        ifn_cuda::ifn_gdp_update<<<24, 64, 0, s>>>(&d->w, &d->x, &d->current, &d->next, &d->flag,
                                                   &d->result);
#endif
        if (cudaGetLastError() != cudaSuccess ||
            check(&d->next.state[0][0][0], 24 * 64 * 128, i >= 0))
            return 1;
    }
    for (int i : {-1, 0, 1, 3072, 3073, 9214, 9215}) {
        float *p = i < 0 ? nullptr : d->rows + i;
        if (reset(p) ||
            ifn_checked_band_write(d->index, 3072 * 6, d->words, d->input, d->projection, d->rows,
                                   d->factors, d->rows, &d->flag, s) ||
            check(d->rows, 9216, p != nullptr))
            return 1;
        if (reset(p) ||
            ifn_checked_mxfp8_write(d->packed, sizeof d->packed, d->scales, sizeof d->scales,
                                    d->input, 32, d->powers, d->projection, 3072, d->rows, nullptr,
                                    d->factors, &d->flag, d->out, s) ||
            check(d->out, 9216, p != nullptr))
            return 1;
    }
    std::puts("history, state and both residual writers matched 21 sticky scan controls");
    return 0;
}

int main() {
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *d = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &d, sizeof(ifn_fault)) ||
                 ifn_probe(b, static_cast<ifn_fault *>(d), static_cast<cudaStream_t>(s));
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
