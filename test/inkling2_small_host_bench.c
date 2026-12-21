/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* CPU opportunity screen only. Keep the CPU dot order, distribute rows. */
#include "cpu/operators.h"
#include "small/geometry.h"
#include "cpu/simd.h"
#include <math.h>
#include <omp.h>

__attribute__((visibility("default"))) int
ifn_small_host_rows(const ifn_cpu_expert_view *banks, const float *input, float *out, int threads) {
    const size_t hidden = IFN_SMALL_MODEL_HIDDEN, intermediate = hidden / 2;
    float activation[IFN_SMALL_MODEL_HIDDEN / 2];
    int failed = 0;
    if (!banks || !input || !out || threads < 1 || threads > 64)
        return 1;
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(static) reduction(| : failed)
        for (size_t i = 0; i < intermediate; ++i) {
            float gate, up;
            if (ifn_cpu_expert_dot_profile(ifn_cpu_decode_nvfp4_avx2, banks, 0, 2 * i,
                                           input, hidden, &gate) ||
                ifn_cpu_expert_dot_profile(ifn_cpu_decode_nvfp4_avx2, banks, 0, 2 * i + 1,
                                           input, hidden, &up) ||
                omp_get_num_threads() != threads) {
                failed = 1;
                activation[i] = 0;
            } else {
                activation[i] = (4.0f * tanhf(gate / 4.0f)) * ifn_cpu_sigmoid(gate) *
                                (25.0f * tanhf(up / 25.0f));
            }
        }
#pragma omp for schedule(static) reduction(| : failed)
        for (size_t i = 0; i < hidden; ++i)
            failed |= !!ifn_cpu_expert_dot_profile(ifn_cpu_decode_nvfp4_avx2, banks + 1, 0, i,
                                                   activation, intermediate, out + i);
    }
    return failed;
}
