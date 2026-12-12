/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_WEIGHTS_H
#define IFN_CPU_WEIGHTS_H

#include "weight_decode.h"
#include <stdbool.h>

typedef enum { IFN_CPU_EXPERT_W13, IFN_CPU_EXPERT_W2 } ifn_cpu_expert_bank;

/* Private borrowed view. Keep the validated checkpoint mapped and immutable
 * throughout use. Dimensions are logical elements, not packed byte counts. */
typedef struct {
    const uint8_t *weights, *scales, *amax;
    size_t weight_bytes, scale_bytes, amax_bytes;
    size_t experts, rows, columns;
    float denominator;
    bool nvfp4;
} ifn_cpu_expert_view;

ifn_status ifn_cpu_expert_bind(const ifn_inkling_checkpoint *, unsigned layer, ifn_cpu_expert_bank,
                               ifn_cpu_expert_view *out);

/* One output row. Products and accumulation follow logical column order,
 * with no contraction. The output is unchanged on failure. */
ifn_status ifn_cpu_expert_dot_profile(ifn_cpu_nvfp4_fn, const ifn_cpu_expert_view *, size_t expert,
                                      size_t row, const float *, size_t, float *);
ifn_status ifn_cpu_expert_dot(const ifn_cpu_expert_view *, size_t expert, size_t row,
                              const float *input, size_t count, float *out);
ifn_status ifn_cpu_bf16_dot(const uint8_t *weights, size_t bytes, const float *input, size_t count,
                            float *out);

#endif
