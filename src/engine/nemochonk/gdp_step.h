/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_GDP_STEP_H
#define IFN_NANO_GDP_STEP_H
#include "history.h"
#include "gdp_weights.h"
#include "core/ordered/gdp_types.h"

#ifdef IFN_BAND_WRITE_CONTROL
typedef struct {
    float *update;
    const float *rows, *factors;
    float *dest;
#ifdef IFN_FINITE_WRITE_CONTROL
    unsigned *invalid;
#endif
} ifn_nano_gdp_target;
#else
typedef float *ifn_nano_gdp_target;
#endif

/* Enqueue one mixer on the session stream, without publishing the token.
 * Caller owns disjoint device buffers through synchronization and checks
 * finite results before committing. A launch failure invalidates the session. */
ifn_status ifn_nano_gdp_step(ifn_nano_device_history *, size_t mixer, const ifn_nano_gdp_matrices *,
                             const ifn_gdp_coefficients *, const float *input, ifn_gdp_input *,
                             ifn_gdp_result *, ifn_nano_gdp_target output);
#endif
