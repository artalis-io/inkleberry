/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "sparse.h"
#include "cpu/operators.h"
#include <math.h>

ifn_status ifn_nano_sparse(size_t visible, const float *index_keys, const float index_queries[512],
                           const float weights[4], const float *keys, const float *values,
                           const float queries[4096], float *scratch, uint32_t ids[2048],
                           float out[4096]) {
    if (!visible || visible > 8192 || !index_keys || !index_queries || !weights || !keys ||
        !values || !queries || !scratch || !ids || !out)
        return IFN_INVALID_ARGUMENT;
    for (size_t t = 0; t < visible; t++) {
        float score = 0;
        for (size_t h = 0; h < 4; h++) {
            float d = ifn_cpu_dot(index_queries + h * 128, index_keys + t * 128, 128);
            if (!isfinite(d))
                return IFN_FORMAT;
            score += weights[h] * fmaxf(d, 0);
        }
        if (!isfinite(score))
            return IFN_FORMAT;
        scratch[t] = score / sqrtf(128 * 4);
    }
    size_t count = visible < 2048 ? visible : 2048;
    /* Selection consumes ranks in place. Keep the persistent index width
     * independent of the host size_t used by the shared selector. */
    for (size_t i = 0; i < count; i++) {
        size_t chosen;
        ifn_cpu_route_select(scratch, visible, 1, &chosen);
        ids[i] = (uint32_t)chosen;
    }
    for (size_t h = 0; h < 16; h++) {
        float peak = -INFINITY;
        for (size_t i = 0; i < count; i++) {
            float x = ifn_cpu_dot(queries + h * 256, keys + ids[i] * 256, 256) / 16;
            if (!isfinite(x))
                return IFN_FORMAT;
            scratch[i] = x;
            peak = fmaxf(peak, x);
        }
        float mass = 0;
        for (size_t i = 0; i < count; i++) {
            scratch[i] = expf(scratch[i] - peak);
            mass += scratch[i];
        }
        for (size_t d = 0; d < 256; d++) {
            float sum = 0;
            for (size_t i = 0; i < count; i++)
                sum += scratch[i] * values[ids[i] * 256 + d];
            if (!isfinite(sum))
                return IFN_FORMAT;
            out[h * 256 + d] = sum / mass;
        }
    }
    return IFN_OK;
}
