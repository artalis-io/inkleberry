/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TEST_BATCH_SPEC_POLICY_H
#define IFN_TEST_BATCH_SPEC_POLICY_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    unsigned verified, emitted;
    int32_t tokens[2];
} ifn_spec_result;

/* Greedy, one Dirac proposal only. This is a CPU oracle for the existing
 * GPU verifier, including publication truncation; not sampled acceptance. */
static inline bool ifn_spec_result_plan(const int32_t predictions[2], int32_t draft,
                                        unsigned temporal, size_t remaining, bool cancelled,
                                        ifn_spec_result *out) {
    if (!predictions || !out || (temporal != 1 && temporal != 2) || !remaining || draft < 0 ||
        draft >= 200058)
        return false;
    for (unsigned i = 0; i < temporal; i++)
        if (predictions[i] < 0 || predictions[i] >= 200058)
            return false;
    ifn_spec_result result = {0};
    result.verified = temporal == 2 && predictions[0] == draft ? 2 : 1;
    if (!cancelled)
        for (unsigned i = 0; i < result.verified && i < remaining; i++) {
            result.tokens[result.emitted++] = predictions[i];
            if (predictions[i] == 200006)
                break;
        }
    *out = result;
    return true;
}
#endif
