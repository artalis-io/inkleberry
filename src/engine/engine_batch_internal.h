/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_BATCH_INTERNAL_H
#define IFN_ENGINE_BATCH_INTERNAL_H
#include "engine_batch.h"
#include "batch_activation.h"
#include "batch_mtp.h"
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)

/* Pure release/identity predicates shared with the finite guard export. */
static inline bool ifn_batch_lane_matches(bool occupied, uint64_t live, uint64_t wanted) {
    return occupied && wanted != 0 && live == wanted;
}

static inline bool ifn_batch_lane_can_retire(bool terminal, bool quiescent, bool poisoned) {
    return terminal && quiescent && !poisoned;
}

/* Admission policy is independent of model/quantization/forward execution. */
static inline bool ifn_batch_lane_can_admit(bool occupied, bool quiescent, bool poisoned) {
    return !occupied && quiescent && !poisoned;
}

typedef struct {
    void *history;
    int32_t token, position, verify_tokens[2];
    bool active, occupied, terminal, prefilling;
    ifn_prefill_cursor prefill;
    uint64_t generation;
    ifn_batch_input input;
    ifn_batch_result result;
} ifn_batch_lane;

typedef struct {
    int32_t accepted[2], count, position, anchor;
} ifn_batch_spec_result;

struct ifn_batch_executor {
    ifn_session *session;
    ifn_batch_config config;
    ifn_batch_plan plan;
    ifn_batch2_inventory inventory;
    ifn_batch_mtp_inventory mtp;
    ifn_batch2_activation original;
    ifn_batch2_cohort cohort;
    ifn_batch_lane lane[IFN_BATCH_WIDTH];
    void *arena;
    float *norm;
    int32_t next[IFN_BATCH_WIDTH * 2];
    int32_t attention_positions[IFN_BATCH_WIDTH][2];
    void *device_positions;
    ifn_batch_spec_result spec_result[IFN_BATCH_WIDTH];
    ifn_cuda_c_sample_config sample;
    atomic_flag busy;
    ifn_device_scope restore_scope;
    bool prepared, used, poisoned, restore_pending, incremental, quiescent;
};

/* Called only under the executor/parent lease and selected device scope.
 * Reads active lanes and writes private history/activations and next tokens.
 * Never decides membership, emits output or chooses a numerical profile. */
int ifn_batch_forward(ifn_batch_executor *);
int ifn_batch_spec_propose(ifn_batch_executor *);
int ifn_batch_spec_verify(ifn_batch_executor *);
#endif /* modular or CUDA-enabled amalgamation */
#endif
