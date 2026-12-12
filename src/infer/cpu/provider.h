/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_PROVIDER_H
#define IFN_CPU_PROVIDER_H
#include "ifn_infer.h"
#include "ifn_infer_batch.h"
#include "cpu/decoder.h"
#include "internal.h"
#include "allocation_alignment.h"

#include <stdatomic.h>

#define IFN_CPU_PROFILE "cpu-scalar-fp32-v1"
#define IFN_CPU_FEATURES                                                                           \
    (IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_MEMORY_PLAN | IFN_INFER_CAP_PREFILL_PROGRESS)
#define IFN_CPU_EOS 200006
#define IFN_CPU_CANCEL 1u
#define IFN_CPU_SEAL 2u

struct ifn_infer_model {
    ifn_options alloc;
    ifn_options upstream;
    uint64_t host_limit;
    atomic_uint_fast64_t owned;
    ifn_inkling_checkpoint *checkpoint;
    ifn_cpu_model weights;
    size_t sessions;
    atomic_flag lock;
};

struct ifn_infer_session {
    ifn_infer_model *model;
    ifn_cpu_lane *lane;
    ifn_infer_batch *batch;
    size_t context, plan, requests, request_bytes;
    uint64_t host_limit;
    float *logits;
    atomic_flag lock;
};

struct ifn_infer_request {
    ifn_infer_session *parent;
    ifn_infer_batch *batch;
    atomic_uint flags, phase;
    atomic_uint_fast64_t prefilled, generated;
    size_t count, limit, charge;
    bool discard, batch_profile;
    ifn_infer_result_v1 result;
    uint32_t tokens[];
};

struct ifn_infer_batch {
    ifn_infer_session *parent;
    ifn_infer_batch_member_v1 members[2];
    ifn_cpu_lane *second;
    float *logits;
    uint64_t host_limit;
    size_t count;
    uint32_t state;
};

typedef union {
    ifn_allocation_alignment alignment;
    size_t bytes;
} ifn_cpu_abi_charge;

ifn_infer_bytes ifn_cpu_abi_text(const char *s);
bool ifn_cpu_abi_equal(ifn_infer_bytes value, const char *s);
bool ifn_cpu_abi_empty(ifn_infer_array value);
bool ifn_cpu_abi_input(const ifn_infer_in *hdr, size_t size);
ifn_status ifn_cpu_abi_copy(ifn_infer_out *out, ifn_infer_out *record, size_t size);
ifn_status ifn_cpu_abi_status(ifn_infer_error_v1 *err, ifn_status status, uint32_t stage);
bool ifn_cpu_abi_lock(atomic_flag *lock);
void ifn_cpu_abi_unlock(atomic_flag *lock);
void *ifn_cpu_abi_alloc(const ifn_infer_model *model, size_t bytes);
void ifn_cpu_abi_free(const ifn_infer_model *model, void *value);
ifn_status ifn_cpu_abi_request_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                      const ifn_infer_request_config_v1 *cfg,
                                      ifn_infer_request **out, ifn_infer_error_v1 *err);
bool ifn_cpu_abi_cancelled(void *context);
ifn_status ifn_cpu_abi_prefill(ifn_infer_request *r, ifn_cpu_lane *lane, float *logits);
uint32_t ifn_cpu_abi_emit(ifn_infer_request *r, const float *logits, ifn_infer_emit_fn emit,
                          void *context, uint32_t *chosen);
ifn_status ifn_cpu_abi_complete(ifn_infer_request *r, ifn_status status, uint32_t reason);
ifn_status ifn_cpu_abi_request_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                   ifn_infer_error_v1 *err);
ifn_status ifn_cpu_abi_request_cancel(ifn_infer_request *r, uint32_t *disposition,
                                      ifn_infer_error_v1 *err);
ifn_status ifn_cpu_abi_request_progress(const ifn_infer_request *r, ifn_infer_progress_v1 *out,
                                        ifn_infer_error_v1 *err);
ifn_status ifn_cpu_abi_request_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                      ifn_infer_error_v1 *err);
ifn_status ifn_cpu_abi_request_close(ifn_infer_request **handle, ifn_infer_error_v1 *err);

extern const ifn_infer_batch_api_v1 ifn_cpu_abi_batch_table;
#endif
