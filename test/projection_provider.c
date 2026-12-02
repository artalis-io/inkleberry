/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Test-only native lifecycle wrappers. Normal inference/serving are unmodified.
 * One diagnostic image per process, as required by the existing native provider. */
#include "projection_override.h"
#include "projection_operands.h"

ifn_status ifn_projection_base_create(ifn_gpu_weights *, const ifn_session_config *,
                                      const ifn_options *, ifn_session **);
ifn_status ifn_projection_base_destroy(ifn_session **);
static ifn_session *ifn_projection_owner;
static atomic_flag ifn_projection_lifecycle = ATOMIC_FLAG_INIT;
static char ifn_projection_source_hash[65];

ifn_status ifn_session_create(ifn_gpu_weights *w, const ifn_session_config *config,
                              const ifn_options *options, ifn_session **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (atomic_flag_test_and_set_explicit(&ifn_projection_lifecycle, memory_order_acquire))
        return IFN_BUSY;
    ifn_status status = IFN_OK;
    const char *mode = getenv("INKLEBERRY_TEST_PROJECTION_MODE");
    unsigned selected = mode && !strcmp(mode, "none")           ? 0u
                        : mode && !strcmp(mode, "nvfp4-replay") ? 1u
                                                                : 2u;
    if (ifn_projection_owner || ifn_projection_bf16.data) {
        status = IFN_BUSY;
        goto done;
    }
    if (!mode || (selected == 2 && strcmp(mode, "bf16")) || !w ||
        w->config.mode != IFN_WEIGHT_NVFP4 || w->config.with_mtp) {
        status = IFN_UNSUPPORTED;
        goto done;
    }
    status = ifn_projection_base_create(w, config, options, out);
    if (status != IFN_OK)
        goto done;
    ifn_projection_owner = *out;
    ifn_projection_prefill_calls = ifn_projection_forward_calls = 0;
    ifn_projection_source_hash[0] = 0;
    if (selected) {
        ifn_device_scope scope = {-1, NULL};
        if (ifn_cuda_enter(w->config.device, &scope))
            status = IFN_GPU_ERROR;
        else {
            status = ifn_projection_operand_load(getenv("INKLEBERRY_TEST_PROJECTION_OPERANDS"),
                                                 &ifn_projection_bf16, ifn_projection_source_hash);
            /* Short requests may have no batched prefill. Prepare before any
             * decode graph is recorded; native destroy owns this handle. */
            if (!status && ifn_blas_create(&(*out)->blas, (*out)->stream))
                status = IFN_GPU_ERROR;
        }
        if (scope.device >= 0 && ifn_cuda_leave(&scope))
            status = IFN_GPU_ERROR;
        if (status)
            (*out)->poisoned = true; /* caller must close, never fall back */
    }
    ifn_projection_enabled = status ? 0 : selected;
done:
    atomic_flag_clear_explicit(&ifn_projection_lifecycle, memory_order_release);
    return status;
}

ifn_status ifn_session_destroy(ifn_session **handle) {
    if (atomic_flag_test_and_set_explicit(&ifn_projection_lifecycle, memory_order_acquire))
        return IFN_BUSY;
    ifn_status status;
    if (!handle || !*handle || *handle != ifn_projection_owner)
        status = ifn_projection_base_destroy(handle);
    else {
        ifn_device_scope scope = {-1, NULL};
        if (ifn_cuda_enter((*handle)->weights->config.device, &scope))
            status = IFN_GPU_ERROR;
        else {
            status = ifn_projection_base_destroy(handle);
            if (!status) {
                int freed =
                    ifn_projection_bf16.data && ifn_cuda_free((void *)ifn_projection_bf16.data);
                fprintf(stderr,
                        "{\"kind\":\"projection-provider\",\"mode\":%u,\"source_sha256\":\"%s\","
                        "\"prefill_hook_calls\":%u,\"forward_hook_calls\":%u,\"device_release_ok\":"
                        "%s}\n",
                        ifn_projection_enabled, ifn_projection_source_hash,
                        ifn_projection_prefill_calls, ifn_projection_forward_calls,
                        freed ? "false" : "true");
                if (freed)
                    status = IFN_GPU_ERROR;
                else
                    memset(&ifn_projection_bf16, 0, sizeof ifn_projection_bf16);
                ifn_projection_owner = NULL;
                ifn_projection_enabled = 0;
            }
        }
        if (scope.device >= 0 && ifn_cuda_leave(&scope))
            status = IFN_GPU_ERROR;
    }
    atomic_flag_clear_explicit(&ifn_projection_lifecycle, memory_order_release);
    return status;
}
