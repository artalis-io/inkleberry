/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Synthetic operands and CPU backend: lifecycle evidence, not inference. */
#define _POSIX_C_SOURCE 200809L
#define IFN_TEST_PROJECTION_SHA256                                                                 \
    "6c4891eb346ca9966f24e47d12eff4cad7916139d0ec1811d43475d2e446bad0"
#include "projection_provider.c"
#include <assert.h>
static unsigned ifn_test_allocations, ifn_test_releases, ifn_test_copies, ifn_test_contexts;
static int ifn_test_copy_failure, ifn_test_base_busy, ifn_test_enter_failure;
static int ifn_test_marker;

int ifn_cuda_malloc(void **out, size_t bytes) {
    *out = malloc(bytes);
    if (*out)
        ifn_test_allocations++;
    return !*out;
}

int ifn_cuda_free(void *pointer) {
    free(pointer);
    ifn_test_releases++;
    return 0;
}

int ifn_cuda_memcpy_h2d(void *out, const void *input, size_t bytes) {
    ifn_test_copies++;
    if (ifn_test_copy_failure)
        return 1;
    memcpy(out, input, bytes);
    return 0;
}

int ifn_cuda_enter(int device, ifn_device_scope *scope) {
    assert(device == 0);
    if (ifn_test_enter_failure == 1)
        return 1;
    scope->device = 0;
    ifn_test_contexts++;
    return ifn_test_enter_failure == 2;
}

int ifn_cuda_leave(const ifn_device_scope *scope) {
    assert(scope->device == 0 && ifn_test_contexts);
    ifn_test_contexts--;
    return 0;
}

int ifn_blas_create(void **out, void *stream) {
    (void)stream;
    *out = &ifn_test_marker;
    return 0;
}

int ifn_prefill_gemm_h(void *handle, const ifn_cuda_c_linear_weight *w, const void *x, float *y,
                       void *scratch, int32_t n, void *stream) {
    (void)x;
    (void)scratch;
    (void)stream;
    assert(handle && w->kind == 0 && y && n == 1);
    return 0;
}

ifn_status ifn_projection_base_create(ifn_gpu_weights *w, const ifn_session_config *config,
                                      const ifn_options *options, ifn_session **out) {
    (void)options;
    *out = calloc(1, sizeof **out);
    assert(*out);
    (*out)->weights = w;
    (*out)->config = *config;
    (*out)->model.layers[0].w_qrgs.kind = 2;
    (*out)->qrgs = (float *)&ifn_test_marker;
    return IFN_OK;
}

ifn_status ifn_projection_base_destroy(ifn_session **handle) {
    if (ifn_test_base_busy)
        return IFN_BUSY;
    if (handle) {
        free(*handle);
        *handle = NULL;
    }
    return IFN_OK;
}

static void ifn_test_environment(const char *name, const char *value) {
#ifdef _WIN32
    assert(_putenv_s(name, value ? value : "") == 0);
#else
    if (value)
        assert(setenv(name, value, 1) == 0);
    else
        assert(unsetenv(name) == 0);
#endif
}

int main(int argc, char **argv) {
    assert(argc == 2);
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    assert(w);
    w->config.mode = IFN_WEIGHT_NVFP4;
    ifn_session_config config = IFN_SESSION_CONFIG_INIT;
    ifn_session *s = NULL, *second = NULL;
    ifn_test_environment("INKLEBERRY_TEST_PROJECTION_MODE", NULL);
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_UNSUPPORTED && !s);
    ifn_test_environment("INKLEBERRY_TEST_PROJECTION_MODE", "none");
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_OK);
    assert(!ifn_test_allocations);
    assert(ifn_session_destroy(&s) == IFN_OK && !s);
    ifn_test_environment("INKLEBERRY_TEST_PROJECTION_MODE", "bf16");
    ifn_test_environment("INKLEBERRY_TEST_PROJECTION_OPERANDS", NULL);
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_INVALID_ARGUMENT && s->poisoned);
    assert(ifn_session_destroy(&s) == IFN_OK);
    ifn_test_environment("INKLEBERRY_TEST_PROJECTION_OPERANDS", argv[1]);
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_OK && s->blas);
    assert(ifn_projection_enabled == 2 && ifn_test_allocations == 1 && ifn_test_copies == 1);
    ifn_test_numeric_trace(s, 1, 0, "qrgs", s->qrgs, 6552);
    assert(s->status == IFN_OK && ifn_projection_forward_calls == 1);
    assert(ifn_session_create(w, &config, NULL, &second) == IFN_BUSY && !second);
    ifn_test_base_busy = 1;
    assert(ifn_session_destroy(&s) == IFN_BUSY && s && ifn_test_releases == 0);
    ifn_test_base_busy = 0;
    assert(ifn_session_destroy(&s) == IFN_OK && !s && ifn_test_releases == 1);
    ifn_test_copy_failure = 1;
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_GPU_ERROR && s->poisoned);
    assert(ifn_session_destroy(&s) == IFN_OK && ifn_test_releases == 2);
    ifn_test_copy_failure = 0;
    ifn_test_enter_failure = 1;
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_GPU_ERROR && s->poisoned);
    ifn_test_enter_failure = 0;
    assert(ifn_session_destroy(&s) == IFN_OK);
    ifn_test_enter_failure = 2;
    assert(ifn_session_create(w, &config, NULL, &s) == IFN_GPU_ERROR && s->poisoned);
    assert(!ifn_test_contexts);
    ifn_test_enter_failure = 0;
    assert(ifn_session_destroy(&s) == IFN_OK);
    assert(!ifn_test_contexts && ifn_test_allocations == ifn_test_releases);
    free(w);
    return 0;
}
