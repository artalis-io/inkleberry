/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real public ABI with mock native execution. Instrument only the cancellation CAS
 * to force the legal read -> completion/seal -> stale CAS schedule. */
#include "infer_mini.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
static atomic_int ifn_test_pause, ifn_test_arrived, ifn_test_resume;

static bool ifn_test_cas(atomic_uint *p, unsigned *old, unsigned value, memory_order success,
                         memory_order failure) {
    (void)failure; /* Some standard-library CAS macros discard this argument. */
    if (atomic_exchange(&ifn_test_pause, 0)) {
        atomic_store(&ifn_test_arrived, 1);
        while (!atomic_load(&ifn_test_resume))
            ifn_test_yield();
    }
#ifdef IFN_TEST_BUGGY_CANCEL
    (void)old;
    atomic_fetch_or_explicit(p, value & IFN_INFER_CANCEL, success);
    return true;
#else
    return atomic_compare_exchange_weak_explicit(p, old, value, success, failure);
#endif
}

#undef atomic_compare_exchange_weak_explicit
#define atomic_compare_exchange_weak_explicit ifn_test_cas
#include "../src/infer/infer_request.c"
#undef atomic_compare_exchange_weak_explicit
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "formal-cancel:%d: %s\n", __LINE__, #x);                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
static const ifn_infer_api_v1 *ifn_test_api;
static ifn_infer_request *ifn_test_request;
static uint32_t ifn_test_disposition;

static void *ifn_test_cancel(void *unused) {
    (void)unused;
    ifn_status status = ifn_test_api->request_cancel(ifn_test_request, &ifn_test_disposition, NULL);
    return status ? (void *)1 : NULL;
}

int main(int argc, char **argv) {
    const void *api = NULL;
    IFN_CHECK(ifn_infer_get_api(1, 0, &api) == IFN_OK);
    ifn_test_api = api;
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        printf("{\"cancel_bit\":%u,\"seal_bit\":%u,\"domain\":[0,1,2,3],\"rows\":[",
               IFN_INFER_CANCEL, IFN_INFER_SEALED);
        for (unsigned state = 0; state < 4; state++) {
            ifn_infer_request r = {0};
            atomic_init(&r.control, state);
            uint32_t disposition = 0;
            IFN_CHECK(ifn_test_api->request_cancel(&r, &disposition, NULL) == IFN_OK);
            printf("%s[%u,%u,%u]", state ? "," : "", state, atomic_load(&r.control), disposition);
        }
        puts("]}");
        return 0;
    }
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_request_config_v1 rc;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(rc);
    IFN_INFER_INIT(input);
    IFN_CHECK(!ifn_test_api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    IFN_CHECK(!ifn_test_api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    IFN_CHECK(!ifn_test_api->defaults(IFN_DEFAULT_REQUEST, &rc, NULL));
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    IFN_CHECK(!ifn_test_api->model_create(&mc, &model, NULL));
    IFN_CHECK(!ifn_gpu_weights_create(&ifn_infer_mini_owner(model)->weights_config,
                                      &model->allocator, &ifn_infer_mini_owner(model)->weights));
    model->state = IFN_HANDLE_READY;
    IFN_CHECK(!ifn_test_api->session_create(model, &sc, &session, NULL));
    IFN_CHECK(!ifn_test_api->session_prepare(session, NULL));
    int32_t tokens[] = {65, 66};
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = tokens;
    input.token_count = 2;
    rc.output_kind = IFN_OUTPUT_DISCARD;
    rc.max_output_tokens = 8;
    IFN_CHECK(!ifn_test_api->request_create(session, &input, &rc, &ifn_test_request, NULL));
    atomic_store(&ifn_test_pause, 1);
    ifn_test_thread thread;
    IFN_CHECK(!ifn_test_thread_create(&thread, NULL, ifn_test_cancel, NULL));
    uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
    while (!atomic_load(&ifn_test_arrived) && ifn_infer_now() < deadline)
        ifn_test_yield();
    IFN_CHECK(atomic_load(&ifn_test_arrived));
    ifn_status status = ifn_test_api->request_run(ifn_test_request, NULL, NULL, NULL);
    atomic_store(&ifn_test_resume, 1);
    void *joined = NULL;
    IFN_CHECK(!ifn_test_thread_join(thread, &joined) && !joined);
    if (status == IFN_OK && ifn_test_disposition == IFN_CANCEL_ACCEPTED) {
        IFN_CHECK(!ifn_test_api->request_close(&ifn_test_request, NULL));
        IFN_CHECK(!ifn_test_api->session_close(&session, NULL));
        IFN_CHECK(!ifn_test_api->model_close(&model, NULL));
        fputs("Invariant AcceptedNeverSuccess violated: stale CAS accepted after real request "
              "completion\n",
              stderr);
        return 1;
    }
    IFN_CHECK(status == IFN_OK && ifn_test_disposition == IFN_CANCEL_TOO_LATE);
    IFN_CHECK(!ifn_test_api->request_close(&ifn_test_request, NULL));
    IFN_CHECK(!ifn_test_api->request_create(session, &input, &rc, &ifn_test_request, NULL));
    IFN_CHECK(!ifn_test_api->request_cancel(ifn_test_request, &ifn_test_disposition, NULL) &&
              ifn_test_disposition == IFN_CANCEL_ACCEPTED);
    IFN_CHECK(!ifn_test_api->request_cancel(ifn_test_request, &ifn_test_disposition, NULL) &&
              ifn_test_disposition == IFN_CANCEL_ALREADY_REQUESTED);
    IFN_CHECK(ifn_test_api->request_run(ifn_test_request, NULL, NULL, NULL) == IFN_CANCELLED);
    IFN_CHECK(!ifn_test_api->request_close(&ifn_test_request, NULL));
    IFN_CHECK(!ifn_test_api->session_close(&session, NULL));
    IFN_CHECK(!ifn_test_api->model_close(&model, NULL));
    puts("Public ABI cancellation/seal forced race and prepared cancellation passed");
    return 0;
}
