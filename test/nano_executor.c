/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/cpu/nemochonk/executor.h"
#include "nano_request_trial.h"
#include "nano_callback.h"

#ifdef IFN_NANO_ADMISSION_ONLY
typedef struct {
    ifn_nano_session session;
    unsigned resets;
} ifn_counted_session;

static ifn_status ifn_fixture_step(ifn_infer_request *r, uint32_t token, float *logits) {
    (void)r;
    if (token != 1 || !logits)
        return IFN_FORMAT;
    logits[1468] = 1;
    return IFN_OK;
}

static ifn_status ifn_fixture_reset(ifn_infer_session *s) {
    ((ifn_counted_session *)s)->resets++;
    return IFN_OK;
}

static ifn_status ifn_fixture_release(ifn_infer_session *s, uint32_t previous) {
    (void)s;
    (void)previous;
    return IFN_OK;
}

static int ifn_count_resets(ifn_infer_model *model) {
    ifn_infer_session_config_v1 cfg = {0};
    cfg.context_tokens = 4;
    cfg.max_owned_host_bytes = UINT64_MAX;
    ifn_infer_session *s = NULL;
    if (!ifn_infer_lock(&model->busy))
        return 1;
    ifn_status rc = ifn_infer_attach_session_locked(model, &cfg, sizeof(ifn_counted_session), &s);
    ifn_infer_unlock(&model->busy);
    if (rc)
        return 1;
    ifn_counted_session *probe = (ifn_counted_session *)s;
    probe->session.step = ifn_fixture_step;
    probe->session.cleanup = ifn_fixture_release;
    probe->session.executor =
        (ifn_infer_executor){NULL, ifn_nano_generate, ifn_fixture_reset, true};
    s->profile = "nano-reset-fixture";
    s->state = IFN_HANDLE_READY;
    int failed =
        ifn_callback_check(s, IFN_CALLBACK_CANCEL, IFN_CANCELLED, IFN_FINISH_CANCELLED_V1) ||
        probe->resets != 1 ||
        ifn_callback_check(s, UINT32_MAX, IFN_INVALID_ARGUMENT, IFN_FINISH_ERROR_V1) ||
        probe->resets != 2 ||
        ifn_callback_check(s, IFN_CALLBACK_STOP, IFN_OK, IFN_FINISH_CALLBACK_V1) ||
        probe->resets != 3;
    if (failed)
        fprintf(stderr, "callback reset count %u\n", probe->resets);
    return ifn_nano_session_close(&s) || failed;
}
#endif

static int ifn_context_check(ifn_infer_model *model) {
    ifn_infer_session_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    cfg.max_owned_host_bytes = UINT64_MAX;
    cfg.execution_profile = ifn_infer_text("nano-cpu-ordered-v1");
    ifn_infer_session *s = NULL;
    if (ifn_nano_session_configure(model, &cfg, &s) != IFN_LIMIT || s)
        return 1;
    cfg.context_tokens = 5;
    if (ifn_nano_session_configure(model, &cfg, &s) != IFN_LIMIT || s)
        return 1;
    cfg.context_tokens = 3;
    cfg.execution_profile = ifn_infer_text("nano-device-ordered-v1");
    if (ifn_nano_session_configure(model, &cfg, &s) != IFN_UNSUPPORTED || s)
        return 1;
    cfg.execution_profile = ifn_infer_text("nano-cpu-ordered-v1");
    if (ifn_nano_session_configure(model, &cfg, &s))
        return 1;
    int failed = s->context_tokens != 3 || ifn_nano_admitted(model)->config.context != 4 ||
                 ifn_trial(s, 1, true);
    return ifn_nano_session_close(&s) || failed;
}

int main(int argc, char **argv) {
    ifn_infer_allocator a = {0};
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL, *other = NULL;
    if (ifn_nano_model_open(".", 0, a, UINT64_MAX, &m) != IFN_LIMIT || m ||
        ifn_nano_model_open(".", 4, a, 1, &m) != IFN_LIMIT || m ||
        ifn_nano_session_open(NULL, 1, &s) != IFN_INVALID_ARGUMENT || s ||
        ifn_nano_model_close(&m) || ifn_nano_session_close(&s))
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2 || ifn_nano_model_open(argv[1], 4, a, UINT64_MAX, &m))
        return 1;
    int failed = ifn_context_check(m) || ifn_nano_session_open(m, 1, &s) != IFN_LIMIT || s ||
                 ifn_nano_session_open(m, UINT64_MAX, &s) ||
                 ifn_nano_session_open(m, UINT64_MAX, &other) ||
                 ifn_nano_model_close(&m) != IFN_BUSY || ifn_trial(s, 1, true);
#ifdef IFN_NANO_ADMISSION_ONLY
    /* The synthetic checkpoint pins an empty JSON object for Tekken.
     * Raw admission accepts its digest. Chat admission must reject it. */
    ifn_infer_model *chat = NULL;
    failed = failed || ifn_nano_chat_model_open(argv[1], 4, a, UINT64_MAX, &chat) != IFN_FORMAT ||
             chat || ifn_count_resets(m);
    failed |= ifn_nano_model_close(&chat) != IFN_OK;
#else
    failed = failed ||
             ifn_callback_check(s, IFN_CALLBACK_CANCEL, IFN_CANCELLED, IFN_FINISH_CANCELLED_V1) ||
             ifn_trial(s, 1, false) || ifn_trial(other, 2, false) || ifn_trial(s, 1, false);
#endif
    if (ifn_nano_session_close(&other) || ifn_nano_session_close(&s) || ifn_nano_model_close(&m))
        failed = 1;
    if (!failed)
        puts("Nano executor checks passed");
    return failed;
}
