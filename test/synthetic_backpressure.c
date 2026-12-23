/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * A stopped reader is deterministic with a two-event ring and no loop pumping. */
#include "synthetic_provider.h"
#include <serving/ifn_serving.h>
#include <assert.h>
#include <stdlib.h>

static void *ifn_test_alloc(void *context, size_t bytes) {
    (void)context;
    return malloc(bytes);
}

static void ifn_test_free(void *context, void *p) {
    (void)context;
    free(p);
}

static uint64_t ifn_test_now(void *context) {
    (void)context;
    return 1;
}

static int ifn_test_notify(void *context) {
    (void)context;
    return 0;
}

typedef struct {
    ifn_infer_message_v1 message;
    ifn_infer_input_v1 input;
    ifn_infer_request_config_v1 request;
    unsigned releases;
} ifn_test_owner;

static void ifn_test_release(void *context, void *p) {
    assert(context == p);
    ++((ifn_test_owner *)p)->releases;
}

int main(void) {
    const ifn_infer_api_v1 *api = &ifn_synthetic_api;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(source);
    source.format_id = (ifn_infer_bytes){"synthetic", 9};
    source.directory = (ifn_infer_bytes){"zero", 4};
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    assert(!api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    assert(!api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    assert(!api->model_create(&mc, &model, NULL));
    assert(!api->model_load(model, &source, NULL));
    assert(!api->session_create(model, &sc, &session, NULL));
    assert(!api->session_prepare(session, NULL));
    ifn_serving_config config = {.struct_size = sizeof config,
                                 .retained = 1,
                                 .queued = 1,
                                 .per_principal = 1,
                                 .ring_slots = 2,
                                 .event_bytes = 4,
                                 .max_envelope_bytes = sizeof(ifn_test_owner),
                                 .queue_wait_ns = 100,
                                 .allocator = {NULL, ifn_test_alloc, ifn_test_free},
                                 .now_ns = ifn_test_now,
                                 .notify = ifn_test_notify};
    ifn_serving *core = NULL;
    assert(!ifn_serving_create(&config, &core));
    assert(!ifn_serving_worker_bind(core, api, model, session));

    for (unsigned trial = 0; trial < 2; ++trial) {
        ifn_test_owner owner = {0};
        IFN_INFER_INIT(owner.input);
        IFN_INFER_INIT(owner.message);
        IFN_INFER_INIT(owner.request);
        assert(!api->defaults(IFN_DEFAULT_REQUEST, &owner.request, NULL));
        owner.request.output_kind = IFN_OUTPUT_TEXT;
        owner.request.max_event_bytes = 4;
        owner.message.role = IFN_ROLE_USER;
        owner.message.content_present = 1;
        owner.message.content = (ifn_infer_bytes){trial ? "b" : "c", 1};
        owner.input.kind = IFN_INPUT_CHAT;
        owner.input.messages = (ifn_infer_array){&owner.message, 1, sizeof owner.message, 0};
        ifn_serving_envelope e = {.input = &owner.input,
                                  .request = &owner.request,
                                  .owner = &owner,
                                  .release = ifn_test_release,
                                  .owned_bytes = sizeof owner,
                                  .principal = {"test", 4},
                                  .deadline_ns = 200};
        ifn_serving_id id, active;
        assert(!ifn_serving_submit(core, &e, &id));
        assert(!ifn_serving_dispatch(core, &active));
        assert(active.slot == id.slot && active.generation == id.generation);
        assert(!ifn_serving_worker_step(core));
        ifn_serving_result result;
        assert(!ifn_serving_result_get(core, id, &result));
        assert(result.cleanup_complete && result.native_called && !owner.releases);
        if (!trial) {
            assert(result.reason == IFN_SERVING_REASON_BACKPRESSURE);
            assert(result.native_status == IFN_CANCELLED);
        } else {
            assert(!result.reason && result.native_status == IFN_OK);
        }
        for (size_t i = 0; i < 2; ++i) {
            char byte;
            size_t bytes;
            uint32_t kind;
            uint64_t sequence;
            assert(!ifn_serving_read(core, id, &byte, 1, &bytes, &kind, &sequence));
            assert(kind == IFN_EVENT_CONTENT && sequence == i && bytes == 1);
            assert(byte == (trial ? "BA" : "CB")[i]);
        }
        assert(!ifn_serving_retire(core, id) && owner.releases == 1);
        assert(ifn_serving_ready(core));
    }
    ifn_serving_shutdown(core);
    assert(!ifn_serving_worker_unbind(core));
    assert(!ifn_serving_ack(core));
    assert(!ifn_serving_destroy(&core));
    assert(!api->session_close(&session, NULL));
    assert(!api->model_close(&model, NULL));
    return 0;
}
