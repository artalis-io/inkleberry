/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Installed headers only, compiled as C and C++. CPU fixtures never infer model quality. */
#include <ifn_infer_batch.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#ifdef __cplusplus
#define IFN_BATCH_ASSERT static_assert
#else
#define IFN_BATCH_ASSERT _Static_assert
#endif
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_request_v1) == 24, "batch request ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_config_v1) == 32, "batch config ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_member_v1) == 40, "batch member ABI");
IFN_BATCH_ASSERT(offsetof(ifn_infer_batch_member_v1, context) == 24, "batch context ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_capabilities_v1) == 48, "batch capabilities ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_memory_plan_v1) == 48, "batch plan ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_info_v1) == 40, "batch info ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_api_v1) == 80, "batch table ABI");

IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_lifecycle_api_v1) == 40, "batch lifecycle table ABI");

IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_ticket_v1) == 16, "batch ticket ABI");
IFN_BATCH_ASSERT(offsetof(ifn_infer_batch_ticket_v1, slot) == 8, "batch ticket slot ABI");
IFN_BATCH_ASSERT(offsetof(ifn_infer_batch_ticket_v1, reserved) == 12, "batch ticket reserved ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_refill_api_v1) == 48, "batch refill table ABI");
IFN_BATCH_ASSERT(sizeof(ifn_infer_batch_prefill_api_v1) == 56, "batch prefill table ABI");

typedef struct {
    unsigned count, cancel_at;
} ifn_batch_public_observer;

static uint32_t IFN_INFER_CALL ifn_batch_public_emit(void *context, const ifn_infer_event_v1 *v) {
    ifn_batch_public_observer *o = (ifn_batch_public_observer *)context;
    if (v->kind != IFN_EVENT_TOKENS || v->token_count != 1 || v->sequence != o->count)
        return 999;
    o->count++;
    return o->cancel_at == o->count ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

static ifn_infer_bytes ifn_batch_public_text(const char *text) {
    ifn_infer_bytes value;
    value.data = text;
    value.bytes = strlen(text);
    return value;
}

static int ifn_batch_public_incremental(const ifn_infer_api_v1 *api,
                                        const ifn_infer_batch_lifecycle_api_v1 *life,
                                        ifn_infer_batch *child, ifn_infer_request **requests) {
    if (life->begin(child, NULL))
        return 30;
    unsigned remaining = 2, early = 0;
    for (unsigned tick = 0; remaining && tick < 16; tick++) {
        for (unsigned i = 0; i < 2; i++) {
            if (!requests[i])
                continue;
            ifn_infer_result_v1 result;
            IFN_INFER_INIT(result);
            ifn_status rc = api->request_result(requests[i], &result, NULL);
            if (rc == IFN_INFER_NOT_READY)
                continue;
            if (rc || result.status != (uint32_t)(i ? IFN_OK : IFN_CANCELLED) ||
                result.generated_tokens != (i ? 4u : 2u))
                return 31;
            if (!i && requests[1]) {
                ifn_infer_result_v1 peer;
                IFN_INFER_INIT(peer);
                if (api->request_result(requests[1], &peer, NULL) == IFN_INFER_NOT_READY)
                    early++;
            }
            if (api->request_close(&requests[i], NULL) != IFN_BUSY ||
                life->retire(child, i, NULL) ||
                life->retire(child, i, NULL) != IFN_INFER_INVALID_STATE ||
                api->request_close(&requests[i], NULL))
                return 32;
            remaining--;
        }
        if (remaining && life->step(child, NULL))
            return 33;
    }
    return remaining || !early ? 34 : 0;
}

static int ifn_batch_public_refill(const ifn_infer_api_v1 *api,
                                   const ifn_infer_batch_lifecycle_api_v1 *life,
                                   const ifn_infer_batch_refill_api_v1 *refill,
                                   ifn_infer_batch *child, ifn_infer_request **requests,
                                   const ifn_infer_batch_member_v1 *replacement) {
    ifn_infer_batch_ticket_v1 tickets[2];
    if (refill->begin(child, tickets, 2, NULL) ||
        life->step(child, NULL) != IFN_INFER_INVALID_STATE || refill->step(child, NULL))
        return 40;
    ifn_infer_batch_ticket_v1 old = tickets[0];
    if (refill->retire(child, old, NULL) || api->request_close(&requests[0], NULL) ||
        refill->admit(child, 0, replacement, &tickets[0], NULL) ||
        tickets[0].generation != old.generation + 1 || tickets[0].slot != 0 ||
        refill->retire(child, old, NULL) != IFN_INFER_INVALID_STATE)
        return 41;
    unsigned remaining = 2;
    for (unsigned tick = 0; remaining && tick < 16; tick++) {
        for (unsigned i = 1; i < 3; i++) {
            if (!requests[i])
                continue;
            ifn_infer_result_v1 result;
            IFN_INFER_INIT(result);
            ifn_status rc = api->request_result(requests[i], &result, NULL);
            if (rc == IFN_INFER_NOT_READY)
                continue;
            if (rc || result.status != IFN_OK || result.generated_tokens != 4 ||
                refill->retire(child, tickets[i == 1 ? 1 : 0], NULL) ||
                api->request_close(&requests[i], NULL))
                return 42;
            remaining--;
        }
        if (remaining && refill->step(child, NULL))
            return 43;
    }
    return remaining ? 44 : 0;
}

static int ifn_batch_public_run(int argc, char **argv, unsigned speculative) {
    const char *selected =
        speculative ? IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1 : IFN_INFER_BATCH_PROFILE_MMA_V1;
    if (argc != 2)
        return 2;
    const void *raw = NULL;
    if (ifn_infer_get_api(1, 0, &raw))
        return 3;
    const ifn_infer_api_v1 *api = (const ifn_infer_api_v1 *)raw;
    if (api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &raw, NULL))
        return 4;
    const ifn_infer_batch_api_v1 *batch = (const ifn_infer_batch_api_v1 *)raw;
    if (batch->version != 1 || batch->struct_size < sizeof *batch)
        return 5;
    if (api->query_extension(IFN_INFER_EXT_BATCH_LIFECYCLE_API, 1, &raw, NULL))
        return 23;
    const ifn_infer_batch_lifecycle_api_v1 *life = (const ifn_infer_batch_lifecycle_api_v1 *)raw;
    if (life->version != 1 || life->struct_size < sizeof *life || !life->begin || !life->step ||
        !life->retire)
        return 24;
    if (api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &raw, NULL))
        return 35;
    const ifn_infer_batch_refill_api_v1 *refill = (const ifn_infer_batch_refill_api_v1 *)raw;
    if (refill->struct_size < sizeof *refill || refill->version != 1 || !refill->begin ||
        !refill->step || !refill->admit || !refill->retire)
        return 36;
    if (api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 2, &raw, NULL) != IFN_UNSUPPORTED ||
        raw)
        return 37;
    if (api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 1, &raw, NULL))
        return 50;
    const ifn_infer_batch_prefill_api_v1 *prefill = (const ifn_infer_batch_prefill_api_v1 *)raw;
    if (prefill->struct_size < sizeof *prefill || prefill->version != 1 || !prefill->begin ||
        !prefill->step || !prefill->enqueue || !prefill->prefill || !prefill->retire)
        return 51;
    if (api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 2, &raw, NULL) != IFN_UNSUPPORTED ||
        raw)
        return 52;
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    if (api->defaults(IFN_DEFAULT_MODEL, &mc, NULL))
        return 6;
    mc.weight_profile = ifn_batch_public_text(speculative ? "nvfp4-mtp" : "nvfp4-ar");
    ifn_infer_model *model = NULL;
    if (api->model_create(&mc, &model, NULL))
        return 7;
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = ifn_batch_public_text(argv[1]);
    source.format_id = ifn_batch_public_text("inkling-safetensors");
    if (api->model_load(model, &source, NULL))
        return 8;
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    if (api->defaults(IFN_DEFAULT_SESSION, &sc, NULL))
        return 9;
    sc.execution_profile = ifn_batch_public_text(selected);
    ifn_infer_session *session = NULL;
    if (api->session_create(model, &sc, &session, NULL) || api->session_prepare(session, NULL))
        return 10;
    ifn_infer_batch_capabilities_v1 caps;
    IFN_INFER_INIT(caps);
    if (batch->capabilities(session, &caps, NULL) || caps.physical_width != 2 ||
        caps.max_active_runs != 1)
        return 11;
    for (unsigned mode = 0; mode < (speculative ? 2u : 4u); mode++) {
        ifn_infer_request *requests[3] = {NULL, NULL, NULL};
        ifn_batch_public_observer observers[3] = {{0, 2}, {0, 0}, {0, 0}};
        ifn_infer_batch_member_v1 members[3];
        for (unsigned i = 0; i < (mode == 2 ? 3u : 2u); i++) {
            ifn_infer_request_config_v1 c;
            IFN_INFER_INIT(c);
            if (api->defaults(IFN_DEFAULT_REQUEST, &c, NULL))
                return 12;
            c.max_output_tokens = 4;
            c.output_kind = IFN_OUTPUT_RAW_TOKENS;
            ifn_infer_batch_request_v1 profile;
            IFN_INFER_INIT(profile);
            profile.execution_profile = ifn_batch_public_text(selected);
            ifn_infer_extension_v1 ext;
            IFN_INFER_INIT(ext);
            ext.id = IFN_INFER_EXT_BATCH_REQUEST;
            ext.version = 1;
            ext.payload_bytes = sizeof profile;
            ext.payload = &profile;
            c.extensions.data = &ext;
            c.extensions.count = 1;
            c.extensions.stride = sizeof ext;
            ifn_infer_input_v1 in;
            IFN_INFER_INIT(in);
            int32_t tokens[] = {65, 66};
            in.kind = IFN_INPUT_TOKENS;
            in.tokens = tokens;
            in.token_count = 2;
            if (api->request_create(session, &in, &c, &requests[i], NULL))
                return 13;
            IFN_INFER_INIT(members[i]);
            members[i].request = requests[i];
            members[i].emit = ifn_batch_public_emit;
            members[i].context = &observers[i];
        }
        ifn_infer_batch_config_v1 c;
        IFN_INFER_INIT(c);
        if (batch->defaults(&c, NULL))
            return 14;
        ifn_infer_array array;
        memset(&array, 0, sizeof array);
        array.data = members;
        array.count = 2;
        array.stride = sizeof members[0];
        ifn_infer_batch *child = NULL;
        if (batch->create(session, &c, array, &child, NULL))
            return 15;
        ifn_infer_batch_memory_plan_v1 plan;
        IFN_INFER_INIT(plan);
        if (batch->plan(child, &plan, NULL) || !plan.additional_owned_device_bytes ||
            !(plan.unknown_fields & IFN_INFER_MEMORY_UNKNOWN_VENDOR))
            return 16;
        if (batch->prepare(child, NULL))
            return 17;
        if (mode == 3) {
            ifn_infer_batch_ticket_v1 tickets[2];
            memset(tickets, 0, sizeof tickets);
            if (prefill->begin(child, tickets, 2, NULL) ||
                life->step(child, NULL) != IFN_INFER_INVALID_STATE ||
                refill->step(child, NULL) != IFN_INFER_INVALID_STATE)
                return 53;
            for (unsigned i = 0; i < 2; i++) {
                uint32_t done = 99;
                if (prefill->prefill(child, tickets[i], &done, NULL) || done || observers[i].count)
                    return 54;
            }
            for (unsigned i = 0; i < 2; i++) {
                uint32_t done = 0;
                if (prefill->prefill(child, tickets[i], &done, NULL) || !done)
                    return 55;
            }
            for (unsigned tick = 0; tick < 3; tick++)
                if (prefill->step(child, NULL))
                    return 56;
            for (unsigned i = 0; i < 2; i++) {
                ifn_infer_result_v1 result;
                IFN_INFER_INIT(result);
                if (api->request_result(requests[i], &result, NULL) ||
                    result.status != (uint32_t)(i ? IFN_OK : IFN_CANCELLED) ||
                    result.generated_tokens != (i ? 4u : 2u) ||
                    prefill->retire(child, tickets[i], NULL))
                    return 57;
            }
        } else if (mode == 2) {
            int rc = ifn_batch_public_refill(api, life, refill, child, requests, &members[2]);
            if (rc)
                return rc;
        } else if (mode) {
            int rc = ifn_batch_public_incremental(api, life, child, requests);
            if (rc)
                return rc;
        } else {
            if (batch->run(child, NULL))
                return 17;
            for (unsigned i = 0; i < 2; i++) {
                ifn_infer_result_v1 result;
                IFN_INFER_INIT(result);
                if (api->request_result(requests[i], &result, NULL) ||
                    result.status != (uint32_t)(i ? IFN_OK : IFN_CANCELLED) ||
                    result.generated_tokens != (i ? 4u : 2u))
                    return 18;
                if (api->request_close(&requests[i], NULL) != IFN_BUSY)
                    return 19;
            }
        }
        if (batch->close(&child, NULL) || child)
            return 20;
        for (unsigned i = 0; i < 3; i++)
            if (api->request_close(&requests[i], NULL))
                return 21;
    }
    if (api->session_close(&session, NULL) || api->model_close(&model, NULL))
        return 22;
    puts("installed batch consumer: ABI layout, discovery, retained members, independent "
         "cancellation and cleanup passed");
    return 0;
}

int main(int argc, char **argv) {
    int result = ifn_batch_public_run(argc, argv, 0);
    return result ? result : ifn_batch_public_run(argc, argv, 1);
}
