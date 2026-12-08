/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real provider-table consumer. Expected tokens stay in the offline validator. */
#include "ifn.h"
#include "benchmark_prompts.h"
#include <stdlib.h>
#include <stdbool.h>

enum { IFN_PROVIDER_CONTEXT = 32768, IFN_PROVIDER_OUTPUT = 8192 };

static bool ifn_provider_mtp(void) {
    return getenv("INKLEBERRY_BATCH_MTP") != NULL;
}

static const char *ifn_provider_profile(void) {
    return ifn_provider_mtp() ? IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1
                              : IFN_INFER_BATCH_PROFILE_MMA_V1;
}

typedef struct {
    int32_t tokens[IFN_PROVIDER_OUTPUT];
    size_t count, cancel_at;
} ifn_provider_capture;

static uint32_t IFN_INFER_CALL ifn_provider_emit(void *ctx, const ifn_infer_event_v1 *e) {
    ifn_provider_capture *c = ctx;
    if (e->kind != IFN_EVENT_TOKENS || e->token_count != 1 || e->sequence != c->count ||
        c->count == IFN_PROVIDER_OUTPUT)
        return 999;
    c->tokens[c->count++] = e->tokens[0];
    return c->cancel_at && c->count >= c->cancel_at ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

static ifn_infer_bytes ifn_provider_text(const char *s) {
    return (ifn_infer_bytes){s, strlen(s)};
}

static int ifn_provider_prompt(bool long_output, const char *root, unsigned id, char *text) {
    if (!long_output)
        return ifn_benchmark_prompt(id, text, 100000);
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%u.txt", root, id);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    size_t bytes = fread(text, 1, 99999, f);
    int bad = ferror(f) || !bytes || bytes == 99999 || memchr(text, 0, bytes);
    bad |= fclose(f) != 0;
    text[bytes] = 0;
    return bad;
}

static ifn_status ifn_provider_lifecycle_run(const ifn_infer_api_v1 *api,
                                             const ifn_infer_batch_lifecycle_api_v1 *life,
                                             const ifn_infer_batch_prefill_api_v1 *prefill,
                                             ifn_infer_batch *child, ifn_infer_request **requests,
                                             size_t count, ifn_infer_result_v1 *results,
                                             unsigned *early, ifn_infer_error_v1 *error) {
    ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
    ifn_status rc = prefill ? prefill->begin(child, tickets, 2, error) : life->begin(child, error);
    if (rc)
        return rc;
    if (prefill) {
        uint32_t done[2] = {0};
        unsigned slices = 0;
        for (size_t i = 0; i < count; i++) {
            ifn_infer_progress_v1 progress;
            IFN_INFER_INIT(progress);
            rc = api->request_progress(requests[i], &progress, error);
            if (rc || progress.generated_tokens || progress.prompt_tokens_processed)
                return IFN_INVALID_ARGUMENT;
        }
        while (!done[0] || (count == 2 && !done[1])) {
            for (size_t i = 0; i < count; i++) {
                if (done[i])
                    continue;
                rc = prefill->prefill(child, tickets[i], &done[i], error);
                if (rc)
                    return rc;
                slices++;
                if (slices > 128)
                    return IFN_LIMIT;
                /* Decode only after a lane has completed prefill. The other
                 * prompt must stay attached and unpublished between slices. */
                ifn_infer_batch_info_v1 info;
                IFN_INFER_INIT(info);
                const void *raw = NULL;
                rc = api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &raw, error);
                if (rc)
                    return rc;
                const ifn_infer_batch_api_v1 *batch = raw;
                rc = batch->info(child, &info, error);
                if (rc)
                    return rc;
                if (info.state == IFN_BATCH_RUNNING && (done[0] || done[1])) {
                    rc = prefill->step(child, error);
                    if (rc)
                        return rc;
                }
            }
        }
        printf("{\"provider_prefill\":true,\"slices\":%u,\"members\":%zu}\n", slices, count);
    }
    for (size_t pending = count; pending;) {
        for (size_t i = 0; i < count; i++) {
            if (!requests[i])
                continue;
            IFN_INFER_INIT(results[i]);
            rc = api->request_result(requests[i], &results[i], error);
            if (rc == IFN_INFER_NOT_READY)
                continue;
            if (rc)
                return rc;
            ifn_infer_bytes profile = ifn_provider_text(ifn_provider_profile());
            if (results[i].resolved_execution_profile.bytes != profile.bytes ||
                memcmp(results[i].resolved_execution_profile.data, profile.data,
                       (size_t)profile.bytes))
                return IFN_INVALID_ARGUMENT;
            /* Do not retain a borrowed result span after request close. */
            results[i].resolved_execution_profile = (ifn_infer_bytes){0};
            for (size_t j = 0; j < count; j++) {
                if (i != j && requests[j]) {
                    ifn_infer_result_v1 peer;
                    IFN_INFER_INIT(peer);
                    if (api->request_result(requests[j], &peer, error) == IFN_INFER_NOT_READY)
                        (*early)++;
                }
            }
            rc = prefill ? prefill->retire(child, tickets[i], error)
                         : life->retire(child, (uint32_t)i, error);
            if (rc)
                return rc;
            if ((prefill ? prefill->retire(child, tickets[i], error)
                         : life->retire(child, (uint32_t)i, error)) != IFN_INFER_INVALID_STATE)
                return IFN_INVALID_ARGUMENT;
            rc = api->request_close(&requests[i], error);
            if (rc)
                return rc;
            pending--;
        }
        if (pending && (rc = prefill ? prefill->step(child, error) : life->step(child, error)))
            return rc;
    }
    return IFN_OK;
}

static ifn_status ifn_provider_request(const ifn_infer_api_v1 *api, ifn_infer_session *session,
                                       const char *prompt, uint64_t limit, ifn_infer_request **out,
                                       ifn_infer_error_v1 *error) {
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    ifn_status rc = api->defaults(IFN_DEFAULT_REQUEST, &c, error);
    if (rc)
        return rc;
    c.max_output_tokens = limit;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_batch_request_v1 profile;
    IFN_INFER_INIT(profile);
    profile.execution_profile = ifn_provider_text(ifn_provider_profile());
    ifn_infer_extension_v1 ext[2];
    IFN_INFER_INIT(ext[0]);
    ext[0].id = IFN_INFER_EXT_BATCH_REQUEST;
    ext[0].version = 1;
    ext[0].payload = &profile;
    ext[0].payload_bytes = sizeof profile;
    /* Match the frozen corpus's unprefixed assistant generation,
     * rather than comparing different chat templates. */
    ifn_infer_inkling_request_v1 thinking;
    IFN_INFER_INIT(thinking);
    thinking.enable_thinking = 1;
    thinking.draft_tokens = ifn_provider_mtp() ? 1 : 0;
    IFN_INFER_INIT(ext[1]);
    ext[1].id = IFN_INFER_EXT_INKLING_REQUEST;
    ext[1].version = 1;
    ext[1].payload = &thinking;
    ext[1].payload_bytes = sizeof thinking;
    c.extensions = (ifn_infer_array){ext, 2, sizeof ext[0], 0};
    ifn_infer_message_v1 message;
    IFN_INFER_INIT(message);
    message.role = IFN_ROLE_USER;
    message.content_present = 1;
    message.content = ifn_provider_text(prompt);
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_CHAT;
    input.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
    return api->request_create(session, &input, &c, out, error);
}

static void ifn_provider_receipt(unsigned pair, unsigned scenario, unsigned member, unsigned slot,
                                 const ifn_provider_capture *capture,
                                 const ifn_infer_result_v1 *result) {
    printf("{\"pair\":%u,\"scenario\":%u,\"member\":%u,\"slot\":%u,"
           "\"profile\":%u,\"status\":%u,\"finish\":%u,\"tokens\":[",
           pair, scenario, member, slot, ifn_provider_mtp() ? 2 : 1, result->status,
           result->finish_reason);
    for (size_t j = 0; j < capture->count; j++)
        printf("%s%d", j ? "," : "", capture->tokens[j]);
    puts("]}");
    fflush(stdout);
}

static bool ifn_provider_result_matches(const ifn_provider_capture *capture,
                                        const ifn_infer_result_v1 *result) {
    ifn_infer_bytes profile = ifn_provider_text(ifn_provider_profile());
    return result->generated_tokens == capture->count &&
           result->resolved_execution_profile.bytes == profile.bytes &&
           !memcmp(result->resolved_execution_profile.data, profile.data, (size_t)profile.bytes);
}

static ifn_status ifn_provider_refill_run(const ifn_infer_api_v1 *api,
                                          const ifn_infer_batch_api_v1 *batch,
                                          const ifn_infer_batch_refill_api_v1 *refill,
                                          ifn_infer_session *session, char prompts[2][100000],
                                          uint64_t limit, unsigned pair, unsigned slot,
                                          ifn_infer_batch **child, ifn_infer_request **requests,
                                          ifn_provider_capture *captures, unsigned *active,
                                          ifn_infer_error_v1 *error) {
    ifn_infer_batch_member_v1 members[2];
    memset(captures, 0, 2 * sizeof *captures);
    ifn_status rc;
    for (unsigned i = 0; i < 2; i++) {
        rc = ifn_provider_request(api, session, prompts[i == slot ? 0 : 1], i == slot ? 1 : limit,
                                  &requests[i], error);
        if (rc)
            return rc;
        IFN_INFER_INIT(members[i]);
        members[i].request = requests[i];
        members[i].emit = ifn_provider_emit;
        members[i].context = &captures[i];
    }
    ifn_infer_batch_config_v1 config;
    IFN_INFER_INIT(config);
    rc = batch->defaults(&config, error);
    if (rc)
        return rc;
    config.free_device_headroom = UINT64_C(8) * 1024 * 1024 * 1024;
    rc = batch->create(session, &config, (ifn_infer_array){members, 2, sizeof members[0], 0}, child,
                       error);
    if (rc)
        return rc;
    rc = batch->prepare(*child, error);
    if (rc)
        return rc;
    ifn_infer_batch_ticket_v1 tickets[2];
    rc = refill->begin(*child, tickets, 2, error);
    if (rc)
        return rc;
    ifn_infer_batch_ticket_v1 old = {0, 0, 0};
    for (unsigned stage = 0; stage < 3; stage++) {
        if (stage) {
            size_t before = captures[1 - slot].count;
            ifn_infer_result_v1 peer;
            IFN_INFER_INIT(peer);
            if (api->request_result(requests[1 - slot], &peer, error) == IFN_INFER_NOT_READY)
                (*active)++;
            captures[slot] = (ifn_provider_capture){0};
            captures[slot].cancel_at = stage == 1 ? 1 : 0;
            rc = ifn_provider_request(api, session, prompts[0], limit, &requests[slot], error);
            if (rc)
                return rc;
            members[slot].request = requests[slot];
            rc = refill->admit(*child, slot, &members[slot], &tickets[slot], error);
            if (rc)
                return rc;
            if (captures[1 - slot].count != before || tickets[slot].generation != stage + 1 ||
                refill->retire(*child, old, error) != IFN_INFER_INVALID_STATE)
                return IFN_INVALID_ARGUMENT;
        }
        ifn_infer_result_v1 result;
        for (;;) {
            IFN_INFER_INIT(result);
            rc = api->request_result(requests[slot], &result, error);
            if (rc != IFN_INFER_NOT_READY)
                break;
            rc = refill->step(*child, error);
            if (rc)
                return rc;
        }
        if (rc || !ifn_provider_result_matches(&captures[slot], &result))
            return rc ? rc : IFN_INVALID_ARGUMENT;
        ifn_provider_receipt(pair, 6 + slot, stage, slot, &captures[slot], &result);
        rc = refill->retire(*child, tickets[slot], error);
        if (rc)
            return rc;
        old = tickets[slot];
        rc = api->request_close(&requests[slot], error);
        if (rc)
            return rc;
    }
    ifn_infer_result_v1 result;
    for (;;) {
        IFN_INFER_INIT(result);
        rc = api->request_result(requests[1 - slot], &result, error);
        if (rc != IFN_INFER_NOT_READY)
            break;
        rc = refill->step(*child, error);
        if (rc)
            return rc;
    }
    if (rc || !ifn_provider_result_matches(&captures[1 - slot], &result))
        return rc ? rc : IFN_INVALID_ARGUMENT;
    ifn_provider_receipt(pair, 6 + slot, 3, 1 - slot, &captures[1 - slot], &result);
    rc = refill->retire(*child, tickets[1 - slot], error);
    return rc ? rc : api->request_close(&requests[1 - slot], error);
}

static ifn_status
ifn_provider_pending_cancel(const ifn_infer_api_v1 *api, const ifn_infer_batch_api_v1 *batch,
                            const ifn_infer_batch_prefill_api_v1 *prefill,
                            ifn_infer_session *session, const char *prompt, unsigned slot,
                            ifn_infer_batch **child, ifn_infer_request **requests,
                            ifn_provider_capture *captures, ifn_infer_error_v1 *error) {
    ifn_infer_batch_member_v1 members[2];
    ifn_status rc;
    for (unsigned i = 0; i < 2; i++) {
        memset(&captures[i], 0, sizeof captures[i]);
        rc = ifn_provider_request(api, session, prompt, 32, &requests[i], error);
        if (rc)
            return rc;
        IFN_INFER_INIT(members[i]);
        members[i].request = requests[i];
        members[i].emit = ifn_provider_emit;
        members[i].context = &captures[i];
    }
    ifn_infer_batch_config_v1 config;
    IFN_INFER_INIT(config);
    rc = batch->defaults(&config, error);
    if (!rc)
        rc = batch->create(session, &config, (ifn_infer_array){members, 2, sizeof members[0], 0},
                           child, error);
    if (!rc)
        rc = batch->prepare(*child, error);
    ifn_infer_batch_ticket_v1 tickets[2] = {{0}};
    if (!rc)
        rc = prefill->begin(*child, tickets, 2, error);
    uint32_t done[2] = {0};
    for (unsigned i = 0; i < 2 && !rc; i++) {
        rc = prefill->prefill(*child, tickets[i], &done[i], error);
        if (!rc && done[i])
            rc = IFN_INVALID_ARGUMENT;
    }
    if (rc)
        return rc;
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    rc = api->request_progress(requests[slot], &progress, error);
    if (rc || !progress.prompt_tokens_processed || progress.generated_tokens)
        return IFN_INVALID_ARGUMENT;
    uint32_t disposition;
    rc = api->request_cancel(requests[slot], &disposition, error);
    if (!rc)
        rc = prefill->prefill(*child, tickets[slot], &done[slot], error);
    if (rc || !done[slot])
        return rc ? rc : IFN_INVALID_ARGUMENT;
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    rc = api->request_result(requests[slot], &result, error);
    if (rc || result.status != IFN_CANCELLED || result.generated_tokens || captures[slot].count)
        return IFN_INVALID_ARGUMENT;
    rc = prefill->retire(*child, tickets[slot], error);
    if (!rc)
        rc = api->request_close(&requests[slot], error);
    if (rc)
        return rc;
    rc = ifn_provider_request(api, session, prompt, 32, &requests[slot], error);
    if (rc)
        return rc;
    members[slot].request = requests[slot];
    ifn_infer_batch_ticket_v1 old = tickets[slot];
    rc = prefill->enqueue(*child, slot, &members[slot], &tickets[slot], error);
    if (rc || tickets[slot].generation <= old.generation)
        return IFN_INVALID_ARGUMENT;
    uint32_t rejected = 99;
    if (prefill->prefill(*child, old, &rejected, error) != IFN_INFER_INVALID_STATE || rejected)
        return IFN_INVALID_ARGUMENT;
    done[slot] = 0;
    for (unsigned tick = 0; tick < 256; tick++) {
        for (unsigned i = 0; i < 2; i++) {
            if (!done[i] && (rc = prefill->prefill(*child, tickets[i], &done[i], error)))
                return rc;
        }
        ifn_infer_batch_info_v1 info;
        IFN_INFER_INIT(info);
        rc = batch->info(*child, &info, error);
        if (rc)
            return rc;
        if (info.state == IFN_BATCH_TERMINAL)
            break;
        rc = prefill->step(*child, error);
        if (rc || tick == 255)
            return rc ? rc : IFN_LIMIT;
    }
    printf("{\"provider_pending_cancel\":true,\"slot\":%u,\"processed\":%llu,\"tokens\":[", slot,
           (unsigned long long)progress.prompt_tokens_processed);
    for (unsigned i = 0; i < 2; i++) {
        IFN_INFER_INIT(result);
        rc = api->request_result(requests[i], &result, error);
        if (rc || !ifn_provider_result_matches(&captures[i], &result) || result.status)
            return IFN_INVALID_ARGUMENT;
        printf("%s[", i ? "," : "");
        for (size_t j = 0; j < captures[i].count; j++)
            printf("%s%d", j ? "," : "", captures[i].tokens[j]);
        printf("]");
        rc = prefill->retire(*child, tickets[i], error);
        if (!rc)
            rc = api->request_close(&requests[i], error);
        if (rc)
            return rc;
    }
    puts("]}");
    return batch->close(child, error);
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3)
        return 2;
    const void *raw = NULL;
    const ifn_infer_api_v1 *api = NULL;
    const ifn_infer_batch_api_v1 *batch = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_batch *child = NULL;
    ifn_infer_request *requests[2] = {0};
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    int failed = 0;
    bool do_refill = getenv("INKLEBERRY_PROVIDER_REFILL") != NULL;
    bool sliced = getenv("INKLEBERRY_PROVIDER_PREFILL") != NULL;
    if (ifn_provider_mtp() && (do_refill || sliced))
        return 2;
    const ifn_infer_batch_prefill_api_v1 *prefill = NULL;
    bool lifecycle = sliced || do_refill || getenv("INKLEBERRY_PROVIDER_LIFECYCLE") != NULL;
    unsigned active_refills = 0;
    ifn_provider_capture captures[2];
    const ifn_infer_batch_refill_api_v1 *refill = NULL;
    unsigned early = 0;
    const ifn_infer_batch_lifecycle_api_v1 *life = NULL;
#define IFN_PROVIDER_TRY(call)                                                                     \
    do {                                                                                           \
        if ((call)) {                                                                              \
            fprintf(stderr, "M2 line %d: status %u: %.*s\n", __LINE__, error.status,               \
                    (int)error.message_bytes, error.message);                                      \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_PROVIDER_TRY(ifn_infer_get_api(1, 0, &raw));
    api = raw;
    IFN_PROVIDER_TRY(api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &raw, &error));
    batch = raw;
    if (lifecycle) {
        IFN_PROVIDER_TRY(api->query_extension(IFN_INFER_EXT_BATCH_LIFECYCLE_API, 1, &raw, &error));
        life = raw;
        IFN_PROVIDER_TRY(life->version != 1 || life->struct_size < sizeof *life || !life->begin ||
                         !life->step || !life->retire);
    }
    if (sliced) {
        IFN_PROVIDER_TRY(api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 1, &raw, &error));
        prefill = raw;
        IFN_PROVIDER_TRY(prefill->struct_size < sizeof *prefill || prefill->version != 1 ||
                         !prefill->begin || !prefill->step || !prefill->enqueue ||
                         !prefill->prefill || !prefill->retire);
    }
    if (do_refill) {
        IFN_PROVIDER_TRY(api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &raw, &error));
        refill = raw;
        IFN_PROVIDER_TRY(refill->struct_size < sizeof *refill || refill->version != 1 ||
                         !refill->begin || !refill->step || !refill->admit || !refill->retire);
    }
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_PROVIDER_TRY(api->defaults(IFN_DEFAULT_MODEL, &mc, &error));
    mc.weight_profile = ifn_provider_text(ifn_provider_mtp() ? "nvfp4-mtp" : "nvfp4-ar");
    IFN_PROVIDER_TRY(api->model_create(&mc, &model, &error));
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = ifn_provider_text(argv[1]);
    source.format_id = ifn_provider_text("inkling-safetensors");
    IFN_PROVIDER_TRY(api->model_load(model, &source, &error));
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_PROVIDER_TRY(api->defaults(IFN_DEFAULT_SESSION, &sc, &error));
    sc.execution_profile = ifn_provider_text(ifn_provider_profile());
    sc.context_tokens = IFN_PROVIDER_CONTEXT;
    IFN_PROVIDER_TRY(api->session_create(model, &sc, &session, &error));
    IFN_PROVIDER_TRY(api->session_prepare(session, &error));
    bool long_output = argc == 3;
    const unsigned queue[] = {0, 1, 2, 3, 4, 5, 6, 0};
    for (unsigned pair = 0; pair < (long_output ? 2u : 4u); pair++) {
        char prompts[2][100000];
        for (unsigned i = 0; i < 2; i++)
            IFN_PROVIDER_TRY(ifn_provider_prompt(long_output, long_output ? argv[2] : NULL,
                                                 queue[pair * 2 + i], prompts[i]));
        for (unsigned scenario = 0; scenario < 6; scenario++) {
            size_t count = scenario == 2 || scenario == 3 ? 1 : 2;
            memset(captures, 0, sizeof captures);
            ifn_infer_batch_member_v1 members[2];
            unsigned ids[2];
            for (unsigned i = 0; i < count; i++) {
                unsigned id = scenario == 1 ? 1 - i : scenario == 3 ? 1 : i;
                ids[i] = id;
                captures[i].cancel_at = scenario == 4 + id ? (long_output ? 1024 : 4) : 0;
                IFN_PROVIDER_TRY(ifn_provider_request(api, session, prompts[id],
                                                      long_output ? IFN_PROVIDER_OUTPUT : 96,
                                                      &requests[i], &error));
                IFN_INFER_INIT(members[i]);
                members[i].request = requests[i];
                members[i].emit = ifn_provider_emit;
                members[i].context = &captures[i];
            }
            ifn_infer_batch_config_v1 config;
            IFN_INFER_INIT(config);
            IFN_PROVIDER_TRY(batch->defaults(&config, &error));
            config.free_device_headroom = UINT64_C(8) * 1024 * 1024 * 1024;
            IFN_PROVIDER_TRY(batch->create(session, &config,
                                           (ifn_infer_array){members, count, sizeof members[0], 0},
                                           &child, &error));
            IFN_PROVIDER_TRY(batch->prepare(child, &error));
            ifn_infer_result_v1 snapshots[2];
            if (lifecycle)
                IFN_PROVIDER_TRY(ifn_provider_lifecycle_run(api, life, prefill, child, requests,
                                                            count, snapshots, &early, &error));
            else
                IFN_PROVIDER_TRY(batch->run(child, &error));
            for (unsigned i = 0; i < count; i++) {
                ifn_infer_result_v1 result;
                IFN_INFER_INIT(result);
                if (lifecycle)
                    result = snapshots[i];
                else
                    IFN_PROVIDER_TRY(api->request_result(requests[i], &result, &error));
                IFN_PROVIDER_TRY(
                    result.generated_tokens != captures[i].count ||
                    (!lifecycle &&
                     (result.resolved_execution_profile.bytes != sc.execution_profile.bytes ||
                      memcmp(result.resolved_execution_profile.data, sc.execution_profile.data,
                             (size_t)sc.execution_profile.bytes))));
                ifn_provider_receipt(pair, scenario, ids[i], i, &captures[i], &result);
                if (!lifecycle)
                    IFN_PROVIDER_TRY(api->request_close(&requests[i], &error) != IFN_BUSY);
            }
            IFN_PROVIDER_TRY(batch->close(&child, &error));
            for (unsigned i = 0; i < count; i++)
                IFN_PROVIDER_TRY(api->request_close(&requests[i], &error));
        }
        if (sliced && pair == (long_output ? 1u : 3u)) {
            for (unsigned slot = 0; slot < 2; slot++)
                IFN_PROVIDER_TRY(ifn_provider_pending_cancel(api, batch, prefill, session,
                                                             prompts[1], slot, &child, requests,
                                                             captures, &error));
        }
        if (do_refill) {
            for (unsigned slot = 0; slot < 2; slot++) {
                IFN_PROVIDER_TRY(ifn_provider_refill_run(
                    api, batch, refill, session, prompts, long_output ? IFN_PROVIDER_OUTPUT : 96,
                    pair, slot, &child, requests, captures, &active_refills, &error));
                IFN_PROVIDER_TRY(batch->close(&child, &error));
            }
        }
    }
    if (do_refill) {
        IFN_PROVIDER_TRY(!active_refills);
        printf("{\"provider_refill\":true,\"active_refills\":%u}\n", active_refills);
    }
    if (lifecycle) {
        IFN_PROVIDER_TRY(!early);
        printf("{\"lifecycle\":true,\"early_retirements\":%u}\n", early);
    }
done:
    if (batch && child && batch->close(&child, &error))
        return 3;
    for (unsigned i = 0; api && i < 2; i++)
        if (api->request_close(&requests[i], &error))
            return 3;
    if (api && (api->session_close(&session, &error) || api->model_close(&model, &error)))
        return 3;
    return failed;
#undef IFN_PROVIDER_TRY
}
