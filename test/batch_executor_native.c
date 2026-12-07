/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Consumer of the internal M1 contract; expected tokens enter only the offline
 * validator. No benchmark controls or expected answers enter the executor. */
#include "engine_batch.h"
#include "ifn.h"
#include "ifn_gpu.h"
#include "benchmark_prompts.h"
#include <stdlib.h>

enum { IFN_BATCH_TEST_CONTEXT = 32768, IFN_BATCH_TEST_OUTPUT = 8192 };

typedef struct {
    int32_t output[IFN_BATCH_TEST_OUTPUT];
    size_t count, cancel_at, prefilled, cancel_prefilled;
} ifn_batch_capture;

static int ifn_batch_capture_token(void *context, int32_t token) {
    ifn_batch_capture *c = context;
    if (c->count == IFN_BATCH_TEST_OUTPUT)
        return 0;
    c->output[c->count++] = token;
    return 1;
}

static bool ifn_batch_capture_cancelled(void *context) {
    ifn_batch_capture *c = context;
    return (c->cancel_at && c->count >= c->cancel_at) ||
           (c->cancel_prefilled && c->prefilled >= c->cancel_prefilled);
}

static void ifn_batch_capture_prefilled(void *context, uint64_t count) {
    ((ifn_batch_capture *)context)->prefilled = (size_t)count;
}

static int ifn_batch_prompt(bool long_output, const char *root, unsigned case_id, char *text) {
    if (!long_output)
        return ifn_benchmark_prompt(case_id, text, 100000);
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/%u.txt", root, case_id);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    size_t bytes = fread(text, 1, 99999, f);
    int failed = ferror(f) || !bytes || bytes == 99999 || memchr(text, 0, bytes);
    if (fclose(f))
        failed = 1;
    text[bytes] = 0;
    return failed;
}

static void ifn_batch_receipt(unsigned pair, int scenario, unsigned member,
                              const ifn_batch_input *in, const ifn_batch_capture *capture,
                              const ifn_batch_result *result) {
    printf("{\"pair\":%u,\"scenario\":%d,\"member\":%u,\"slot\":%u,\"profile\":%u,"
           "\"status\":%u,\"finish\":%u,\"tokens\":[",
           pair, scenario, member, in->slot, result->profile, result->status,
           result->generation.finish_reason);
    for (size_t i = 0; i < capture->count; i++)
        printf("%s%d", i ? "," : "", capture->output[i]);
    printf("]}\n");
    fflush(stdout);
}

/* Refill a lane three times without closing its shared owner or advancing its
 * peer during prefill. Expected outputs remain exclusively in the validator. */
static ifn_status ifn_batch_refill_run(ifn_batch_executor *executor, unsigned pair, unsigned slot,
                                       ifn_batch_input *inputs, unsigned *active_refills) {
    ifn_batch_capture captures[2] = {0};
    ifn_run_control control = {ifn_batch_capture_cancelled, &captures[0], NULL};
    ifn_batch_input peer = inputs[1], input = inputs[0];
    peer.slot = 1 - slot;
    peer.context = &captures[1];
    peer.control = NULL;
    input.slot = slot;
    input.context = &captures[0];
    input.control = &control;
    ifn_batch_ticket live, ticket, previous = {0, 0};
    ifn_batch_result result, peer_result;
    ifn_status rc = ifn_batch_executor_begin(executor, &peer, 1, &live);
    if (rc)
        return rc;
    for (unsigned stage = 0; stage < 3; stage++) {
        size_t peer_count = captures[1].count;
        if (ifn_batch_executor_result(executor, live, &peer_result) == IFN_BUSY)
            (*active_refills)++;
        captures[0] = (ifn_batch_capture){0};
        captures[0].cancel_at = stage == 1 ? 1 : 0;
        input.max_new = stage == 0 ? 1 : inputs[0].max_new;
        rc = ifn_batch_executor_admit(executor, &input, &ticket);
        if (rc)
            return rc;
        if (captures[1].count != peer_count || ticket.generation != stage + 1)
            return IFN_INVALID_ARGUMENT;
        if (stage &&
            (ifn_batch_executor_result(executor, previous, &result) != IFN_INVALID_ARGUMENT ||
             ifn_batch_executor_retire(executor, previous) != IFN_INVALID_ARGUMENT))
            return IFN_INVALID_ARGUMENT;
        while ((rc = ifn_batch_executor_result(executor, ticket, &result)) == IFN_BUSY) {
            rc = ifn_batch_executor_step(executor);
            if (rc)
                return rc;
        }
        if (rc || result.generation.generated_tokens != captures[0].count)
            return rc ? rc : IFN_INVALID_ARGUMENT;
        ifn_batch_receipt(pair, (int)(6 + slot), stage, &input, &captures[0], &result);
        rc = ifn_batch_executor_retire(executor, ticket);
        if (rc)
            return rc;
        previous = ticket;
    }
    while ((rc = ifn_batch_executor_result(executor, live, &peer_result)) == IFN_BUSY) {
        rc = ifn_batch_executor_step(executor);
        if (rc)
            return rc;
    }
    if (rc || peer_result.generation.generated_tokens != captures[1].count)
        return rc ? rc : IFN_INVALID_ARGUMENT;
    ifn_batch_receipt(pair, (int)(6 + slot), 3, &peer, &captures[1], &peer_result);
    return ifn_batch_executor_retire(executor, live);
}

static ifn_status ifn_batch_incremental_run(ifn_batch_executor *executor,
                                            const ifn_batch_input *inputs, size_t count,
                                            ifn_batch_result *results, unsigned *early) {
    ifn_batch_ticket tickets[IFN_BATCH_WIDTH];
    bool retired[IFN_BATCH_WIDTH] = {false};
    ifn_status rc = ifn_batch_executor_begin(executor, inputs, count, tickets);
    if (rc)
        return rc;
    for (size_t pending = count; pending;) {
        for (size_t i = 0; i < count; i++) {
            if (retired[i])
                continue;
            rc = ifn_batch_executor_result(executor, tickets[i], &results[i]);
            if (rc == IFN_BUSY)
                continue;
            if (rc)
                return rc;
            for (size_t j = 0; j < count; j++) {
                ifn_batch_result peer;
                if (j != i && !retired[j] &&
                    ifn_batch_executor_result(executor, tickets[j], &peer) == IFN_BUSY)
                    (*early)++;
            }
            rc = ifn_batch_executor_retire(executor, tickets[i]);
            if (rc)
                return rc;
            if (ifn_batch_executor_result(executor, tickets[i], &results[i]) !=
                    IFN_INVALID_ARGUMENT ||
                ifn_batch_executor_retire(executor, tickets[i]) != IFN_INVALID_ARGUMENT)
                return IFN_INVALID_ARGUMENT;
            retired[i] = true;
            pending--;
        }
        if (pending && (rc = ifn_batch_executor_step(executor)))
            return rc;
    }
    return IFN_OK;
}

/* Private feasibility consumer: caller selects one unchanged prefill invocation,
 * then one decode tick. No scheduling policy enters the production executor. */
static ifn_status ifn_batch_sliced_run(ifn_batch_executor *executor, const ifn_batch_input *inputs,
                                       size_t count, ifn_batch_result *results, unsigned *early,
                                       unsigned pair, unsigned scenario) {
    if (count != 2)
        return ifn_batch_incremental_run(executor, inputs, count, results, early);
    unsigned initial = inputs[0].token_count > inputs[1].token_count ? 1 : 0;
    unsigned late = 1 - initial;
    ifn_batch_ticket tickets[2];
    ifn_status rc = ifn_batch_executor_begin(executor, inputs + initial, 1, tickets + initial);
    if (rc)
        return rc;
    rc = ifn_batch_executor_enqueue(executor, inputs + late, tickets + late);
    if (rc)
        return rc;
    bool retired[2] = {false}, prefilling = true;
    unsigned slices = 0;
    for (unsigned pending = 2; pending;) {
        if (prefilling) {
            rc = ifn_batch_executor_prefill_step(executor, tickets[late]);
            if (rc == IFN_BUSY)
                prefilling = false;
            else if (rc)
                return rc;
            else
                slices++;
        }
        for (unsigned i = 0; i < 2; i++) {
            if (retired[i])
                continue;
            rc = ifn_batch_executor_result(executor, tickets[i], results + i);
            if (rc == IFN_BUSY)
                continue;
            if (rc)
                return rc;
            if (!retired[1 - i])
                (*early)++;
            rc = ifn_batch_executor_retire(executor, tickets[i]);
            if (rc)
                return rc;
            retired[i] = true;
            if (i == late)
                prefilling = false;
            pending--;
        }
        if (pending && (rc = ifn_batch_executor_step(executor)))
            return rc;
    }
    printf(
        "{\"prefill_slices\":%u,\"prompt_tokens\":%zu,\"pair\":%u,\"scenario\":%u,\"slot\":%u}\n",
        slices, inputs[late].token_count, pair, scenario, inputs[late].slot);
    return IFN_OK;
}

static ifn_status ifn_batch_sliced_cancel(ifn_session *session, unsigned pair, int32_t *tokens,
                                          size_t count, int32_t *peer_tokens, size_t peer_count) {
    for (unsigned slot = 0; slot < 2; slot++) {
        ifn_batch_executor *executor = NULL;
        ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_V1, (size_t)8 * 1024 * 1024 * 1024,
                                   (size_t)8 * 1024 * 1024 * 1024};
        ifn_status rc = ifn_batch_executor_create(session, &config, &executor);
        if (rc)
            return rc;
        rc = ifn_batch_executor_prepare(executor);
        ifn_batch_capture captures[2] = {0};
        captures[0].cancel_prefilled = 2048;
        ifn_run_control control = {ifn_batch_capture_cancelled, &captures[0],
                                   ifn_batch_capture_prefilled};
        ifn_batch_input peer = {IFN_BATCH_PROFILE_MMA_V1, 1 - slot,     peer_tokens, peer_count, 96,
                                ifn_batch_capture_token,  &captures[1], NULL};
        ifn_batch_input late = {IFN_BATCH_PROFILE_MMA_V1, slot,         tokens,  count, 96,
                                ifn_batch_capture_token,  &captures[0], &control};
        ifn_batch_ticket live = {0}, ticket = {0};
        if (!rc)
            rc = ifn_batch_executor_begin(executor, &peer, 1, &live);
        if (!rc)
            rc = ifn_batch_executor_enqueue(executor, &late, &ticket);
        if (!rc)
            rc = ifn_batch_executor_prefill_step(executor, ticket);
        ifn_batch_result result = {0};
        if (!rc)
            rc = ifn_batch_executor_result(executor, ticket, &result);
        if (!rc && (result.status != IFN_CANCELLED || result.generation.generated_tokens ||
                    captures[0].prefilled != 2048 || captures[0].count))
            rc = IFN_INVALID_ARGUMENT;
        if (!rc)
            rc = ifn_batch_executor_retire(executor, ticket);
        while (!rc) {
            rc = ifn_batch_executor_result(executor, live, &result);
            if (rc != IFN_BUSY)
                break;
            rc = ifn_batch_executor_step(executor);
        }
        if (!rc && result.status != IFN_OK)
            rc = result.status;
        if (!rc) {
            printf("{\"prefill_cancel\":true,\"pair\":%u,\"slot\":%u,\"processed\":%zu,\"input_"
                   "tokens\":%zu,\"peer_tokens\":[",
                   pair, slot, captures[0].prefilled, count);
            for (size_t i = 0; i < captures[1].count; i++)
                printf("%s%d", i ? "," : "", captures[1].output[i]);
            puts("]}");
        }
        ifn_status close = ifn_batch_executor_close(&executor);
        if (rc || close)
            return rc ? rc : close;
    }
    return IFN_OK;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3)
        return 2;
    bool long_output = argc == 3;
    bool mtp = getenv("INKLEBERRY_BATCH_MTP") != NULL;
    uint32_t profile = mtp ? IFN_BATCH_PROFILE_MMA_MTP1_V1 : IFN_BATCH_PROFILE_MMA_V1;
    bool refill = getenv("INKLEBERRY_BATCH_REFILL") != NULL;
    bool sliced = getenv("INKLEBERRY_BATCH_PREFILL_SLICES") != NULL;
    bool incremental = sliced || refill || getenv("INKLEBERRY_BATCH_INCREMENTAL") != NULL;
    if (mtp && (refill || sliced))
        return 2;
    unsigned active_refills = 0;
    unsigned early = 0;
    const unsigned queue[] = {0, 1, 2, 3, 4, 5, 6, 0};
    unsigned pairs = long_output ? 2 : 4;
    size_t limit = long_output ? IFN_BATCH_TEST_OUTPUT : 96;
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_inkling_checkpoint *checkpoint = NULL;
    ifn_gpu_weights *weights = NULL;
    ifn_session *session = NULL;
    ifn_batch_executor *executor = NULL;
    char path[2048], mtp_path[2048], text[100000], rendered[110000];
    int32_t prompts[2][IFN_BATCH_TEST_CONTEXT], legacy[IFN_BATCH_TEST_OUTPUT];
    size_t counts[2];
    int failed = 0;
#define IFN_BATCH_NATIVE_TRY(call)                                                                 \
    do {                                                                                           \
        if ((call)) {                                                                              \
            fprintf(stderr, "M1 failure line %d: %s\n", __LINE__, ifn_last_error());               \
            failed = 1;                                                                            \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)
    IFN_BATCH_NATIVE_TRY(strlen(argv[1]) > 1500);
    snprintf(path, sizeof path, "%s/tokenizer.json", argv[1]);
    IFN_BATCH_NATIVE_TRY(ifn_tokenizer_open(path, NULL, &tokenizer));
    IFN_BATCH_NATIVE_TRY(ifn_tokenizer_scratch_create(NULL, &scratch));
    snprintf(path, sizeof path, "%s/model-00001-of-00001.safetensors", argv[1]);
    snprintf(mtp_path, sizeof mtp_path, "%s/mtp.safetensors", argv[1]);
    IFN_BATCH_NATIVE_TRY(
        ifn_inkling_checkpoint_open(path, mtp ? mtp_path : NULL, NULL, &checkpoint));
    ifn_weight_config wc = IFN_WEIGHT_CONFIG_INIT;
    wc.mode = 2;
    wc.with_mtp = mtp;
    IFN_BATCH_NATIVE_TRY(ifn_gpu_weights_create(&wc, NULL, &weights));
    IFN_BATCH_NATIVE_TRY(ifn_gpu_weights_load(weights, checkpoint));
    ifn_session_config sc = IFN_SESSION_CONFIG_INIT;
    sc.context_tokens = IFN_BATCH_TEST_CONTEXT;
    sc.use_graphs = 0;
    IFN_BATCH_NATIVE_TRY(ifn_session_create(weights, &sc, NULL, &session));
    for (unsigned pair = 0; pair < pairs; pair++) {
        for (unsigned i = 0; i < 2; i++) {
            size_t bytes = 0;
            IFN_BATCH_NATIVE_TRY(ifn_batch_prompt(long_output, long_output ? argv[2] : NULL,
                                                  queue[pair * 2 + i], text));
            IFN_BATCH_NATIVE_TRY(ifn_render_user_prompt(text, strlen(text), IFN_THINK_NONE,
                                                        rendered, sizeof rendered, &bytes));
            IFN_BATCH_NATIVE_TRY(ifn_tokenizer_encode(tokenizer, rendered, bytes, 1, scratch,
                                                      prompts[i], IFN_BATCH_TEST_CONTEXT,
                                                      &counts[i]));
        }
        ifn_generate_stats before, after;
        IFN_BATCH_NATIVE_TRY(ifn_session_generate(session, prompts[0], counts[0], limit, legacy,
                                                  IFN_BATCH_TEST_OUTPUT, NULL, NULL, &before));
        for (int scenario = 0; scenario < 6; scenario++) {
            ifn_batch_config config = {profile, (size_t)8 * 1024 * 1024 * 1024,
                                       (size_t)8 * 1024 * 1024 * 1024};
            if (!executor)
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_create(session, &config, &executor));
            ifn_batch_plan plan;
            IFN_BATCH_NATIVE_TRY(ifn_batch_executor_plan(executor, &plan));
            IFN_BATCH_NATIVE_TRY(plan.additional_device_bytes > config.additional_device_limit);
            if (!incremental || scenario == 0)
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_prepare(executor));
            ifn_batch_capture captures[2] = {0};
            ifn_run_control controls[2];
            ifn_batch_input inputs[2];
            ifn_batch_result results[2];
            size_t members = scenario == 2 || scenario == 3 ? 1 : 2;
            for (unsigned i = 0; i < members; i++) {
                captures[i].cancel_at = scenario == (int)(4 + i) ? (long_output ? 1024 : 4) : 0;
                controls[i] = (ifn_run_control){ifn_batch_capture_cancelled, &captures[i], NULL};
                unsigned slot = scenario == 1 ? 1 - i : scenario == 3 ? 1 : i;
                inputs[i] = (ifn_batch_input){profile,      slot,        prompts[i],
                                              counts[i],    limit,       ifn_batch_capture_token,
                                              &captures[i], &controls[i]};
            }
            if (sliced)
                IFN_BATCH_NATIVE_TRY(ifn_batch_sliced_run(executor, inputs, members, results,
                                                          &early, pair, (unsigned)scenario));
            else if (incremental)
                IFN_BATCH_NATIVE_TRY(
                    ifn_batch_incremental_run(executor, inputs, members, results, &early));
            else
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_run(executor, inputs, members, results));
            for (unsigned i = 0; i < members; i++) {
                IFN_BATCH_NATIVE_TRY(results[i].generation.generated_tokens != captures[i].count);
                ifn_batch_receipt(pair, scenario, i, &inputs[i], &captures[i], &results[i]);
            }
            if (!incremental)
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_close(&executor));
        }
        IFN_BATCH_NATIVE_TRY(ifn_batch_executor_close(&executor));
        if (refill) {
            for (unsigned slot = 0; slot < IFN_BATCH_WIDTH; slot++) {
                ifn_batch_config config = {profile, (size_t)8 * 1024 * 1024 * 1024,
                                           (size_t)8 * 1024 * 1024 * 1024};
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_create(session, &config, &executor));
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_prepare(executor));
                ifn_batch_input inputs[2];
                for (unsigned i = 0; i < 2; i++)
                    inputs[i] = (ifn_batch_input){profile,   i,     prompts[i],
                                                  counts[i], limit, ifn_batch_capture_token,
                                                  NULL,      NULL};
                IFN_BATCH_NATIVE_TRY(
                    ifn_batch_refill_run(executor, pair, slot, inputs, &active_refills));
                IFN_BATCH_NATIVE_TRY(ifn_batch_executor_close(&executor));
            }
        }
        if (sliced && counts[0] > 2048 && !long_output)
            IFN_BATCH_NATIVE_TRY(ifn_batch_sliced_cancel(session, pair, prompts[0], counts[0],
                                                         prompts[1], counts[1]));
        int32_t replay[IFN_BATCH_TEST_OUTPUT];
        IFN_BATCH_NATIVE_TRY(ifn_session_generate(session, prompts[0], counts[0], limit, replay,
                                                  IFN_BATCH_TEST_OUTPUT, NULL, NULL, &after));
        IFN_BATCH_NATIVE_TRY(before.generated_tokens != after.generated_tokens ||
                             memcmp(legacy, replay, before.generated_tokens * 4));
        printf("{\"pair\":%u,\"singleton_replay\":true,\"tokens\":%u}\n", pair,
               before.generated_tokens);
        fflush(stdout);
    }
    if (refill) {
        IFN_BATCH_NATIVE_TRY(active_refills == 0);
        printf("{\"refill\":true,\"active_refills\":%u}\n", active_refills);
    }
    if (incremental) {
        IFN_BATCH_NATIVE_TRY(early == 0);
        printf("{\"incremental\":true,\"early_retirements\":%u}\n", early);
    }
done:
    if (executor && ifn_batch_executor_close(&executor) != IFN_OK)
        return 1; /* Retain parent/device ownership until this test process exits. */
    if (session && ifn_session_destroy(&session) != IFN_OK)
        return 1;
    if (weights && ifn_gpu_weights_destroy(&weights) != IFN_OK)
        return 1;
    if (checkpoint)
        ifn_inkling_checkpoint_close(checkpoint);
    if (scratch)
        ifn_tokenizer_scratch_destroy(scratch);
    if (tokenizer)
        ifn_tokenizer_close(tokenizer);
    return failed;
}
