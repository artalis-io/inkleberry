/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real owner with a CPU device/forward double: lifecycle, not GPU numerics. */
#include "mock_gpu.h"
#include "engine_batch_internal.h"
#include <assert.h>

static unsigned ifn_batch_test_steps, ifn_batch_test_prefills;
static bool ifn_batch_test_cancel;
static int ifn_batch_test_forward_error;
static ifn_batch_executor *ifn_batch_test_owner;

size_t ifn_sizeof_expert_groups(void) {
    return 4096;
}

int32_t ifn_cuda_memset_async(void *p, int32_t value, size_t bytes, void *stream) {
    (void)stream;
    (void)p;
    (void)value;
    (void)bytes;
    return 0;
}

void ifn_prefix_invalidate(ifn_session *s) {
    (void)s;
}

ifn_status ifn_session_generate_owned(ifn_session *s, const int32_t *tokens, size_t n,
                                      int32_t *first, const ifn_run_control *control) {
    ifn_batch_test_prefills++;
    if (control && control->cancelled(control->context))
        return IFN_CANCELLED;
    *first = tokens[0];
    s->position = (int32_t)n;
    s->status = IFN_OK;
    return IFN_OK;
}

int ifn_batch_forward(ifn_batch_executor *e) {
    ifn_batch_test_steps++;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++)
        e->next[i] = e->lane[i].token + 1;
    return ifn_batch_test_forward_error;
}

static bool ifn_batch_test_cancelled(void *context) {
    (void)context;
    return ifn_batch_test_cancel;
}

static int ifn_batch_test_emit(void *context, int32_t token) {
    unsigned *count = context;
    (void)token;
    (*count)++;
    ifn_batch_result out;
    int32_t prompt = 1;
    ifn_batch_input input = {IFN_BATCH_PROFILE_MMA_V1, 0, &prompt, 1, 1, NULL, NULL, NULL};
    assert(ifn_batch_executor_run(ifn_batch_test_owner, &input, 1, &out) == IFN_BUSY);
    ifn_batch_executor *copy = ifn_batch_test_owner;
    assert(ifn_batch_executor_close(&copy) == IFN_BUSY && copy == ifn_batch_test_owner);
    if (*count == 2)
        ifn_batch_test_cancel = true;
    return 1;
}

static void ifn_batch_test_fixture(ifn_session *s, ifn_gpu_weights *w, ifn_mock_gpu_local_mock *m) {
    memset(s, 0, sizeof *s);
    memset(w, 0, sizeof *w);
    ifn_mock_gpu_local_reset(m);
    w->backend = ifn_mock_gpu_local_backend(m);
    w->config.mode = 2;
    s->weights = w;
    s->config = (ifn_session_config)IFN_SESSION_CONFIG_INIT;
    s->config.context_tokens = 128;
    s->config.use_graphs = 0;
    assert(ifn_options_resolve(NULL, &s->allocator) == IFN_OK);
    atomic_flag_clear(&s->busy);
    atomic_init(&s->cancelled, false);
    s->ready = true;
    s->stream = (void *)1;
    ifn_ar_schedule(s->schedule);
    ifn_ar_layout(s, 4096);
    s->capacity = s->offset;
    s->arena = ifn_test_reserve(s->capacity);
    assert(s->arena);
    ifn_ar_layout(s, 4096);
    ifn_batch_test_steps = ifn_batch_test_prefills = 0;
    ifn_batch_test_cancel = false;
    ifn_batch_test_forward_error = 0;
}

static void ifn_batch_test_release(ifn_session *s) {
    assert(!atomic_flag_test_and_set(&s->busy));
    atomic_flag_clear(&s->busy);
    assert(ifn_test_unreserve(s->arena, s->capacity) == 0);
}

static void *ifn_batch_test_oom(void *context, size_t bytes) {
    (void)context;
    (void)bytes;
    return NULL;
}

int main(void) {
    ifn_session *s = calloc(1, sizeof *s);
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    assert(s && w);
    ifn_mock_gpu_local_mock m;
    ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_V1, SIZE_MAX, 0};
    ifn_batch_executor *e = NULL;
    ifn_batch_test_fixture(s, w, &m);
    ifn_batch_config bad = config;
    bad.profile = 0;
    assert(ifn_batch_executor_create(s, &bad, &e) == IFN_UNSUPPORTED && !e);
    bad = config;
    bad.additional_device_limit = 1;
    assert(ifn_batch_executor_create(s, &bad, &e) == IFN_LIMIT && !e);
    ifn_allocate_fn allocate = s->allocator.allocate;
    s->allocator.allocate = ifn_batch_test_oom;
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OUT_OF_MEMORY && !e);
    s->allocator.allocate = allocate;
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    ifn_batch_executor *other = NULL;
    assert(ifn_batch_executor_create(s, &config, &other) == IFN_BUSY && !other);
    ifn_batch_plan plan;
    assert(ifn_batch_executor_plan(e, &plan) == IFN_OK);
    assert(plan.additional_device_bytes ==
           plan.history_bytes + plan.activation_bytes + plan.head_bytes);
    assert(plan.combined_device_bytes == s->capacity + plan.additional_device_bytes);
    assert(ifn_batch_executor_prepare(e) == IFN_OK && m.live == 4);
    int32_t prompts[] = {7, 31};
    ifn_run_control control = {ifn_batch_test_cancelled, NULL, NULL};
    unsigned emitted = 0;
    ifn_batch_input inputs[2] = {
        {IFN_BATCH_PROFILE_MMA_V1, 1, &prompts[0], 1, 5, ifn_batch_test_emit, &emitted, &control},
        {IFN_BATCH_PROFILE_MMA_V1, 0, &prompts[1], 1, 4, NULL, NULL, NULL}};
    ifn_batch_result results[2];
    inputs[0].profile = 0;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_UNSUPPORTED && !e->used);
    inputs[0].profile = IFN_BATCH_PROFILE_MMA_V1;
    inputs[0].slot = 0;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_INVALID_ARGUMENT && !e->used);
    inputs[0].slot = 1;
    ifn_batch_test_owner = e;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_OK);
    assert(results[0].status == IFN_CANCELLED && results[0].generation.generated_tokens == 2);
    assert(results[1].status == IFN_OK && results[1].generation.generated_tokens == 4);
    assert(results[1].generation.last_token == 34 && ifn_batch_test_steps == 3);
    assert(m.live == 4 && m.calls[ALLOC] == 4 && m.calls[IFN_MOCK_GPU_LOCAL_FREE] == 0);
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_BUSY);
    assert(ifn_batch_executor_close(&e) == IFN_OK && !e && m.live == 0);
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);

    /* A cancelled input must not prefill or prevent an independent peer from
     * completing. EOS in first-token handoff must not launch grouped decode. */
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    ifn_batch_test_cancel = true;
    inputs[0].emit = NULL;
    prompts[1] = 200006;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_OK);
    assert(results[0].status == IFN_CANCELLED && results[0].generation.generated_tokens == 0);
    assert(results[1].generation.finish_reason == IFN_FINISH_EOS);
    assert(results[1].generation.generated_tokens == 1 && ifn_batch_test_prefills == 1);
    assert(ifn_batch_test_steps == 0);
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);
    prompts[1] = 31;

    /* Ordinary execution failure is a qualification failure, never an implicit
     * fallback or a successful member result. Retained close is still required. */
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    ifn_batch_test_forward_error = 1;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_GPU_ERROR);
    assert(results[0].status == IFN_GPU_ERROR && results[1].status == IFN_GPU_ERROR);
    assert(e->poisoned && s->poisoned);
    assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
    ifn_batch_test_release(s);

    /* Each acquisition fails in turn: partial resources retain the parent lease
     * until close, then release exactly once. */
    for (unsigned fail = 1; fail <= 4; fail++) {
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        m.fail_op = ALLOC;
        m.fail_nth = fail;
        assert(ifn_batch_executor_prepare(e) == IFN_OUT_OF_MEMORY && e->poisoned);
        assert(m.live == fail - 1);
        m.fail_op = -1;
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && m.live == 0);
        ifn_batch_test_release(s);
    }
    for (unsigned op = 0; op < 2; op++) {
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        m.fail_op = op ? IFN_MOCK_GPU_LOCAL_FREE : SYNC;
        m.fail_nth = m.calls[m.fail_op] + 1;
        assert(ifn_batch_executor_close(&e) == IFN_GPU_ERROR && e);
        assert(m.live == (op ? 1u : 4u));
        assert(atomic_flag_test_and_set(&s->busy));
        m.fail_op = -1;
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && m.live == 0);
        ifn_batch_test_release(s);
    }
    /* A failed context restoration must remember the original caller scope;
     * retrying close must not adopt the executor's selected device as caller. */
    for (unsigned during_prepare = 0; during_prepare < 2; during_prepare++) {
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        if (!during_prepare)
            assert(ifn_batch_executor_prepare(e) == IFN_OK);
        m.fail_op = LEAVE;
        m.fail_nth = m.calls[LEAVE] + 1;
        if (during_prepare)
            assert(ifn_batch_executor_prepare(e) == IFN_GPU_ERROR);
        else
            assert(ifn_batch_executor_close(&e) == IFN_GPU_ERROR);
        assert(e && e->restore_pending && m.device == 0);
        m.fail_op = -1;
        assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
        assert(m.device == 42 && m.context == &m.context_marker);
        ifn_batch_test_release(s);
    }
    /* Device-selection failure cannot trigger work on the caller's device. */
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    size_t syncs = m.calls[SYNC];
    m.fail_op = IFN_MOCK_GPU_LOCAL_ENTER;
    m.fail_nth = m.calls[m.fail_op] + 1;
    assert(ifn_batch_executor_run(e, inputs, 2, results) == IFN_GPU_ERROR);
    assert(m.calls[SYNC] == syncs && ifn_batch_test_prefills == 0);
    m.fail_op = -1;
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);

    ifn_batch_test_fixture(s, w, &m);
    ifn_batch_config headroom = config;
    headroom.free_headroom = SIZE_MAX;
    assert(ifn_batch_executor_create(s, &headroom, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OUT_OF_MEMORY && !e->poisoned);
    assert(m.calls[ALLOC] == 0);
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);
    /* Combined reservation overflow must fail before any GPU allocation. */
    ifn_batch_test_fixture(s, w, &m);
    w->capacity = SIZE_MAX;
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_LIMIT && !e && !m.live);
    ifn_batch_test_release(s);
    free(w);
    free(s);
    puts("batch owner: explicit profiles, bounded plan, cancellation, reentry, allocation rollback "
         "and retained retirement passed");
    return 0;
}
