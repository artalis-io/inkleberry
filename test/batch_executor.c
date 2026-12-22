/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real owner with a CPU device/forward double: lifecycle, not GPU numerics. */
#include "mock_gpu.h"
#include "engine_batch_internal.h"
#include <assert.h>

static unsigned ifn_batch_test_steps, ifn_batch_test_prefills;
static bool ifn_batch_test_cancel, ifn_batch_test_wrong_draft, ifn_batch_test_bad_verify;
static int ifn_batch_test_forward_error;
static bool ifn_batch_test_cancel_prefill;
static unsigned ifn_batch_test_memsets;
static int ifn_batch_test_memset_fail;
static ifn_batch_executor *ifn_batch_test_owner;

size_t ifn_sizeof_expert_groups(void) {
    return 4096;
}

int32_t ifn_cuda_memset_async(void *p, int32_t value, size_t bytes, void *stream) {
    ifn_batch_test_memsets++;
    if (ifn_batch_test_memset_fail &&
        ifn_batch_test_memsets == (unsigned)ifn_batch_test_memset_fail)
        return 1;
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
    if (ifn_batch_test_cancel_prefill)
        return IFN_CANCELLED;
    if (control && control->cancelled(control->context))
        return IFN_CANCELLED;
    *first = tokens[0];
    s->position = (int32_t)n;
    s->status = IFN_OK;
    return IFN_OK;
}

ifn_status ifn_session_generate_owned_options(ifn_session *s, const int32_t *tokens, size_t n,
                                              const ifn_decode_options *options, int32_t *first,
                                              const ifn_run_control *control) {
    assert(options && options->draft_tokens == 1);
    return ifn_session_generate_owned(s, tokens, n, first, control);
}

ifn_status ifn_session_prefill_slice_owned(ifn_session *s, ifn_prefill_cursor *cursor,
                                           const int32_t *tokens, size_t count, int32_t *first,
                                           const ifn_run_control *control) {
    ifn_batch_test_prefills++;
    if (ifn_batch_test_cancel_prefill || (control && control->cancelled(control->context)))
        return IFN_CANCELLED;
    ifn_prefill_slice slice;
    assert(ifn_prefill_next(count - cursor->offset, &slice));
    cursor->total = count;
    cursor->offset += (size_t)slice.tokens;
    cursor->complete = slice.head;
    s->position = (int32_t)cursor->offset;
    *first = slice.head ? tokens[0] : -1;
    return IFN_OK;
}

int ifn_batch_forward(ifn_batch_executor *e) {
    ifn_batch_test_steps++;
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        if (e->config.profile == IFN_BATCH_PROFILE_MMA_MTP1_V1) {
            e->next[2 * i] = e->lane[i].token + 1;
            e->next[2 * i + 1] = e->lane[i].token + 2;
        } else
            e->next[i] = e->lane[i].token + 1;
    }
    return ifn_batch_test_forward_error;
}

int ifn_batch_spec_propose(ifn_batch_executor *e) {
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        e->lane[i].verify_tokens[0] = e->lane[i].token;
        e->lane[i].verify_tokens[1] = e->lane[i].token + (ifn_batch_test_wrong_draft ? 7 : 1);
    }
    return 0;
}

int ifn_batch_spec_verify(ifn_batch_executor *e) {
    for (unsigned i = 0; i < IFN_BATCH_WIDTH; i++) {
        int32_t count = e->next[2 * i] == e->lane[i].verify_tokens[1] ? 2 : 1;
        e->spec_result[i].count = ifn_batch_test_bad_verify ? 3 : count;
        e->spec_result[i].position = e->lane[i].position + count;
        e->spec_result[i].anchor = e->next[2 * i + (unsigned)count - 1];
        memcpy(e->spec_result[i].accepted, e->next + 2 * i, (size_t)count * 4);
    }
    return 0;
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

static void ifn_batch_test_fixture_profile(ifn_session *s, ifn_gpu_weights *w,
                                           ifn_mock_gpu_local_mock *m, bool mtp) {
    memset(s, 0, sizeof *s);
    memset(w, 0, sizeof *w);
    ifn_mock_gpu_local_reset(m);
    s->device.backend = ifn_mock_gpu_local_backend(m).device;
    w->config.mode = 2;
    w->config.with_mtp = mtp;
    s->model.dspark.loaded = mtp;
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
    ifn_batch_test_wrong_draft = ifn_batch_test_bad_verify = false;
    ifn_batch_test_forward_error = 0;
    ifn_batch_test_cancel_prefill = false;
    ifn_batch_test_memsets = 0;
    ifn_batch_test_memset_fail = 0;
}

static void ifn_batch_test_fixture(ifn_session *s, ifn_gpu_weights *w, ifn_mock_gpu_local_mock *m) {
    ifn_batch_test_fixture_profile(s, w, m, false);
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

static int ifn_batch_test_plain_emit(void *context, int32_t token) {
    unsigned *count = context;
    (void)token;
    (*count)++;
    ifn_batch_result out;
    ifn_batch_ticket ticket = {1, 0};
    assert(ifn_batch_executor_step(ifn_batch_test_owner) == IFN_BUSY);
    ifn_batch_input input = {IFN_BATCH_PROFILE_MMA_V1, 0, &token, 1, 1, NULL, NULL, NULL};
    assert(ifn_batch_executor_admit(ifn_batch_test_owner, &input, &ticket) == IFN_BUSY);
    assert(ifn_batch_executor_result(ifn_batch_test_owner, ticket, &out) == IFN_BUSY);
    assert(ifn_batch_executor_retire(ifn_batch_test_owner, ticket) == IFN_BUSY);
    return 1;
}

static void ifn_batch_test_incremental(ifn_session *s, ifn_gpu_weights *w) {
    ifn_mock_gpu_local_mock m;
    ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_V1, SIZE_MAX, 0};
    ifn_batch_executor *e = NULL;
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    ifn_batch_test_owner = e;
    int32_t prompt[] = {7, 31};
    unsigned emitted[2];
    ifn_batch_input in[2] = {
        {IFN_BATCH_PROFILE_MMA_V1, 0, prompt, 1, 1, ifn_batch_test_plain_emit, emitted, NULL},
        {IFN_BATCH_PROFILE_MMA_V1, 1, prompt + 1, 1, 4, ifn_batch_test_plain_emit, emitted + 1,
         NULL}};
    ifn_batch_ticket old = {0, 0}, tickets[2];
    ifn_batch_result result, snapshot;
    for (unsigned round = 0; round < 100; round++) {
        emitted[0] = emitted[1] = 0;
        assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_OK);
        assert(tickets[0].generation == round + 1 && tickets[1].generation == round + 1);
        if (round) {
            assert(ifn_batch_executor_result(e, old, &result) == IFN_INVALID_ARGUMENT);
            assert(ifn_batch_executor_retire(e, old) == IFN_INVALID_ARGUMENT);
        }
        assert(ifn_batch_executor_result(e, tickets[0], &snapshot) == IFN_OK);
        assert(snapshot.generation.generated_tokens == 1 && snapshot.generation.last_token == 7);
        memset(&result, 0xa5, sizeof result);
        ifn_batch_result untouched = result;
        assert(ifn_batch_executor_result(e, tickets[1], &result) == IFN_BUSY);
        assert(!memcmp(&result, &untouched, sizeof result));
        assert(ifn_batch_executor_retire(e, tickets[1]) == IFN_BUSY);
        assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_BUSY);
        old = tickets[0];
        assert(ifn_batch_executor_retire(e, tickets[0]) == IFN_OK);
        assert(!e->lane[0].input.tokens && !e->lane[0].input.emit && !e->lane[0].input.context &&
               !e->lane[0].input.control);
        assert(ifn_batch_executor_retire(e, old) == IFN_INVALID_ARGUMENT);
        assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_BUSY);
        for (unsigned step = 0; step < 3; step++)
            assert(ifn_batch_executor_step(e) == IFN_OK);
        assert(ifn_batch_executor_result(e, tickets[1], &result) == IFN_OK);
        assert(result.generation.generated_tokens == 4 && result.generation.last_token == 34);
        unsigned steps = ifn_batch_test_steps;
        assert(ifn_batch_executor_step(e) == IFN_OK && ifn_batch_test_steps == steps);
        assert(ifn_batch_executor_result(e, tickets[1], &untouched) == IFN_OK);
        assert(!memcmp(&result, &untouched, sizeof result));
        assert(ifn_batch_executor_retire(e, tickets[1]) == IFN_OK);
        assert(emitted[0] == 1 && emitted[1] == 4);
        assert(m.calls[ALLOC] == 4 && m.calls[IFN_MOCK_GPU_LOCAL_FREE] == 0);
    }
    /* Tickets never wrap, and rejected begin leaves all borrows/outputs untouched. */
    e->lane[0].generation = UINT64_MAX;
    ifn_batch_ticket unchanged[2] = {{13, 1}, {15, 0}};
    memcpy(tickets, unchanged, sizeof tickets);
    assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_LIMIT);
    assert(!memcmp(tickets, unchanged, sizeof tickets));
    assert(!e->lane[0].occupied && !e->lane[1].occupied);
    assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
    ifn_batch_test_release(s);

    /* Cancellation can retire one lane while its peer keeps making progress. */
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    ifn_batch_test_owner = e;
    ifn_run_control control = {ifn_batch_test_cancelled, NULL, NULL};
    in[0].max_new = 8;
    in[0].control = &control;
    emitted[0] = emitted[1] = 0;
    assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_OK);
    ifn_batch_test_cancel = true;
    assert(ifn_batch_executor_step(e) == IFN_OK);
    assert(ifn_batch_executor_result(e, tickets[0], &result) == IFN_OK);
    assert(result.status == IFN_CANCELLED && result.generation.generated_tokens == 1);
    assert(ifn_batch_executor_retire(e, tickets[0]) == IFN_OK);
    while (ifn_batch_executor_result(e, tickets[1], &result) == IFN_BUSY)
        assert(ifn_batch_executor_step(e) == IFN_OK);
    assert(result.status == IFN_OK && result.generation.generated_tokens == 4);
    assert(ifn_batch_executor_retire(e, tickets[1]) == IFN_OK);
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);

    /* Publication before boundary sync is forbidden, even if a callback finished.
     * Exercise both failure after submitted work and failed device restoration. */
    for (unsigned restore = 0; restore < 2; restore++) {
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        ifn_batch_test_owner = e;
        in[0].control = NULL;
        in[0].max_new = in[1].max_new = 3;
        emitted[0] = emitted[1] = 0;
        assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_OK);
        m.fail_op = restore ? LEAVE : SYNC;
        m.fail_nth = m.calls[m.fail_op] + 1;
        assert(ifn_batch_executor_step(e) == IFN_GPU_ERROR);
        assert(e->poisoned && !e->quiescent && e->lane[0].occupied && e->lane[1].occupied);
        assert(ifn_batch_executor_result(e, tickets[0], &result) == IFN_BUSY);
        assert(ifn_batch_executor_retire(e, tickets[0]) == IFN_BUSY);
        assert(ifn_batch_executor_step(e) == IFN_BUSY);
        m.fail_op = -1;
        assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
        ifn_batch_test_release(s);
    }
    /* An already published terminal result survives a later peer failure. */
    ifn_batch_test_fixture(s, w, &m);
    assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
    assert(ifn_batch_executor_prepare(e) == IFN_OK);
    ifn_batch_test_owner = e;
    in[0].max_new = 1;
    assert(ifn_batch_executor_begin(e, in, 2, tickets) == IFN_OK);
    assert(ifn_batch_executor_result(e, tickets[0], &snapshot) == IFN_OK);
    ifn_batch_test_forward_error = 1;
    assert(ifn_batch_executor_step(e) == IFN_GPU_ERROR);
    assert(ifn_batch_executor_result(e, tickets[0], &result) == IFN_OK);
    assert(!memcmp(&result, &snapshot, sizeof result));
    assert(ifn_batch_executor_retire(e, tickets[0]) == IFN_BUSY);
    assert(ifn_batch_executor_close(&e) == IFN_OK);
    ifn_batch_test_release(s);
}

static void ifn_batch_test_refill(ifn_session *s, ifn_gpu_weights *w) {
    ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_V1, SIZE_MAX, 0};
    int32_t tokens[] = {7, 31};
    for (unsigned slot = 0; slot < IFN_BATCH_WIDTH; slot++) {
        ifn_mock_gpu_local_mock m;
        ifn_batch_executor *e = NULL;
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        ifn_batch_test_owner = e;
        unsigned emitted[2] = {0};
        ifn_batch_input peer = {IFN_BATCH_PROFILE_MMA_V1,  1 - slot,    tokens + 1, 1, 8,
                                ifn_batch_test_plain_emit, emitted + 1, NULL};
        ifn_batch_input input = {IFN_BATCH_PROFILE_MMA_V1,  slot,    tokens, 1, 1,
                                 ifn_batch_test_plain_emit, emitted, NULL};
        ifn_batch_ticket live, ticket = {99, 99}, old = {0, 0};
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_BUSY);
        assert(ticket.generation == 99 && ticket.slot == 99);
        assert(ifn_batch_executor_begin(e, &peer, 1, &live) == IFN_OK);
        ifn_batch_lane saved = e->lane[peer.slot];
        size_t allocs = m.calls[ALLOC];
        for (unsigned round = 0; round < 100; round++) {
            assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_OK);
            assert(!memcmp(&saved, &e->lane[peer.slot], sizeof saved));
            assert(ticket.generation == round + 1 && ticket.slot == slot);
            ifn_batch_result result;
            if (round) {
                assert(ifn_batch_executor_result(e, old, &result) == IFN_INVALID_ARGUMENT);
                assert(ifn_batch_executor_retire(e, old) == IFN_INVALID_ARGUMENT);
            }
            assert(ifn_batch_executor_result(e, ticket, &result) == IFN_OK);
            assert(result.generation.generated_tokens == 1 && result.generation.last_token == 7);
            ifn_batch_ticket rejected = {99, 99};
            assert(ifn_batch_executor_admit(e, &input, &rejected) == IFN_BUSY);
            assert(rejected.generation == 99 && rejected.slot == 99);
            old = ticket;
            assert(ifn_batch_executor_retire(e, ticket) == IFN_OK);
            assert(m.calls[ALLOC] == allocs && !m.calls[IFN_MOCK_GPU_LOCAL_FREE]);
        }
        /* Validation and exhaustion precede acceptance or any GPU activity. */
        unsigned prefills = ifn_batch_test_prefills, clears = ifn_batch_test_memsets;
        ifn_batch_input invalid = input;
        invalid.profile = 0;
        assert(ifn_batch_executor_admit(e, &invalid, &ticket) == IFN_UNSUPPORTED);
        invalid = input;
        invalid.slot = IFN_BATCH_WIDTH;
        assert(ifn_batch_executor_admit(e, &invalid, &ticket) == IFN_INVALID_ARGUMENT);
        invalid = input;
        invalid.max_new = s->config.context_tokens;
        assert(ifn_batch_executor_admit(e, &invalid, &ticket) == IFN_INVALID_ARGUMENT);
        e->lane[slot].generation = UINT64_MAX;
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_LIMIT);
        assert(prefills == ifn_batch_test_prefills && clears == ifn_batch_test_memsets);
        e->lane[slot].generation = 100;
        /* Cancellation during prefill is a terminal occupant, not rollback. */
        ifn_batch_test_cancel_prefill = true;
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_OK);
        ifn_batch_result result;
        assert(ifn_batch_executor_result(e, ticket, &result) == IFN_OK);
        assert(result.status == IFN_CANCELLED && result.generation.generated_tokens == 0);
        assert(ifn_batch_executor_retire(e, ticket) == IFN_OK);
        assert(!memcmp(&saved, &e->lane[peer.slot], sizeof saved));
        ifn_batch_test_cancel_prefill = false;
        /* Refill must not clear session-wide cancellation and revive the peer. */
        atomic_store(&s->cancelled, true);
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_OK);
        assert(atomic_load(&s->cancelled));
        assert(ifn_batch_executor_step(e) == IFN_OK);
        assert(ifn_batch_executor_result(e, live, &result) == IFN_OK);
        assert(result.status == IFN_CANCELLED && result.generation.generated_tokens == 1);
        assert(ifn_batch_executor_retire(e, live) == IFN_OK);
        assert(ifn_batch_executor_retire(e, ticket) == IFN_OK);
        assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
        ifn_batch_test_release(s);
    }
    /* Once accepted, device failures retain the ticket/borrows and poison reuse.
     * A terminal peer's snapshot survives; close remains the recovery path. */
    for (unsigned fault = 0; fault < 4; fault++) {
        ifn_mock_gpu_local_mock m;
        ifn_batch_executor *e = NULL;
        ifn_batch_test_fixture(s, w, &m);
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        ifn_batch_input peer = {IFN_BATCH_PROFILE_MMA_V1, 1, tokens + 1, 1, 1, NULL, NULL, NULL};
        ifn_batch_input input = {IFN_BATCH_PROFILE_MMA_V1, 0, tokens, 1, 3, NULL, NULL, NULL};
        ifn_batch_ticket live, ticket;
        assert(ifn_batch_executor_begin(e, &peer, 1, &live) == IFN_OK);
        ifn_batch_result snapshot, result;
        assert(ifn_batch_executor_result(e, live, &snapshot) == IFN_OK);
        if (fault == 0)
            ifn_batch_test_memset_fail = (int)ifn_batch_test_memsets + 1;
        else {
            m.fail_op = fault == 1 ? IFN_MOCK_GPU_LOCAL_COPY : fault == 2 ? SYNC : LEAVE;
            m.fail_nth = m.calls[m.fail_op] + 1;
        }
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_GPU_ERROR);
        assert(ticket.generation == 1 && ticket.slot == 0);
        assert(e->poisoned && !e->quiescent && e->lane[0].occupied);
        assert(e->lane[0].input.tokens == input.tokens);
        assert(ifn_batch_executor_retire(e, ticket) == IFN_BUSY);
        assert(ifn_batch_executor_admit(e, &input, &ticket) == IFN_BUSY);
        assert(ifn_batch_executor_step(e) == IFN_BUSY);
        assert(ifn_batch_executor_result(e, live, &result) == IFN_OK);
        assert(!memcmp(&result, &snapshot, sizeof result));
        m.fail_op = -1;
        ifn_batch_test_memset_fail = 0;
        assert(ifn_batch_executor_close(&e) == IFN_OK && m.live == 0);
        ifn_batch_test_release(s);
    }
}

static void ifn_batch_test_sliced(ifn_session *s, ifn_gpu_weights *w) {
    int32_t tokens[64];
    for (unsigned i = 0; i < 64; i++)
        tokens[i] = 7;
    ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_V1, SIZE_MAX, 0};
    for (unsigned slot = 0; slot < IFN_BATCH_WIDTH; slot++) {
        for (unsigned mode = 0; mode < 6; mode++) {
            ifn_mock_gpu_local_mock m;
            ifn_batch_executor *e = NULL;
            ifn_batch_test_fixture(s, w, &m);
            assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
            assert(ifn_batch_executor_prepare(e) == IFN_OK);
            ifn_batch_test_owner = e;
            unsigned emitted[2] = {0};
            ifn_batch_input peer = {IFN_BATCH_PROFILE_MMA_V1,  1 - slot,    tokens, 1, 20,
                                    ifn_batch_test_plain_emit, emitted + 1, NULL};
            ifn_batch_input input = {IFN_BATCH_PROFILE_MMA_V1,  slot,    tokens, 64, 1,
                                     ifn_batch_test_plain_emit, emitted, NULL};
            ifn_batch_ticket live, ticket, previous = {0};
            assert(ifn_batch_executor_begin(e, &peer, 1, &live) == IFN_OK);
            ifn_batch_lane saved = e->lane[peer.slot];
            size_t allocations = m.calls[ALLOC];
            unsigned prefills = ifn_batch_test_prefills;
            assert(ifn_batch_executor_enqueue(e, &input, &ticket) == IFN_OK);
            assert(ifn_batch_test_prefills == prefills &&
                   !memcmp(&saved, &e->lane[peer.slot], sizeof saved));
            ifn_batch_result out;
            assert(ifn_batch_executor_result(e, ticket, &out) == IFN_BUSY);
            assert(ifn_batch_executor_retire(e, ticket) == IFN_BUSY);
            assert(ifn_batch_executor_prefill_step(e, previous) == IFN_INVALID_ARGUMENT);
            if (mode == 3 || mode == 5) { /* close pending input without executing it */
                if (mode == 5) {
                    m.fail_op = SYNC;
                    m.fail_nth = m.calls[SYNC] + 1;
                    assert(ifn_batch_executor_close(&e) == IFN_GPU_ERROR && e);
                    m.fail_op = -1;
                }
                assert(ifn_batch_executor_close(&e) == IFN_OK);
                ifn_batch_test_release(s);
                continue;
            }
            assert(ifn_batch_executor_prefill_step(e, ticket) == IFN_OK);
            assert(e->lane[slot].prefilling && e->lane[slot].prefill.offset == 56);
            assert(!emitted[0] && !memcmp(&saved, &e->lane[peer.slot], sizeof saved));
            assert(ifn_batch_executor_step(e) == IFN_OK && emitted[1] == 2);
            assert(ifn_batch_executor_result(e, ticket, &out) == IFN_BUSY);
            if (mode == 1)
                ifn_batch_test_cancel_prefill = true;
            if (mode == 2 || mode == 4) {
                m.fail_op = mode == 2 ? SYNC : LEAVE;
                m.fail_nth = m.calls[m.fail_op] + 1;
                assert(ifn_batch_executor_prefill_step(e, ticket) == IFN_GPU_ERROR);
                assert(e->poisoned && ifn_batch_executor_retire(e, ticket) == IFN_BUSY);
                m.fail_op = -1;
            } else {
                assert(ifn_batch_executor_prefill_step(e, ticket) == IFN_OK);
                assert(ifn_batch_executor_result(e, ticket, &out) == IFN_OK);
                ifn_status expected_status = mode == 1 ? IFN_CANCELLED : IFN_OK;
                assert(out.status == expected_status);
                assert(emitted[0] == (mode == 1 ? 0u : 1u));
                assert(ifn_batch_executor_retire(e, ticket) == IFN_OK);
                assert(ifn_batch_executor_prefill_step(e, ticket) == IFN_INVALID_ARGUMENT);
                assert(ifn_batch_executor_step(e) == IFN_OK && emitted[1] == 3);
            }
            assert(m.calls[ALLOC] == allocations);
            assert(ifn_batch_executor_close(&e) == IFN_OK);
            ifn_batch_test_release(s);
        }
    }
}

static void ifn_batch_test_mtp(void) {
    ifn_session *s = calloc(1, sizeof *s);
    ifn_gpu_weights *w = calloc(1, sizeof *w);
    assert(s && w);
    ifn_mock_gpu_local_mock m;
    ifn_batch_config config = {IFN_BATCH_PROFILE_MMA_MTP1_V1, SIZE_MAX, 0};
    for (unsigned wrong = 0; wrong < 2; wrong++) {
        ifn_batch_test_fixture_profile(s, w, &m, true);
        ifn_batch_test_wrong_draft = wrong != 0;
        ifn_batch_plan plan;
        assert(ifn_batch_executor_describe(s, &plan) == IFN_UNSUPPORTED);
        assert(ifn_batch_executor_describe_profile(s, config.profile, &plan) == IFN_OK);
        assert(plan.additional_device_bytes ==
               plan.history_bytes + plan.activation_bytes + plan.head_bytes +
                   sizeof(((ifn_batch_executor *)0)->attention_positions));
        ifn_batch_executor *e = NULL;
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK && m.live == 5);
        int32_t prompts[2] = {10, 30};
        ifn_batch_input input[2] = {{config.profile, 0, &prompts[0], 1, 6, NULL, NULL, NULL},
                                    {config.profile, 1, &prompts[1], 1, 5, NULL, NULL, NULL}};
        ifn_batch_result out[2];
        assert(ifn_batch_executor_run(e, input, 2, out) == IFN_OK);
        assert(out[0].status == IFN_OK && out[0].generation.generated_tokens == 6 &&
               out[0].generation.last_token == 15);
        assert(out[1].status == IFN_OK && out[1].generation.generated_tokens == 5 &&
               out[1].generation.last_token == 34);
        assert(ifn_batch_test_steps == (wrong ? 5u : 3u));
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && !m.live);
        ifn_batch_test_release(s);
    }
    for (unsigned mode = 0; mode < 4; mode++) {
        ifn_batch_test_fixture_profile(s, w, &m, true);
        ifn_batch_executor *e = NULL;
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        int32_t prompt[2] = {mode == 0 ? 200005 : mode == 1 ? 200004 : 10, 30};
        unsigned emitted = 0;
        ifn_run_control control = {.cancelled = ifn_batch_test_cancelled};
        ifn_batch_input input[2] = {{config.profile, 0, &prompt[0], 1, 10, NULL, NULL, NULL},
                                    {config.profile, 1, &prompt[1], 1, 5, NULL, NULL, NULL}};
        if (mode == 2) {
            input[0].control = &control;
            input[0].emit = ifn_batch_test_emit;
            input[0].context = &emitted;
        }
        ifn_batch_test_owner = e;
        ifn_batch_test_bad_verify = mode == 3;
        ifn_batch_result out[2];
        ifn_status status = ifn_batch_executor_run(e, input, 2, out);
        if (mode == 3)
            assert(status == IFN_GPU_ERROR && e->poisoned && m.live == 5);
        else {
            assert(status == IFN_OK && out[1].generation.generated_tokens == 5);
            if (mode < 2) {
                assert(out[0].generation.finish_reason == IFN_FINISH_EOS);
                assert(out[0].generation.generated_tokens == (mode ? 3u : 2u));
                assert(out[0].generation.last_token == 200006);
            } else
                assert(out[0].status == IFN_CANCELLED && out[0].generation.generated_tokens == 2 &&
                       emitted == 2);
        }
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && !m.live);
        ifn_batch_test_release(s);
    }
    /* Every new allocation fails closed and remains explicitly retireable. */
    for (unsigned fail = 1; fail <= 5; fail++) {
        ifn_batch_test_fixture_profile(s, w, &m, true);
        ifn_batch_executor *e = NULL;
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        m.fail_op = ALLOC;
        m.fail_nth = fail;
        assert(ifn_batch_executor_prepare(e) == IFN_OUT_OF_MEMORY);
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && !m.live);
        ifn_batch_test_release(s);
    }
    for (unsigned fail = 1; fail <= 5; fail++) {
        ifn_batch_test_fixture_profile(s, w, &m, true);
        ifn_batch_executor *e = NULL;
        assert(ifn_batch_executor_create(s, &config, &e) == IFN_OK);
        assert(ifn_batch_executor_prepare(e) == IFN_OK);
        m.fail_op = IFN_MOCK_GPU_LOCAL_FREE;
        m.fail_nth = fail;
        assert(ifn_batch_executor_close(&e) == IFN_GPU_ERROR && e && m.live == 1);
        assert(atomic_flag_test_and_set(&s->busy));
        m.fail_op = -1;
        assert(ifn_batch_executor_close(&e) == IFN_OK && !e && !m.live);
        ifn_batch_test_release(s);
    }
    free(w);
    free(s);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--guards")) {
        printf("{\"retire\":[");
        for (unsigned i = 0; i < 8; i++)
            printf("%s[%u,%u]", i ? "," : "", i,
                   ifn_batch_lane_can_retire((i & 1) != 0, (i & 2) != 0, (i & 4) != 0));
        printf("],\"lookup\":[");
        for (unsigned i = 0; i < 8; i++)
            printf("%s[%u,%u]", i ? "," : "", i,
                   ifn_batch_lane_matches((i & 1) != 0, (i & 2) ? 1 : 2, (i & 4) ? 1 : 0));
        printf("],\"admit\":[");
        for (unsigned i = 0; i < 8; i++)
            printf("%s[%u,%u]", i ? "," : "", i,
                   ifn_batch_lane_can_admit((i & 1) != 0, (i & 2) != 0, (i & 4) != 0));
        puts("]}");
        return 0;
    }
    assert(argc == 1);
    ifn_batch_test_mtp();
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
    ifn_batch_test_incremental(s, w);
    ifn_batch_test_refill(s, w);
    ifn_batch_test_sliced(s, w);
    free(w);
    free(s);
    puts("batch owner: explicit profiles, bounded plan, cancellation, reentry, allocation rollback "
         "and retained retirement passed");
    return 0;
}
