/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include <serving/ifn_serving.h>
#include <pthread.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

enum { IFN_SERVING_QUEUED, IFN_SERVING_DISPATCHED, IFN_SERVING_TERMINAL };

enum { IFN_SERVING_REFILL_CLOSED, IFN_SERVING_REFILL_VACANT }; /* job slot + 2 otherwise */

typedef struct {
    uint64_t sequence;
    uint32_t kind, bytes;
} ifn_serving_chunk;

typedef struct {
    ifn_serving *server;
    bool used, detached, observed, observed_done;
    uint64_t generation, queue_deadline, admitted_at, first_output_at;
    unsigned phase; /* loop only; worker does not change queue membership */
    ifn_serving_envelope envelope;
    unsigned char principal[64];
    unsigned char *ring;
    atomic_uint_fast64_t written, read;
    atomic_uint reason;
    atomic_bool terminal, done;
    pthread_mutex_t gate;
    unsigned late_reason; /* gate: provisional stop lost the native terminal race */
    ifn_status cancel_status;
    ifn_infer_error_v1 cancel_error;
    bool sealed; /* gate: native completion/abandonment cannot be cancelled */
    ifn_infer_request *published, *closing; /* gate / worker-only respectively */
    uint64_t sequence;
    ifn_serving_result result;
} ifn_serving_job;

struct ifn_serving {
    ifn_serving_config config;
    ifn_serving_job *jobs;
    size_t stride;
    uint32_t retained, queued;
    uint64_t generation;
    ifn_serving_metrics metrics; /* serialized loop only */
    atomic_uint active;          /* slot + 1, zero means empty */
    atomic_bool bound, healthy, draining, pending, worker_busy;
    const ifn_infer_api_v1 *api;
    ifn_infer_session *session;
    const ifn_infer_batch_api_v1 *batch_api;
    const ifn_infer_batch_lifecycle_api_v1 *lifecycle_api;
    const ifn_infer_batch_refill_api_v1 *refill_api;
    const ifn_infer_batch_prefill_api_v1 *prefill_api;
    bool prefill_pending[2]; /* worker-owned, distinct from terminal publication */
    unsigned prefill_next;
    atomic_uint_fast64_t prefill_slices[2];
    atomic_uint_fast64_t refill_admissions[2];
    atomic_uint handoff[2];                     /* loop publishes jobs; sole worker claims/closes */
    ifn_infer_batch_ticket_v1 refill_ticket[2]; /* worker-owned provider identities */
    uint64_t refill_started[2];
    atomic_uint cohort_live;
    bool cohort_released[2]; /* worker-owned; never revisit a released job slot */
    unsigned cohort_member[2];
    ifn_infer_batch *batch;                 /* worker only, retained through failed close */
    unsigned cohort_slots[2], cohort_count; /* immutable while active is published */
    bool cohort_terminal, cohort_uncertain; /* worker only */
};

static uint64_t ifn_serving_sum(uint64_t a, uint64_t b) {
    return b > UINT64_MAX - a ? UINT64_MAX : a + b;
}

uint64_t ifn_serving_histogram_bound_ns(unsigned index) {
    static const uint64_t bounds[] = {
        UINT64_C(1000000),    UINT64_C(10000000),    UINT64_C(100000000),    UINT64_C(1000000000),
        UINT64_C(5000000000), UINT64_C(30000000000), UINT64_C(120000000000), UINT64_MAX};
    return index < IFN_SERVING_METRIC_BUCKETS ? bounds[index] : UINT64_MAX;
}

static void ifn_serving_observe(ifn_serving_histogram *h, uint64_t ns) {
    h->count = ifn_serving_sum(h->count, 1);
    h->sum_ns = ifn_serving_sum(h->sum_ns, ns);
    for (unsigned i = 0; i < IFN_SERVING_METRIC_BUCKETS; i++)
        if (ns <= ifn_serving_histogram_bound_ns(i))
            h->buckets[i] = ifn_serving_sum(h->buckets[i], 1);
}

static void ifn_serving_account(ifn_serving *s, const ifn_serving_result *r) {
    ifn_serving_metrics *m = &s->metrics;
    m->retired = ifn_serving_sum(m->retired, 1);
    unsigned outcome = r->reason < IFN_SERVING_OUTCOMES ? r->reason : IFN_SERVING_REASON_PROVIDER;
    m->outcomes[outcome] = ifn_serving_sum(m->outcomes[outcome], 1);
    ifn_serving_observe(&m->queue_wait, r->queue_ns);
    if (r->first_output)
        ifn_serving_observe(&m->first_output, r->first_output_ns);
    if (r->native_called)
        ifn_serving_observe(&m->run, r->run_ns);
    if (r->usage_valid) {
        m->prefix_reused_tokens = ifn_serving_sum(m->prefix_reused_tokens, r->reused_tokens);
        if (r->reused_tokens)
            m->prefix_reuse_requests = ifn_serving_sum(m->prefix_reuse_requests, 1);
        m->input_tokens = ifn_serving_sum(m->input_tokens, r->input_tokens);
        m->generated_tokens = ifn_serving_sum(m->generated_tokens, r->generated_tokens);
        if (r->decode_valid) {
            m->decode_ns = ifn_serving_sum(m->decode_ns, r->decode_ns);
            m->decode_tokens = ifn_serving_sum(m->decode_tokens, r->generated_tokens);
        }
    }
}

ifn_serving_status ifn_serving_metrics_get(const ifn_serving *s, ifn_serving_metrics *out) {
    if (!s || !out)
        return IFN_SERVING_INVALID;
    *out = s->metrics;
    out->prefix_cache_enabled = s->config.prefix_cache;
    out->refill_enabled = s->config.refill;
    out->prefill_slices_enabled = s->config.prefill_slices;
    for (unsigned i = 0; i < 2; i++)
        out->prefill_slices[i] = atomic_load(&s->prefill_slices[i]);
    out->refill_admissions[0] = atomic_load(&s->refill_admissions[0]);
    out->refill_admissions[1] = atomic_load(&s->refill_admissions[1]);
    out->ready = (uint32_t)ifn_serving_ready(s);
    out->active =
        atomic_load(&s->active) ? (s->config.policy ? atomic_load(&s->cohort_live) : 1) : 0;
    out->queued = s->queued;
    out->retained = s->retained;
    out->queue_capacity = s->config.queued;
    out->retained_capacity = s->config.retained;
    return IFN_SERVING_OK;
}

static ifn_serving_job *ifn_serving_lookup(ifn_serving *s, ifn_serving_id id) {
    if (!s || id.slot >= s->config.retained)
        return NULL;
    ifn_serving_job *j = &s->jobs[id.slot];
    return j->used && j->generation == id.generation ? j : NULL;
}

static void ifn_serving_stop(ifn_serving_job *j, unsigned reason) {
    unsigned expected = IFN_SERVING_REASON_NONE;
    atomic_compare_exchange_strong(&j->reason, &expected, reason);
    if (reason == IFN_SERVING_REASON_PROVIDER || reason == IFN_SERVING_REASON_NOTIFY)
        atomic_store(&j->server->healthy, false);
}

static void ifn_serving_wake(ifn_serving *s) {
    if (!atomic_exchange_explicit(&s->pending, true, memory_order_acq_rel) &&
        s->config.notify(s->config.context))
        atomic_store(&s->healthy, false);
}

static void ifn_serving_queued_end(ifn_serving *s, ifn_serving_job *j, unsigned reason) {
    ifn_serving_stop(j, reason);
    s->queued--;
    j->phase = IFN_SERVING_TERMINAL;
    j->result.reason = atomic_load(&j->reason);
    uint64_t now = s->config.now_ns(s->config.context);
    j->result.queue_ns = now >= j->admitted_at ? now - j->admitted_at : 0;
    atomic_store_explicit(&j->terminal, true, memory_order_release);
    atomic_store_explicit(&j->done, true, memory_order_release);
}

static bool ifn_serving_profile_valid(const ifn_serving_config *c) {
    const char *end = memchr(c->execution_profile, 0, sizeof c->execution_profile);
    if (!end || (!c->policy != !c->execution_profile[0]))
        return false;
    for (const char *p = c->execution_profile; p != end; p++)
        if ((*p < 'a' || *p > 'z') && (*p < 'A' || *p > 'Z') && (*p < '0' || *p > '9') &&
            *p != '-' && *p != '_' && *p != '.')
            return false;
    return true;
}

ifn_serving_status ifn_serving_create(const ifn_serving_config *c, ifn_serving **out) {
    if (out)
        *out = NULL;
    if (!out || !c || c->struct_size != sizeof *c || !c->allocator.allocate ||
        !c->allocator.release || !c->now_ns || !c->notify || !c->retained || c->retained > 1024 ||
        !c->queued || c->queued > c->retained || !c->per_principal ||
        c->per_principal > c->retained || c->ring_slots < 2 || c->ring_slots > 1024 ||
        (c->ring_slots & (c->ring_slots - 1)) || !c->event_bytes || c->event_bytes > 65536 ||
        !c->max_envelope_bytes || !c->queue_wait_ns || c->prefix_cache > 1 ||
        c->policy > IFN_SERVING_THROUGHPUT || c->cohort_wait_ns > UINT64_C(100000000) ||
        (!c->policy && c->cohort_wait_ns) || (c->policy && c->prefix_cache) || c->refill > 1 ||
        (c->refill && !c->policy) || c->prefill_slices > 1 || (c->prefill_slices && !c->refill) ||
        !ifn_serving_profile_valid(c))
        return IFN_SERVING_INVALID;
    size_t stride = sizeof(ifn_serving_chunk) + c->event_bytes;
    stride = (stride + alignof(max_align_t) - 1) & ~(alignof(max_align_t) - 1);
    if (stride > SIZE_MAX / c->ring_slots || sizeof(ifn_serving_job) > SIZE_MAX / c->retained)
        return IFN_SERVING_INVALID;
    ifn_serving *s = c->allocator.allocate(c->allocator.context, sizeof *s);
    if (!s)
        return IFN_SERVING_MEMORY;
    memset(s, 0, sizeof *s);
    s->config = *c;
    s->stride = stride;
    atomic_init(&s->active, 0);
    atomic_init(&s->cohort_live, 0);
    atomic_init(&s->prefill_slices[0], 0);
    atomic_init(&s->prefill_slices[1], 0);
    atomic_init(&s->refill_admissions[0], 0);
    atomic_init(&s->refill_admissions[1], 0);
    atomic_init(&s->handoff[0], IFN_SERVING_REFILL_CLOSED);
    atomic_init(&s->handoff[1], IFN_SERVING_REFILL_CLOSED);
    atomic_init(&s->bound, false);
    atomic_init(&s->healthy, false);
    atomic_init(&s->draining, false);
    atomic_init(&s->pending, false);
    atomic_init(&s->worker_busy, false);
    s->jobs = c->allocator.allocate(c->allocator.context, sizeof *s->jobs * c->retained);
    if (!s->jobs) {
        c->allocator.release(c->allocator.context, s);
        return IFN_SERVING_MEMORY;
    }
    memset(s->jobs, 0, sizeof *s->jobs * c->retained);
    for (unsigned i = 0; i < c->retained; i++) {
        if (pthread_mutex_init(&s->jobs[i].gate, NULL)) {
            while (i)
                pthread_mutex_destroy(&s->jobs[--i].gate);
            c->allocator.release(c->allocator.context, s->jobs);
            c->allocator.release(c->allocator.context, s);
            return IFN_SERVING_MEMORY;
        }
    }
    *out = s;
    return IFN_SERVING_OK;
}

ifn_serving_status ifn_serving_destroy(ifn_serving **pointer) {
    if (!pointer)
        return IFN_SERVING_INVALID;
    ifn_serving *s = *pointer;
    if (!s)
        return IFN_SERVING_OK;
    if (atomic_load(&s->bound) || atomic_load(&s->worker_busy) || s->retained ||
        atomic_load(&s->pending))
        return IFN_SERVING_BUSY;
    for (unsigned i = 0; i < s->config.retained; i++)
        pthread_mutex_destroy(&s->jobs[i].gate);
    ifn_infer_allocator a = s->config.allocator;
    a.release(a.context, s->jobs);
    a.release(a.context, s);
    *pointer = NULL;
    return IFN_SERVING_OK;
}

/* A stopping active job (or cohort member) does not make the server unready:
 * new work queues behind it, and dispatch waits for the slot. A cancellation
 * that leaves the session unusable clears healthy, which fails the queue at
 * the next tick. */
int ifn_serving_ready(const ifn_serving *s) {
    return s && atomic_load(&s->bound) && atomic_load(&s->healthy) && !atomic_load(&s->draining);
}

/* A bound worker whose session or notification failed: it never dispatches
 * again, so the process should be replaced. Reads state; changes nothing. */
int ifn_serving_failed(const ifn_serving *s) {
    return s && atomic_load(&s->bound) && !atomic_load(&s->healthy);
}

ifn_serving_status ifn_serving_submit(ifn_serving *s, const ifn_serving_envelope *e,
                                      ifn_serving_id *out) {
    if (out)
        *out = (ifn_serving_id){0};
    if (!s || !e || !out || !e->owner || !e->release || !e->input || !e->request ||
        !e->owned_bytes || e->owned_bytes > s->config.max_envelope_bytes || !e->principal.data ||
        !e->principal.bytes || e->principal.bytes > 64 ||
        e->input->hdr.struct_size < sizeof *e->input ||
        !((e->input->kind == IFN_INPUT_CHAT && e->request->output_kind == IFN_OUTPUT_TEXT) ||
          (e->input->kind == IFN_INPUT_TOKENS &&
           e->request->output_kind == IFN_OUTPUT_RAW_TOKENS)) ||
        e->request->hdr.struct_size < sizeof *e->request ||
        (s->config.prefix_cache && e->request->hdr.struct_size != sizeof *e->request) ||
        !e->request->max_event_bytes || e->request->max_event_bytes > s->config.event_bytes ||
        e->request->cache_scope.bytes || e->request->cache_scope.data)
        return IFN_SERVING_INVALID;
    if (!ifn_serving_ready(s))
        return IFN_SERVING_NOT_READY;
    uint64_t now = s->config.now_ns(s->config.context);
    if (!now || e->deadline_ns <= now || s->config.queue_wait_ns > UINT64_MAX - now ||
        s->generation == UINT64_MAX)
        return IFN_SERVING_INVALID;
    unsigned principal = 0, slot = s->config.retained;
    for (unsigned i = 0; i < s->config.retained; i++) {
        ifn_serving_job *j = &s->jobs[i];
        if (!j->used) {
            if (slot == s->config.retained)
                slot = i;
            continue;
        }
        principal += j->envelope.principal.bytes == e->principal.bytes &&
                     !memcmp(j->principal, e->principal.data, (size_t)e->principal.bytes);
    }
    if (principal >= s->config.per_principal)
        return IFN_SERVING_PRINCIPAL_FULL;
    if (slot == s->config.retained || s->queued >= s->config.queued)
        return IFN_SERVING_GLOBAL_FULL;
    unsigned char *ring =
        s->config.allocator.allocate(s->config.allocator.context, s->stride * s->config.ring_slots);
    if (!ring)
        return IFN_SERVING_MEMORY;
    ifn_serving_job *j = &s->jobs[slot];
    j->server = s;
    j->used = true;
    j->detached = j->observed = j->observed_done = false;
    j->sealed = false;
    j->late_reason = 0;
    j->cancel_status = IFN_OK;
    IFN_INFER_INIT(j->cancel_error);
    j->admitted_at = now;
    j->first_output_at = 0;
    j->generation = ++s->generation;
    j->phase = IFN_SERVING_QUEUED;
    j->queue_deadline = now + s->config.queue_wait_ns;
    if (j->queue_deadline > e->deadline_ns)
        j->queue_deadline = e->deadline_ns;
    j->envelope = *e;
    memcpy(j->principal, e->principal.data, (size_t)e->principal.bytes);
    j->envelope.principal.data = j->principal;
    j->ring = ring;
    j->sequence = 0;
    j->published = j->closing = NULL;
    memset(&j->result, 0, sizeof j->result);
    atomic_init(&j->written, 0);
    atomic_init(&j->read, 0);
    atomic_init(&j->reason, IFN_SERVING_REASON_NONE);
    atomic_init(&j->terminal, false);
    atomic_init(&j->done, false);
    s->retained++;
    s->queued++;
    s->metrics.admitted = ifn_serving_sum(s->metrics.admitted, 1);
    *out = (ifn_serving_id){slot, j->generation};
    return IFN_SERVING_OK;
}

ifn_serving_status ifn_serving_cancel(ifn_serving *s, ifn_serving_id id, uint32_t reason,
                                      uint32_t *disposition, ifn_infer_error_v1 *error) {
    if (disposition)
        *disposition = 0;
    if (error && (error->hdr.struct_size < sizeof *error ||
                  error->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES))
        return IFN_SERVING_INVALID;
    if (reason == IFN_SERVING_REASON_NONE || reason > IFN_SERVING_REASON_NOTIFY)
        return IFN_SERVING_INVALID;
    ifn_serving_job *j = ifn_serving_lookup(s, id);
    if (!j)
        return IFN_SERVING_STALE;
    if (atomic_load_explicit(&j->terminal, memory_order_acquire))
        return IFN_SERVING_TOO_LATE;
    if (j->phase == IFN_SERVING_QUEUED) {
        ifn_serving_queued_end(s, j, reason);
        return IFN_SERVING_OK;
    }
    ifn_status status = IFN_OK;
    uint32_t native = 0;
    pthread_mutex_lock(&j->gate);
    if (j->sealed) {
        pthread_mutex_unlock(&j->gate);
        return IFN_SERVING_TOO_LATE;
    }
    unsigned prior = atomic_load(&j->reason);
    ifn_serving_stop(j, reason);
    if (j->published) {
        ifn_infer_error_v1 local;
        IFN_INFER_INIT(local);
        status = s->api->request_cancel(j->published, &native, &local);
        if (status == IFN_OK && native != IFN_CANCEL_ACCEPTED &&
            native != IFN_CANCEL_ALREADY_REQUESTED && native != IFN_CANCEL_TOO_LATE) {
            status = IFN_INVALID_ARGUMENT;
            local.status = status;
        }
        if (error)
            *error = local;
        if (status != IFN_OK) {
            j->cancel_status = status;
            j->cancel_error = local;
        }
        /* A callback may have observed the stop flag before native cancellation
         * returns TOO_LATE. Keep that cause if the native run was cancelled;
         * only a successful native terminal discards the provisional reason. */
        if (status == IFN_OK && native == IFN_CANCEL_TOO_LATE && !prior)
            j->late_reason = reason;
    }
    pthread_mutex_unlock(&j->gate);
    if (disposition)
        *disposition = native;
    if (status != IFN_OK) {
        atomic_store(&s->healthy, false);
        return IFN_SERVING_PROVIDER_ERROR;
    }
    return native == IFN_CANCEL_TOO_LATE ? IFN_SERVING_TOO_LATE : IFN_SERVING_OK;
}

void ifn_serving_tick(ifn_serving *s) {
    if (!s)
        return;
    uint64_t now = s->config.now_ns(s->config.context);
    for (unsigned i = 0; i < s->config.retained; i++) {
        ifn_serving_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        unsigned reason =
            atomic_load(&s->draining)   ? IFN_SERVING_REASON_SHUTDOWN
            : !atomic_load(&s->healthy) ? IFN_SERVING_REASON_PROVIDER
            : now >= (j->phase == IFN_SERVING_QUEUED ? j->queue_deadline : j->envelope.deadline_ns)
                ? IFN_SERVING_REASON_DEADLINE
                : IFN_SERVING_REASON_NONE;
        if (reason)
            (void)ifn_serving_cancel(s, (ifn_serving_id){i, j->generation}, reason, NULL, NULL);
    }
}

void ifn_serving_shutdown(ifn_serving *s) {
    if (!s)
        return;
    atomic_store(&s->draining, true);
    ifn_serving_tick(s);
}

ifn_serving_status ifn_serving_dispatch(ifn_serving *s, ifn_serving_id *out) {
    if (!s || !out)
        return IFN_SERVING_INVALID;
    *out = (ifn_serving_id){0};
    ifn_serving_tick(s);
    if (!ifn_serving_ready(s))
        return IFN_SERVING_NOT_READY;
    bool active = atomic_load(&s->active) != 0;
    if ((active && !s->config.refill) || (!active && atomic_load(&s->worker_busy)))
        return IFN_SERVING_BUSY;
    ifn_serving_job *next = NULL;
    unsigned slot = 0;
    for (unsigned i = 0; i < s->config.retained; i++) {
        ifn_serving_job *j = &s->jobs[i];
        if (j->used && j->phase == IFN_SERVING_QUEUED &&
            (!next || j->generation < next->generation)) {
            next = j;
            slot = i;
        }
    }
    if (!next)
        return IFN_SERVING_EMPTY;
    if (active) {
        /* The worker may close a vacancy concurrently. Publish phase/counts
         * before the handoff; failed CAS leaves the loop owning queued work. */
        for (unsigned lane = 0; lane < 2; lane++) {
            if (atomic_load(&s->handoff[lane]) != IFN_SERVING_REFILL_VACANT)
                continue;
            next->phase = IFN_SERVING_DISPATCHED;
            s->queued--;
            atomic_fetch_add(&s->cohort_live, 1);
            unsigned expected = IFN_SERVING_REFILL_VACANT;
            if (atomic_compare_exchange_strong_explicit(&s->handoff[lane], &expected, slot + 2,
                                                        memory_order_release,
                                                        memory_order_relaxed)) {
                *out = (ifn_serving_id){slot, next->generation};
                return IFN_SERVING_OK;
            }
            atomic_fetch_sub(&s->cohort_live, 1);
            next->phase = IFN_SERVING_QUEUED;
            s->queued++;
        }
        return IFN_SERVING_BUSY;
    }
    if (s->config.policy) {
        ifn_serving_job *second = NULL;
        unsigned second_slot = 0;
        for (unsigned i = 0; i < s->config.retained; i++) {
            ifn_serving_job *candidate = &s->jobs[i];
            if (candidate != next && candidate->used && candidate->phase == IFN_SERVING_QUEUED &&
                (!second || candidate->generation < second->generation)) {
                second = candidate;
                second_slot = i;
            }
        }
        uint64_t now = s->config.now_ns(s->config.context);
        if (now >= next->queue_deadline) {
            ifn_serving_queued_end(s, next, IFN_SERVING_REASON_DEADLINE);
            return IFN_SERVING_EMPTY;
        }
        if (second && now >= second->queue_deadline) {
            ifn_serving_queued_end(s, second, IFN_SERVING_REASON_DEADLINE);
            second = NULL;
        }
        if (!second && now >= next->admitted_at &&
            now - next->admitted_at < s->config.cohort_wait_ns &&
            next->queue_deadline - now > s->config.cohort_wait_ns - (now - next->admitted_at))
            return IFN_SERVING_EMPTY;
        s->cohort_slots[0] = slot;
        s->cohort_count = second ? 2 : 1;
        s->cohort_terminal = s->cohort_uncertain = false;
        s->cohort_released[0] = s->cohort_released[1] = false;
        s->cohort_member[0] = s->cohort_member[1] = UINT32_MAX;
        atomic_store(&s->handoff[0], IFN_SERVING_REFILL_CLOSED);
        atomic_store(&s->handoff[1], IFN_SERVING_REFILL_CLOSED);
        atomic_store(&s->cohort_live, s->cohort_count);
        if (second) {
            s->cohort_slots[1] = second_slot;
            second->phase = IFN_SERVING_DISPATCHED;
            s->queued--;
        }
    }
    next->phase = IFN_SERVING_DISPATCHED;
    s->queued--;
    *out = (ifn_serving_id){slot, next->generation};
    atomic_store_explicit(&s->active, slot + 1, memory_order_release);
    return IFN_SERVING_OK;
}

static uint32_t IFN_INFER_CALL ifn_serving_emit(void *context, const ifn_infer_event_v1 *e) {
    ifn_serving_job *j = context;
    ifn_serving *s = j->server;
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (atomic_load(&j->reason))
        return IFN_CALLBACK_CANCEL;
    if (!e || e->hdr.struct_size < sizeof *e || e->sequence != j->sequence) {
        ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
        return IFN_CALLBACK_CANCEL;
    }
    bool raw = j->envelope.request->output_kind == IFN_OUTPUT_RAW_TOKENS;
    size_t bytes = 0;
    const void *data = NULL;
    if (e) {
        if (raw && e->kind == IFN_EVENT_TOKENS && e->tokens && e->token_count &&
            e->token_count <= s->config.event_bytes / sizeof(int32_t) && !e->text.bytes &&
            !e->text.data) {
            bytes = (size_t)e->token_count * sizeof(int32_t);
            data = e->tokens;
        } else if (!raw && (e->kind == IFN_EVENT_CONTENT || e->kind == IFN_EVENT_REASONING) &&
                   e->text.data && e->text.bytes && e->text.bytes <= s->config.event_bytes &&
                   !e->tokens && !e->token_count) {
            bytes = (size_t)e->text.bytes;
            data = e->text.data;
        }
    }
    if (!data || !bytes || bytes > j->envelope.request->max_event_bytes) {
        ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
        return IFN_CALLBACK_CANCEL;
    }
    uint64_t written = atomic_load_explicit(&j->written, memory_order_relaxed);
    uint64_t read = atomic_load_explicit(&j->read, memory_order_acquire);
    if (written == UINT64_MAX || written - read >= s->config.ring_slots) {
        ifn_serving_stop(j, IFN_SERVING_REASON_BACKPRESSURE);
        return IFN_CALLBACK_CANCEL;
    }
    ifn_serving_chunk *chunk =
        (void *)(j->ring + (written & (s->config.ring_slots - 1)) * s->stride);
    chunk->sequence = e->sequence;
    chunk->kind = e->kind;
    chunk->bytes = (uint32_t)bytes;
    memcpy(chunk + 1, data, bytes);
    j->sequence++;
    if (!j->first_output_at)
        j->first_output_at = s->config.now_ns(s->config.context);
    atomic_store_explicit(&j->written, written + 1, memory_order_release);
    ifn_serving_wake(s);
    if (!atomic_load(&s->healthy)) {
        ifn_serving_stop(j, IFN_SERVING_REASON_NOTIFY);
        return IFN_CALLBACK_CANCEL;
    }
    return IFN_CALLBACK_CONTINUE;
}

ifn_serving_status ifn_serving_worker_bind(ifn_serving *s, const ifn_infer_api_v1 *api,
                                           ifn_infer_model *model, ifn_infer_session *session) {
    if (!s || !api || !model || !session ||
        api->struct_size < offsetof(ifn_infer_api_v1, request_close) + sizeof api->request_close ||
        api->abi_major != 1 || api->abi_minor < 1 || !api->backend_info || !api->model_info ||
        !api->session_info || !api->request_create || !api->request_run || !api->request_result ||
        !api->request_cancel || !api->request_close)
        return IFN_SERVING_INVALID;
    if (atomic_load(&s->bound) || atomic_load(&s->draining))
        return IFN_SERVING_BUSY;
    ifn_infer_backend_info_v1 b;
    ifn_infer_model_info_v1 m;
    ifn_infer_session_info_v1 v;
    IFN_INFER_INIT(b);
    IFN_INFER_INIT(m);
    IFN_INFER_INIT(v);
    if (api->backend_info(&b, NULL) || api->model_info(model, &m, NULL) ||
        api->session_info(session, &v, NULL) || !b.max_active_runs || !b.max_prepared_sessions ||
        m.state != IFN_HANDLE_READY || !(m.enabled_features & IFN_INFER_CAP_TEXT_CHAT) ||
        !(v.enabled_features & IFN_INFER_CAP_TEXT_CHAT) || v.state != IFN_HANDLE_READY ||
        !v.max_active_runs)
        return IFN_SERVING_PROVIDER_ERROR;
    if (s->config.prefix_cache && (!(b.compiled_features & IFN_INFER_CAP_PREFIX_CACHE) ||
                                   !(m.supported_features & IFN_INFER_CAP_PREFIX_CACHE)))
        return IFN_SERVING_PROVIDER_ERROR;
    if (s->config.policy) {
        const void *raw = NULL;
        ifn_infer_batch_capabilities_v1 caps;
        IFN_INFER_INIT(caps);
        if (api->struct_size <
                offsetof(ifn_infer_api_v1, query_extension) + sizeof api->query_extension ||
            !api->query_extension || api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &raw, NULL) ||
            !raw)
            return IFN_SERVING_PROVIDER_ERROR;
        const ifn_infer_batch_api_v1 *batch = raw;
        if (batch->struct_size < sizeof *batch || batch->version != 1 || !batch->capabilities ||
            !batch->defaults || !batch->create || !batch->prepare || !batch->run || !batch->close ||
            batch->capabilities(session, &caps, NULL) || caps.min_members != 1 ||
            caps.max_members != 2 || caps.physical_width != 2 || !caps.max_active_runs ||
            !caps.context_tokens ||
            caps.execution_profile.bytes != strlen(s->config.execution_profile) ||
            !caps.execution_profile.data ||
            memcmp(caps.execution_profile.data, s->config.execution_profile,
                   caps.execution_profile.bytes))
            return IFN_SERVING_PROVIDER_ERROR;
        s->batch_api = batch;
    }
    /* Fixed membership and refill have mutually exclusive lifecycle tables. */
    if (s->config.policy && !s->config.refill) {
        const void *raw = NULL;
        if (api->query_extension(IFN_INFER_EXT_BATCH_LIFECYCLE_API, 1, &raw, NULL) || !raw)
            return IFN_SERVING_PROVIDER_ERROR;
        const ifn_infer_batch_lifecycle_api_v1 *life = raw;
        if (life->struct_size < sizeof *life || life->version != 1 || !life->begin || !life->step ||
            !life->retire)
            return IFN_SERVING_PROVIDER_ERROR;
        s->lifecycle_api = life;
    }
    if (s->config.refill && !s->config.prefill_slices) {
        const void *raw = NULL;
        if (api->query_extension(IFN_INFER_EXT_BATCH_REFILL_API, 1, &raw, NULL) || !raw)
            return IFN_SERVING_PROVIDER_ERROR;
        s->refill_api = raw;
        if (s->refill_api->struct_size < sizeof *s->refill_api || s->refill_api->version != 1 ||
            !s->refill_api->begin || !s->refill_api->step || !s->refill_api->admit ||
            !s->refill_api->retire)
            return IFN_SERVING_PROVIDER_ERROR;
    }
    if (s->config.prefill_slices) {
        const void *raw = NULL;
        if (api->query_extension(IFN_INFER_EXT_BATCH_PREFILL_API, 1, &raw, NULL) || !raw)
            return IFN_SERVING_PROVIDER_ERROR;
        s->prefill_api = raw;
        if (s->prefill_api->struct_size < sizeof *s->prefill_api || s->prefill_api->version != 1 ||
            !s->prefill_api->begin || !s->prefill_api->step || !s->prefill_api->enqueue ||
            !s->prefill_api->prefill || !s->prefill_api->retire)
            return IFN_SERVING_PROVIDER_ERROR;
    }
    s->api = api;
    s->session = session;
    atomic_store(&s->healthy, true);
    atomic_store_explicit(&s->bound, true, memory_order_release);
    return IFN_SERVING_OK;
}

static void ifn_serving_worker_finish(ifn_serving *s, ifn_serving_job *j) {
    atomic_store(&s->active, 0);
    atomic_store_explicit(&j->done, true, memory_order_release); /* last job access */
    atomic_store(&s->worker_busy, false);
    ifn_serving_wake(s);
}

/* Called by the sole worker with worker_busy set. Membership belongs to dispatch,
 * never to provider callbacks. No loop-owned job storage is reclaimed until done. */
/* Successful member retirement is the final worker access to that job. The
 * serialized loop may immediately reclaim/reuse its slot with a new generation.
 * Cohort masks belong to the worker and outlive those recycled job records. */
static void ifn_serving_cohort_release(ifn_serving *s, unsigned index) {
    ifn_serving_job *j = &s->jobs[s->cohort_slots[index]];
    s->cohort_released[index] = true;
    atomic_fetch_sub(&s->cohort_live, 1);
    atomic_store_explicit(&j->done, true, memory_order_release); /* last job access */
    ifn_serving_wake(s);
}

static void ifn_serving_cohort_seal(ifn_serving *s, ifn_serving_job *j) {
    ifn_serving_result *r = &j->result;
    if (j->first_output_at) {
        r->first_output = 1;
        r->first_output_ns =
            j->first_output_at >= j->admitted_at ? j->first_output_at - j->admitted_at : 0;
    }
    pthread_mutex_lock(&j->gate);
    j->published = NULL;
    j->sealed = true;
    if (j->late_reason && r->native_status == IFN_OK && atomic_load(&s->healthy)) {
        unsigned expected = j->late_reason;
        atomic_compare_exchange_strong(&j->reason, &expected, IFN_SERVING_REASON_NONE);
    }
    r->cancel_status = j->cancel_status;
    r->cancel_error = j->cancel_error;
    pthread_mutex_unlock(&j->gate);
}

static void ifn_serving_cohort_publish(ifn_serving_job *j) {
    j->result.reason = atomic_load(&j->reason);
    atomic_store_explicit(&j->terminal, true, memory_order_release);
}

static void ifn_serving_cohort_capture(ifn_serving *s, ifn_serving_job *j,
                                       const ifn_infer_result_v1 *native, uint64_t started) {
    ifn_serving_result *r = &j->result;
    uint64_t ended = s->config.now_ns(s->config.context);
    r->run_ns = ended >= started ? ended - started : 0;
    r->native_status = native->status;
    r->native_finish = native->finish_reason;
    r->input_tokens = native->input_tokens;
    r->generated_tokens = native->generated_tokens;
    r->usage_valid =
        !native->prefix_reused_tokens &&
        native->generated_tokens <= j->envelope.request->max_output_tokens &&
        ((native->status == IFN_CANCELLED && native->finish_reason == IFN_FINISH_CANCELLED_V1) ||
         (native->status == IFN_OK && native->finish_reason >= IFN_FINISH_EOS_V1 &&
          native->finish_reason <= IFN_FINISH_CALLBACK_V1));
    /* Elapsed begin-to-terminal time is not isolated GPU decode time. */
}

/* Query/publish only unretired slots. The public provider seals results before
 * successful retirement; the gate excludes concurrent cancellation during close. */
static bool ifn_serving_cohort_collect(ifn_serving *s, uint64_t started, unsigned *remaining) {
    *remaining = 0;
    for (unsigned i = 0; i < s->cohort_count; i++) {
        if (s->cohort_released[i])
            continue;
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        ifn_serving_result *r = &j->result;
        ifn_infer_result_v1 native;
        IFN_INFER_INIT(native);
        ifn_status got = s->api->request_result(j->closing, &native, &r->error);
        if (got == IFN_INFER_NOT_READY) {
            (*remaining)++;
            continue;
        }
        if (got) {
            r->native_status = got;
            return false;
        }
        ifn_serving_cohort_capture(s, j, &native,
                                   s->config.refill ? s->refill_started[i] : started);
        ifn_serving_cohort_seal(s, j);
        if (!r->usage_valid || r->cancel_status ||
            (r->native_status == IFN_CANCELLED && !atomic_load(&j->reason)) ||
            !atomic_load(&s->healthy))
            return false;
        ifn_infer_error_v1 error;
        IFN_INFER_INIT(error);
        ifn_status retired =
            s->config.refill ? (s->config.prefill_slices
                                    ? s->prefill_api->retire(s->batch, s->refill_ticket[i], &error)
                                    : s->refill_api->retire(s->batch, s->refill_ticket[i], &error))
                             : s->lifecycle_api->retire(s->batch, s->cohort_member[i], &error);
        if (retired) {
            r->close_status = retired;
            r->cleanup_error = error;
            return false;
        }
        r->close_status = s->api->request_close(&j->closing, &r->cleanup_error);
        if (r->close_status || j->closing) {
            if (r->close_status && !j->closing)
                s->cohort_uncertain = true;
            return false;
        }
        ifn_serving_cohort_publish(j);
        ifn_serving_cohort_release(s, i);
    }
    return true;
}

static ifn_serving_status ifn_serving_cohort_cleanup(ifn_serving *s, ifn_infer_error_v1 *error) {
    if (s->cohort_uncertain)
        return IFN_SERVING_PROVIDER_ERROR;
    if (s->batch) {
        ifn_status rc = s->batch_api->close(&s->batch, error);
        if (rc || s->batch) {
            if (rc && !s->batch)
                s->cohort_uncertain = true; /* provider violated retained-close contract */
            return IFN_SERVING_PROVIDER_ERROR;
        }
    }
    bool failed = false;
    for (unsigned i = 0; i < s->cohort_count; i++) {
        if (s->cohort_released[i])
            continue;
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        if (j->closing) {
            ifn_status rc = s->api->request_close(&j->closing, error);
            if (rc || j->closing) {
                failed = true;
                if (rc && !j->closing)
                    s->cohort_uncertain = true;
            }
        }
    }
    return failed ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK;
}

static void ifn_serving_cohort_finish(ifn_serving *s) {
    for (unsigned i = 0; i < s->cohort_count; i++) {
        if (s->cohort_released[i])
            continue;
        ifn_serving_cohort_release(s, i);
    }
    atomic_store(&s->active, 0);
    atomic_store(&s->worker_busy, false);
    ifn_serving_wake(s);
}

static void ifn_serving_cohort_prepare_job(ifn_serving *s, ifn_serving_job *j, bool *fatal) {
    ifn_serving_result *r = &j->result;
    if (s->config.refill && atomic_load(&s->draining))
        ifn_serving_stop(j, IFN_SERVING_REASON_SHUTDOWN);
    if (s->config.refill && s->config.now_ns(s->config.context) >= j->queue_deadline)
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    uint64_t now = s->config.now_ns(s->config.context);
    r->queue_ns = now >= j->admitted_at ? now - j->admitted_at : 0;
    IFN_INFER_INIT(r->error);
    IFN_INFER_INIT(r->cleanup_error);
    if (now >= j->envelope.deadline_ns)
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (!atomic_load(&j->reason) && j->envelope.prepare)
        r->native_status = j->envelope.prepare(j->envelope.owner, &r->error);
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns ||
        (s->config.refill && s->config.now_ns(s->config.context) >= j->queue_deadline))
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (!atomic_load(&j->reason) && !r->native_status)
        r->native_status = s->api->request_create(s->session, j->envelope.input,
                                                  j->envelope.request, &j->closing, &r->error);
    if (r->native_status || (!atomic_load(&j->reason) && !j->closing)) {
        bool rejected =
            !j->closing && !r->error.flags &&
            (r->native_status == IFN_INVALID_ARGUMENT || r->native_status == IFN_UNSUPPORTED ||
             r->native_status == IFN_LIMIT || r->native_status == IFN_OUT_OF_MEMORY ||
             r->native_status == IFN_INFER_CONTEXT_LIMIT);
        ifn_serving_stop(j, rejected ? IFN_SERVING_REASON_REJECTED : IFN_SERVING_REASON_PROVIDER);
        if (!rejected) {
            *fatal = true;
            if (!r->native_status)
                r->native_status = IFN_INVALID_ARGUMENT;
        }
        return;
    }
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns ||
        (s->config.refill && s->config.now_ns(s->config.context) >= j->queue_deadline))
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (j->closing) {
        pthread_mutex_lock(&j->gate);
        j->published = j->closing;
        /* Cancellation may have arrived between create and publication. */
        if (atomic_load(&j->reason)) {
            uint32_t disposition = 0;
            j->cancel_status = s->api->request_cancel(j->published, &disposition, &j->cancel_error);
            if (!j->cancel_status && disposition != IFN_CANCEL_ACCEPTED &&
                disposition != IFN_CANCEL_ALREADY_REQUESTED && disposition != IFN_CANCEL_TOO_LATE) {
                j->cancel_status = IFN_INVALID_ARGUMENT;
                j->cancel_error.status = IFN_INVALID_ARGUMENT;
            }
            if (j->cancel_status) {
                *fatal = true;
                atomic_store(&s->healthy, false);
            }
        }
        pthread_mutex_unlock(&j->gate);
    }
}

static ifn_serving_status ifn_serving_cohort_end(ifn_serving *s, bool ran, bool fatal,
                                                 ifn_status cohort_status, uint64_t started) {
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    /* Every remaining job is retained through shared cleanup. Already released
     * entries may contain new admissions and MUST NOT be dereferenced again. */
    for (unsigned i = 0; i < s->cohort_count; i++) {
        if (s->cohort_released[i])
            continue;
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        if (ran && j->closing) {
            ifn_infer_result_v1 native;
            IFN_INFER_INIT(native);
            if (!s->api->request_result(j->closing, &native, NULL))
                ifn_serving_cohort_capture(s, j, &native,
                                           s->config.refill ? s->refill_started[i] : started);
        }
        if (fatal) {
            ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
            if (!j->result.native_status)
                j->result.native_status = cohort_status ? cohort_status : IFN_INVALID_ARGUMENT;
            j->result.usage_valid = 0;
        }
        ifn_serving_cohort_seal(s, j);
    }
    bool pending = ifn_serving_cohort_cleanup(s, &error) != IFN_SERVING_OK;
    if (fatal || pending)
        atomic_store(&s->healthy, false);
    for (unsigned i = 0; i < s->cohort_count; i++) {
        if (s->cohort_released[i])
            continue;
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        if (pending) {
            if (!j->result.close_status) {
                j->result.close_status = error.status ? error.status : IFN_GPU_ERROR;
                j->result.cleanup_error = error;
            }
        }
        if (fatal || pending)
            ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
        ifn_serving_cohort_publish(j);
    }
    s->cohort_terminal = true;
    if (pending) {
        atomic_store(&s->worker_busy, false);
        ifn_serving_wake(s);
        return IFN_SERVING_PROVIDER_ERROR;
    }
    ifn_serving_cohort_finish(s);
    return fatal ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK;
}

static ifn_serving_status ifn_serving_cohort_step(ifn_serving *s) {
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    if (s->cohort_terminal) {
        if (ifn_serving_cohort_cleanup(s, &error) != IFN_SERVING_OK) {
            atomic_store(&s->worker_busy, false);
            return IFN_SERVING_PROVIDER_ERROR;
        }
        ifn_serving_cohort_finish(s);
        return IFN_SERVING_OK;
    }
    ifn_infer_batch_member_v1 members[2];
    unsigned count = 0;
    bool fatal = false;
    for (unsigned i = 0; i < s->cohort_count; i++) {
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        ifn_serving_cohort_prepare_job(s, j, &fatal);
        if (j->closing && !j->result.native_status) {
            s->cohort_member[i] = count;
            IFN_INFER_INIT(members[count]);
            members[count].request = j->closing;
            members[count].emit = ifn_serving_emit;
            members[count].context = j;
            count++;
        }
    }
    /* Rejected/pre-cancelled jobs have no provider borrow. They may retire now,
     * even if their peer will spend a long time in prefill. */
    for (unsigned i = 0; i < s->cohort_count; i++) {
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        if (!j->closing && !fatal) {
            ifn_serving_cohort_seal(s, j);
            ifn_serving_cohort_publish(j);
            ifn_serving_cohort_release(s, i);
        }
    }
    ifn_status cohort_status = IFN_OK;
    uint64_t started = s->config.now_ns(s->config.context);
    bool ran = false;
    if (count && !fatal) {
        ifn_infer_batch_config_v1 config;
        IFN_INFER_INIT(config);
        cohort_status = s->batch_api->defaults(&config, &error);
        if (!cohort_status)
            cohort_status = s->batch_api->create(
                s->session, &config, (ifn_infer_array){members, count, sizeof members[0], 0},
                &s->batch, &error);
        if (!cohort_status && !s->batch)
            cohort_status = IFN_INVALID_ARGUMENT;
        if (!cohort_status)
            cohort_status = s->batch_api->prepare(s->batch, &error);
        if (!cohort_status) {
            ran = true;
            for (unsigned i = 0; i < s->cohort_count; i++)
                if (!s->cohort_released[i])
                    s->jobs[s->cohort_slots[i]].result.native_called = 1;
            cohort_status = s->lifecycle_api->begin(s->batch, &error);
        }
        while (!cohort_status) {
            unsigned remaining;
            if (!ifn_serving_cohort_collect(s, started, &remaining)) {
                cohort_status = IFN_INVALID_ARGUMENT;
                break;
            }
            if (!remaining)
                break;
            cohort_status = s->lifecycle_api->step(s->batch, &error);
        }
        fatal = cohort_status != IFN_OK;
    }
    return ifn_serving_cohort_end(s, ran, fatal, cohort_status, started);
}

/* Each handoff linearizes either loop publication or worker closure. No worker
 * scans queue state; only the acquired job records belong to this execution. */
static unsigned ifn_serving_refill_claim(ifn_serving *s, bool closing, unsigned order[2]) {
    unsigned count = 0;
    for (unsigned lane = 0; lane < 2; lane++) {
        if (!s->cohort_released[lane])
            continue;
        unsigned value = closing ? atomic_exchange(&s->handoff[lane], IFN_SERVING_REFILL_CLOSED)
                                 : atomic_load_explicit(&s->handoff[lane], memory_order_acquire);
        if (value < 2)
            continue;
        if (!closing)
            value = atomic_exchange(&s->handoff[lane], IFN_SERVING_REFILL_CLOSED);
        s->cohort_slots[lane] = value - 2;
        s->cohort_released[lane] = false;
        s->refill_started[lane] = 0;
        order[count++] = lane;
    }
    if (count == 2 && s->jobs[s->cohort_slots[order[0]]].generation >
                          s->jobs[s->cohort_slots[order[1]]].generation) {
        unsigned swap = order[0];
        order[0] = order[1];
        order[1] = swap;
    }
    return count;
}

static void ifn_serving_refill_offer(ifn_serving *s) {
    for (unsigned lane = 0; lane < 2; lane++) {
        if (!s->cohort_released[lane])
            continue;
        unsigned expected = IFN_SERVING_REFILL_CLOSED;
        if (atomic_compare_exchange_strong(&s->handoff[lane], &expected, IFN_SERVING_REFILL_VACANT))
            ifn_serving_wake(s);
    }
}

static ifn_status ifn_serving_refill_admit(ifn_serving *s, unsigned lane, bool *fatal,
                                           ifn_infer_error_v1 *error) {
    ifn_serving_job *j = &s->jobs[s->cohort_slots[lane]];
    ifn_serving_cohort_prepare_job(s, j, fatal);
    if (*fatal)
        return IFN_INVALID_ARGUMENT;
    if (!j->closing) {
        ifn_serving_cohort_seal(s, j);
        ifn_serving_cohort_publish(j);
        ifn_serving_cohort_release(s, lane);
        return IFN_OK;
    }
    ifn_infer_batch_member_v1 member;
    IFN_INFER_INIT(member);
    member.request = j->closing;
    member.emit = ifn_serving_emit;
    member.context = j;
    s->refill_started[lane] = s->config.now_ns(s->config.context);
    j->result.native_called = 1;
    /* On error, the request may already be attached. Retain all live records and
     * close the owner; never retry the input or infer release from a zero ticket. */
    uint64_t previous = s->refill_ticket[lane].generation;
    memset(&s->refill_ticket[lane], 0, sizeof s->refill_ticket[lane]);
    ifn_status status =
        s->config.prefill_slices
            ? s->prefill_api->enqueue(s->batch, lane, &member, &s->refill_ticket[lane], error)
            : s->refill_api->admit(s->batch, lane, &member, &s->refill_ticket[lane], error);
    if (!status && (s->refill_ticket[lane].generation <= previous ||
                    s->refill_ticket[lane].reserved || s->refill_ticket[lane].slot != lane))
        status = IFN_INVALID_ARGUMENT;
    if (!status) {
        s->prefill_pending[lane] = s->config.prefill_slices != 0;
        uint64_t count = atomic_load(&s->refill_admissions[lane]);
        if (count != UINT64_MAX)
            atomic_store(&s->refill_admissions[lane], count + 1);
    }
    return status;
}

static ifn_serving_status ifn_serving_refill_step(ifn_serving *s) {
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    if (s->cohort_terminal) {
        if (ifn_serving_cohort_cleanup(s, &error) != IFN_SERVING_OK) {
            atomic_store(&s->worker_busy, false);
            return IFN_SERVING_PROVIDER_ERROR;
        }
        ifn_serving_cohort_finish(s);
        return IFN_SERVING_OK;
    }
    ifn_infer_batch_member_v1 members[2];
    unsigned packed[2], count = 0;
    bool fatal = false, ran = false;
    for (unsigned i = 0; i < s->cohort_count; i++) {
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        ifn_serving_cohort_prepare_job(s, j, &fatal);
        if (j->closing && !j->result.native_status) {
            packed[count] = s->cohort_slots[i];
            IFN_INFER_INIT(members[count]);
            members[count].request = j->closing;
            members[count].emit = ifn_serving_emit;
            members[count].context = j;
            count++;
        }
    }
    for (unsigned i = 0; i < s->cohort_count; i++) {
        ifn_serving_job *j = &s->jobs[s->cohort_slots[i]];
        if (!j->closing && !fatal) {
            ifn_serving_cohort_seal(s, j);
            ifn_serving_cohort_publish(j);
            ifn_serving_cohort_release(s, i);
        }
    }
    ifn_status status = IFN_OK;
    if (!fatal) {
        /* Original input slots may already be freed. Repack only retained jobs
         * to the provider's physical slot order; never read released records. */
        s->cohort_count = 2;
        for (unsigned i = 0; i < 2; i++) {
            s->cohort_released[i] = i >= count;
            if (i < count)
                s->cohort_slots[i] = packed[i];
        }
    }
    if (count && !fatal) {
        ifn_infer_batch_config_v1 config;
        IFN_INFER_INIT(config);
        status = s->batch_api->defaults(&config, &error);
        if (!status)
            status = s->batch_api->create(s->session, &config,
                                          (ifn_infer_array){members, count, sizeof members[0], 0},
                                          &s->batch, &error);
        if (!status && !s->batch)
            status = IFN_INVALID_ARGUMENT;
        if (!status)
            status = s->batch_api->prepare(s->batch, &error);
        if (!status) {
            uint64_t started = s->config.now_ns(s->config.context);
            for (unsigned i = 0; i < count; i++) {
                s->jobs[s->cohort_slots[i]].result.native_called = 1;
                s->refill_started[i] = started;
            }
            ran = true;
            memset(s->refill_ticket, 0, sizeof s->refill_ticket);
            status = s->config.prefill_slices
                         ? s->prefill_api->begin(s->batch, s->refill_ticket, 2, &error)
                         : s->refill_api->begin(s->batch, s->refill_ticket, 2, &error);
            s->prefill_next = 0;
            for (unsigned i = 0; i < 2; i++)
                s->prefill_pending[i] = s->config.prefill_slices && i < count;
            for (unsigned i = 0; i < count && !status; i++)
                if (!s->refill_ticket[i].generation || s->refill_ticket[i].reserved ||
                    s->refill_ticket[i].slot != i)
                    status = IFN_INVALID_ARGUMENT;
        }
        while (!status) {
            unsigned remaining, order[2];
            if (!ifn_serving_cohort_collect(s, 0, &remaining)) {
                status = IFN_INVALID_ARGUMENT;
                break;
            }
            if (!atomic_load(&s->healthy))
                break;
            bool draining = atomic_load(&s->draining);
            unsigned claims = ifn_serving_refill_claim(s, remaining == 0 || draining, order);
            for (unsigned i = 0; i < claims && !status; i++) {
                if (draining) {
                    unsigned lane = order[i];
                    ifn_serving_job *j = &s->jobs[s->cohort_slots[lane]];
                    ifn_serving_stop(j, IFN_SERVING_REASON_SHUTDOWN);
                    ifn_serving_cohort_seal(s, j);
                    ifn_serving_cohort_publish(j);
                    ifn_serving_cohort_release(s, lane);
                } else
                    status = ifn_serving_refill_admit(s, order[i], &fatal, &error);
            }
            if (status)
                break;
            if (claims && !ifn_serving_cohort_collect(s, 0, &remaining)) {
                status = IFN_INVALID_ARGUMENT;
                break;
            }
            if (!remaining) {
                if (!claims)
                    break; /* vacancies closed before testing an empty owner */
                continue;
            }
            if (!draining)
                ifn_serving_refill_offer(s);
            /* At most two admissions per boundary, then peer progress. */
            status = s->config.prefill_slices ? s->prefill_api->step(s->batch, &error)
                                              : s->refill_api->step(s->batch, &error);
            if (!status && s->config.prefill_slices) {
                /* One bounded prompt operation after ready decode. A pending
                 * prompt is never inferred terminal from inactivity/progress. */
                for (unsigned n = 0; n < 2; n++) {
                    unsigned lane = (s->prefill_next + n) % 2;
                    if (s->cohort_released[lane] || !s->prefill_pending[lane])
                        continue;
                    uint32_t done = 0;
                    status =
                        s->prefill_api->prefill(s->batch, s->refill_ticket[lane], &done, &error);
                    if (!status && done > 1)
                        status = IFN_INVALID_ARGUMENT;
                    if (!status) {
                        s->prefill_pending[lane] = !done;
                        uint64_t slices = atomic_load(&s->prefill_slices[lane]);
                        if (slices != UINT64_MAX)
                            atomic_store(&s->prefill_slices[lane], slices + 1);
                    }
                    s->prefill_next = 1 - lane;
                    break;
                }
            }
        }
        fatal = fatal || status != IFN_OK || !atomic_load(&s->healthy);
    }
    /* Close all handoffs before owner cleanup. A producer which loses the CAS
     * retains queued ownership. Already published jobs must be acknowledged even
     * when shutdown/error forbids native admission. */
    unsigned order[2];
    unsigned claims = ifn_serving_refill_claim(s, true, order);
    for (unsigned i = 0; i < claims; i++) {
        ifn_serving_job *j = &s->jobs[s->cohort_slots[order[i]]];
        ifn_serving_stop(j, fatal ? IFN_SERVING_REASON_PROVIDER : IFN_SERVING_REASON_SHUTDOWN);
    }
    return ifn_serving_cohort_end(s, ran, fatal, status, 0);
}

ifn_serving_status ifn_serving_worker_step(ifn_serving *s) {
    if (!s || !atomic_load_explicit(&s->bound, memory_order_acquire))
        return IFN_SERVING_NOT_READY;
    if (atomic_exchange(&s->worker_busy, true))
        return IFN_SERVING_BUSY;
    unsigned active = atomic_load_explicit(&s->active, memory_order_acquire);
    if (!active) {
        atomic_store(&s->worker_busy, false);
        return IFN_SERVING_EMPTY;
    }
    if (s->config.refill)
        return ifn_serving_refill_step(s);
    if (s->config.policy)
        return ifn_serving_cohort_step(s);
    ifn_serving_job *j = &s->jobs[active - 1];
    const ifn_infer_api_v1 *api = s->api;
    if (atomic_load_explicit(&j->terminal, memory_order_acquire)) {
        if (!j->closing) {
            atomic_store(&s->worker_busy, false);
            return IFN_SERVING_PROVIDER_ERROR;
        }
        ifn_status close = api->request_close(&j->closing, NULL);
        if (close || j->closing) {
            atomic_store(&s->worker_busy, false);
            return IFN_SERVING_PROVIDER_ERROR;
        }
        ifn_serving_worker_finish(s, j);
        return IFN_SERVING_OK;
    }
    ifn_serving_result r = {0};
    uint64_t started = s->config.now_ns(s->config.context);
    r.queue_ns = started >= j->admitted_at ? started - j->admitted_at : 0;
    IFN_INFER_INIT(r.error);
    IFN_INFER_INIT(r.cleanup_error);
    ifn_infer_request *request = NULL;
    bool invalid_success = false;
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (!atomic_load(&j->reason) && j->envelope.prepare)
        r.native_status = j->envelope.prepare(j->envelope.owner, &r.error);
    if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
        ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
    if (!atomic_load(&j->reason) && !r.native_status) {
        ifn_infer_request_config_v1 local;
        const ifn_infer_request_config_v1 *config = j->envelope.request;
        if (s->config.prefix_cache) {
            local = *config;
            local.cache_scope = j->envelope.principal;
            local.required_features |= IFN_INFER_CAP_PREFIX_CACHE;
            config = &local;
        }
        r.native_status =
            api->request_create(s->session, j->envelope.input, config, &request, &r.error);
        if (r.native_status != IFN_OK && request)
            invalid_success = true;
        if (r.native_status == IFN_OK && !request) {
            invalid_success = true;
            r.native_status = IFN_INVALID_ARGUMENT;
        }
    }
    if (request && r.native_status == IFN_OK) {
        pthread_mutex_lock(&j->gate);
        j->published = request;
        pthread_mutex_unlock(&j->gate);
        if (s->config.now_ns(s->config.context) >= j->envelope.deadline_ns)
            ifn_serving_stop(j, IFN_SERVING_REASON_DEADLINE);
        if (!atomic_load(&j->reason)) {
            r.native_called = 1;
            uint64_t run_at = s->config.now_ns(s->config.context);
            r.native_status = api->request_run(request, ifn_serving_emit, j, &r.error);
            uint64_t ended = s->config.now_ns(s->config.context);
            r.run_ns = ended >= run_at ? ended - run_at : 0;
            if (j->first_output_at) {
                r.first_output = 1;
                r.first_output_ns =
                    j->first_output_at >= j->admitted_at ? j->first_output_at - j->admitted_at : 0;
            }
            ifn_infer_result_v1 native;
            ifn_infer_error_v1 fetch;
            IFN_INFER_INIT(native);
            IFN_INFER_INIT(fetch);
            ifn_status got = api->request_result(request, &native, &fetch);
            if (got)
                ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
            if (got && r.native_status == IFN_OK) {
                r.native_status = got;
                r.error = fetch;
            }
            if (!got) {
                if (native.status != r.native_status ||
                    (!s->config.prefix_cache && native.prefix_reused_tokens) ||
                    native.prefix_reused_tokens > native.input_tokens ||
                    native.generated_tokens > j->envelope.request->max_output_tokens ||
                    (r.native_status == IFN_CANCELLED &&
                     native.finish_reason != IFN_FINISH_CANCELLED_V1) ||
                    (r.native_status == IFN_OK && (native.finish_reason < IFN_FINISH_EOS_V1 ||
                                                   native.finish_reason > IFN_FINISH_CALLBACK_V1)))
                    ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
                else
                    r.usage_valid = 1;
                uint32_t timings = IFN_INFER_TIME_RUN | IFN_INFER_TIME_PREFILL;
                if (r.usage_valid && (native.timing_valid & timings) == timings &&
                    native.run_ns >= native.prefill_ns) {
                    r.decode_ns = native.run_ns - native.prefill_ns;
                    r.decode_valid = r.decode_ns != 0;
                }
                if (r.native_status == IFN_OK)
                    r.native_status = native.status;
                r.native_finish = native.finish_reason;
                r.input_tokens = native.input_tokens;
                r.generated_tokens = native.generated_tokens;
                r.reused_tokens = native.prefix_reused_tokens;
            }
        }
        pthread_mutex_lock(&j->gate);
        j->published = NULL;
        j->sealed = true;
        if (j->late_reason && r.native_status == IFN_OK && atomic_load(&s->healthy)) {
            unsigned expected = j->late_reason;
            atomic_compare_exchange_strong(&j->reason, &expected, IFN_SERVING_REASON_NONE);
        }
        pthread_mutex_unlock(&j->gate);
    }
    pthread_mutex_lock(&j->gate);
    j->sealed = true;
    r.cancel_status = j->cancel_status;
    r.cancel_error = j->cancel_error;
    pthread_mutex_unlock(&j->gate);
    if (r.native_status == IFN_CANCELLED && !atomic_load(&j->reason))
        ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
    if (request)
        r.close_status = api->request_close(&request, &r.cleanup_error);
    bool rejected = !r.native_called && !request && !invalid_success && !r.error.flags &&
                    (r.native_status == IFN_INVALID_ARGUMENT ||
                     r.native_status == IFN_OUT_OF_MEMORY || r.native_status == IFN_UNSUPPORTED ||
                     r.native_status == IFN_LIMIT || r.native_status == IFN_INFER_CONTEXT_LIMIT);
    if (rejected)
        ifn_serving_stop(j, IFN_SERVING_REASON_REJECTED);
    if (r.close_status || request ||
        r.error.flags & (IFN_INFER_ERR_SESSION_POISONED | IFN_INFER_ERR_CLEANUP_PENDING) ||
        (r.native_status != IFN_OK && r.native_status != IFN_CANCELLED && !rejected))
        ifn_serving_stop(j, IFN_SERVING_REASON_PROVIDER);
    r.reason = atomic_load(&j->reason);
    j->result = r;
    j->closing = request;
    atomic_store_explicit(&j->terminal, true, memory_order_release);
    if (r.close_status || request) {
        atomic_store(&s->worker_busy, false);
        ifn_serving_wake(s);
        return IFN_SERVING_PROVIDER_ERROR;
    }
    ifn_serving_worker_finish(s, j);
    return IFN_SERVING_OK;
}

ifn_serving_status ifn_serving_worker_unbind(ifn_serving *s) {
    if (!s)
        return IFN_SERVING_INVALID;
    if (atomic_load(&s->active) || atomic_load(&s->worker_busy))
        return IFN_SERVING_BUSY;
    s->session = NULL;
    s->api = NULL;
    atomic_store(&s->healthy, false);
    atomic_store_explicit(&s->bound, false, memory_order_release);
    return IFN_SERVING_OK;
}

ifn_serving_status ifn_serving_read(ifn_serving *s, ifn_serving_id id, void *buffer,
                                    size_t capacity, size_t *bytes, uint32_t *kind,
                                    uint64_t *sequence) {
    if (bytes)
        *bytes = 0;
    ifn_serving_job *j = ifn_serving_lookup(s, id);
    if (!j)
        return IFN_SERVING_STALE;
    if (!bytes || !kind || !sequence || (!buffer && capacity))
        return IFN_SERVING_INVALID;
    uint64_t read = atomic_load_explicit(&j->read, memory_order_relaxed);
    if (read == atomic_load_explicit(&j->written, memory_order_acquire))
        return IFN_SERVING_EMPTY;
    ifn_serving_chunk *chunk = (void *)(j->ring + (read & (s->config.ring_slots - 1)) * s->stride);
    *bytes = chunk->bytes;
    if (capacity < chunk->bytes)
        return IFN_SERVING_SMALL_BUFFER;
    memcpy(buffer, chunk + 1, chunk->bytes);
    *kind = chunk->kind;
    *sequence = chunk->sequence;
    atomic_store_explicit(&j->read, read + 1, memory_order_release);
    return IFN_SERVING_OK;
}

ifn_serving_status ifn_serving_result_get(ifn_serving *s, ifn_serving_id id,
                                          ifn_serving_result *out) {
    ifn_serving_job *j = ifn_serving_lookup(s, id);
    if (!j)
        return IFN_SERVING_STALE;
    if (!out)
        return IFN_SERVING_INVALID;
    if (!atomic_load_explicit(&j->terminal, memory_order_acquire))
        return IFN_SERVING_NOT_READY;
    *out = j->result;
    out->cleanup_complete = atomic_load_explicit(&j->done, memory_order_acquire);
    j->observed = true;
    j->observed_done = out->cleanup_complete != 0;
    return IFN_SERVING_OK;
}

void ifn_serving_poll(ifn_serving *s) {
    if (!s)
        return;
    ifn_serving_tick(s);
    for (unsigned i = 0; i < s->config.retained; i++) {
        ifn_serving_job *j = &s->jobs[i];
        if (!j->used || !j->detached)
            continue;
        j->observed = true;
        atomic_store(&j->read, atomic_load_explicit(&j->written, memory_order_acquire));
        if (!atomic_load_explicit(&j->done, memory_order_acquire))
            continue;
        ifn_serving_account(s, &j->result);
        if (s->config.retired) {
            ifn_serving_result result = j->result;
            result.cleanup_complete = 1;
            s->config.retired(s->config.context, (ifn_serving_id){i, j->generation}, &result);
        }
        void *owner = j->envelope.owner;
        ifn_infer_release_fn release = j->envelope.release;
        s->config.allocator.release(s->config.allocator.context, j->ring);
        j->ring = NULL;
        j->used = false;
        s->retained--;
        release(owner, owner);
    }
}

ifn_serving_status ifn_serving_retire(ifn_serving *s, ifn_serving_id id) {
    ifn_serving_job *j = ifn_serving_lookup(s, id);
    if (!j)
        return IFN_SERVING_STALE;
    j->detached = true;
    if (!atomic_load_explicit(&j->terminal, memory_order_acquire))
        (void)ifn_serving_cancel(s, id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
    ifn_serving_poll(s);
    return IFN_SERVING_OK;
}

int ifn_serving_ack(ifn_serving *s) {
    if (!s)
        return 0;
    /* Acquire a coalesced worker publication before rechecking durable work. */
    (void)atomic_exchange_explicit(&s->pending, false, memory_order_seq_cst);
    for (unsigned i = 0; i < s->config.retained; i++) {
        ifn_serving_job *j = &s->jobs[i];
        if (j->used &&
            ((atomic_load_explicit(&j->terminal, memory_order_acquire) &&
              (!j->observed ||
               (!j->observed_done && atomic_load_explicit(&j->done, memory_order_acquire)))) ||
             atomic_load_explicit(&j->written, memory_order_acquire) != atomic_load(&j->read))) {
            atomic_store(&s->pending, true);
            return 1;
        }
    }
    if (s->config.refill && s->queued && ifn_serving_ready(s) &&
        (atomic_load(&s->handoff[0]) == IFN_SERVING_REFILL_VACANT ||
         atomic_load(&s->handoff[1]) == IFN_SERVING_REFILL_VACANT)) {
        atomic_store(&s->pending, true);
        return 1;
    }
    return 0;
}
