/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_handles.h"
#include "internal.h"
#ifndef IFN_INFER_COMMON_ONLY
#include "infer_mini.h"
#include "mini_geometry.h"
#endif
#include <math.h>

bool ifn_infer_request_cancelled(void *context) {
    ifn_infer_request *r = context;
    return (atomic_load_explicit(&r->control, memory_order_acquire) & IFN_INFER_CANCEL) != 0;
}

void ifn_infer_request_prefilled(void *context, uint64_t tokens) {
    ifn_infer_request *r = context;
    atomic_store_explicit(&r->processed, tokens, memory_order_release);
}

ifn_status ifn_infer_request_reserve_tokens(ifn_infer_request *r, size_t *out) {
    if (r->config.max_output_tokens >= r->session->context_tokens)
        return IFN_INFER_CONTEXT_LIMIT;
    size_t capacity = r->session->context_tokens - (size_t)r->config.max_output_tokens;
    size_t bytes;
    if (!ifn_size_mul(capacity, sizeof(int32_t), &bytes))
        return IFN_LIMIT;
    r->tokens = ifn_infer_alloc(&r->allocator, bytes);
    if (!r->tokens)
        return IFN_OUT_OF_MEMORY;
    *out = capacity;
    return IFN_OK;
}

ifn_status ifn_infer_request_copy_tokens(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                         size_t capacity, uint32_t vocabulary) {
    if (in->text.data || in->text.bytes || ifn_infer_no_extensions(in->messages) || !in->tokens ||
        !in->token_count || r->config.output_kind == IFN_OUTPUT_TEXT)
        return IFN_INVALID_ARGUMENT;
    if (in->token_count > capacity)
        return IFN_INFER_CONTEXT_LIMIT;
    for (size_t i = 0; i < in->token_count; i++) {
        if (in->tokens[i] < 0 || (uint32_t)in->tokens[i] >= vocabulary)
            return IFN_INVALID_ARGUMENT;
        r->tokens[i] = in->tokens[i];
    }
    r->token_count = (size_t)in->token_count;
    return IFN_OK;
}

static uint32_t ifn_infer_request_local_emit_event(ifn_infer_request *r, uint32_t kind,
                                                   const void *text, size_t bytes,
                                                   const int32_t *tokens, size_t count) {
    if (ifn_infer_request_cancelled(r))
        return IFN_CALLBACK_CANCEL;
    ifn_infer_event_v1 v = {0};
    v.hdr.struct_size = v.hdr.written_size = sizeof v;
    v.kind = kind;
    v.sequence = r->sequence++;
    v.generated_tokens_so_far = atomic_load_explicit(&r->generated, memory_order_relaxed);
    v.text = (ifn_infer_bytes){text, bytes};
    v.tokens = tokens;
    v.token_count = count;
    uint32_t action = r->emit(r->context, &v);
    if (kind == IFN_EVENT_CONTENT)
        r->result.content_bytes += bytes;
    if (kind == IFN_EVENT_REASONING)
        r->result.reasoning_bytes += bytes;
    uint64_t now = ifn_infer_now();
    if (now && r->started) {
        if (kind == IFN_EVENT_CONTENT && !(r->result.timing_valid & IFN_INFER_TIME_FIRST_CONTENT)) {
            r->result.first_content_ns = now - r->started;
            r->result.timing_valid |= IFN_INFER_TIME_FIRST_CONTENT;
        }
        if (kind == IFN_EVENT_REASONING &&
            !(r->result.timing_valid & IFN_INFER_TIME_FIRST_REASONING)) {
            r->result.first_reasoning_ns = now - r->started;
            r->result.timing_valid |= IFN_INFER_TIME_FIRST_REASONING;
        }
    }
    if (action > IFN_CALLBACK_CANCEL) {
        r->callback_status = IFN_INVALID_ARGUMENT;
        return IFN_CALLBACK_STOP;
    }
    if (action == IFN_CALLBACK_CANCEL) {
        uint32_t disposition;
        (void)ifn_infer_request_cancel(r, &disposition, NULL);
    }
    if (action)
        r->callback_action = action;
    return action;
}

int ifn_infer_request_text_event(ifn_infer_request *r, uint32_t kind, const char *p, size_t n) {
    if (ifn_infer_request_cancelled(r))
        return 0;
    if (kind == IFN_EVENT_REASONING && !(r->config.output_flags & IFN_INFER_OUTPUT_REASONING))
        return 1;
    while (n) {
        size_t take = n > r->config.max_event_bytes ? r->config.max_event_bytes : n;
        if (take < n)
            while (take && (((unsigned char)p[take] & 0xc0) == 0x80))
                take--;
        if (!take) {
            r->callback_status = IFN_FORMAT;
            return 0;
        }
        if (ifn_infer_request_local_emit_event(r, kind, p, take, NULL, 0))
            return 0;
        p += take;
        n -= take;
    }
    return 1;
}

int ifn_infer_request_token_event(void *context, int32_t token) {
    ifn_infer_request *r = context;
    atomic_fetch_add_explicit(&r->generated, 1, memory_order_relaxed);
    if (ifn_infer_request_cancelled(r))
        return 0;
    if (r->config.output_kind == IFN_OUTPUT_RAW_TOKENS)
        return ifn_infer_request_local_emit_event(r, IFN_EVENT_TOKENS, NULL, 0, &token, 1) ==
               IFN_CALLBACK_CONTINUE;
    if (r->config.output_kind == IFN_OUTPUT_DISCARD)
        return 1;
    return r->renderer->push(r, token);
}

static void ifn_infer_request_local_release_request(ifn_infer_request *r) {
    if (r->renderer)
        r->renderer->release(r);
    ifn_infer_free(&r->allocator, r->input_storage);
    ifn_infer_free(&r->allocator, r->tokens);
    ifn_options a = r->allocator;
    ifn_infer_free(&a, r);
}

/* Token-only providers have no tokenizer, prefix scope or extension policy.
 * Reject unsupported inputs before reading or copying their payloads. */
static ifn_status ifn_infer_request_local_token_options(ifn_infer_request *r,
                                                        const ifn_infer_input_v1 *in,
                                                        const ifn_infer_request_config_v1 *c) {
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (!rc)
        rc = ifn_infer_input(in, sizeof *in);
    if (!rc)
        rc = ifn_infer_no_extensions(c->extensions);
    if (!rc)
        rc = ifn_infer_no_extensions(c->stops);
    if (rc)
        return rc;
    if (c->reserved || !c->max_output_tokens || !isfinite(c->top_p) || c->top_p <= 0 ||
        c->top_p > 1 || c->max_event_bytes < 4 || c->max_event_bytes > 65536)
        return IFN_INVALID_ARGUMENT;
    if (in->kind != IFN_INPUT_TOKENS ||
        (c->output_kind != IFN_OUTPUT_RAW_TOKENS && c->output_kind != IFN_OUTPUT_DISCARD) ||
        c->temperature != 0 || c->top_k || c->cache_scope.data || c->cache_scope.bytes ||
        c->history_policy || c->output_flags ||
        (c->required_features & ~(IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_PREFILL_PROGRESS)))
        return IFN_UNSUPPORTED;
    r->config = *c;
    return IFN_OK;
}

static ifn_status ifn_infer_prepare_tokens(ifn_infer_request *r, const ifn_infer_input_v1 *input,
                                           const ifn_infer_request_config_v1 *config,
                                           ifn_infer_input_limits limits) {
    ifn_status rc = ifn_infer_request_local_token_options(r, input, config);
    if (rc)
        return rc;
    if (input->reserved)
        return IFN_INVALID_ARGUMENT;
    size_t capacity;
    rc = ifn_infer_request_reserve_tokens(r, &capacity);
    return rc ? rc : ifn_infer_request_copy_tokens(r, input, capacity, limits.vocabulary);
}

ifn_status ifn_infer_request_build(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                   const ifn_infer_request_config_v1 *config,
                                   ifn_infer_request **out, ifn_infer_error_v1 *e,
                                   ifn_infer_input_limits limits, size_t owner_bytes,
                                   ifn_infer_prepare_fn prepare) {
    if (out)
        *out = NULL;
    if (!s || !out || !prepare || owner_bytes < sizeof(ifn_infer_request))
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid request arguments");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    if (s->state != IFN_HANDLE_READY || s->children == UINT32_MAX) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, IFN_INFER_NOT_READY, IFN_STAGE_VALIDATE, "session not ready");
    }
    uint64_t start = ifn_infer_now();
    ifn_infer_request *r = ifn_infer_alloc(&s->allocator, owner_bytes);
    if (!r) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, IFN_OUT_OF_MEMORY, IFN_STAGE_VALIDATE, "allocate request");
    }
    memset(r, 0, owner_bytes);
    r->session = s;
    r->allocator = s->allocator;
    atomic_init(&r->control, 0);
    atomic_init(&r->phase, IFN_REQUEST_PREPARED);
    atomic_init(&r->running, false);
    atomic_init(&r->generated, 0);
    atomic_init(&r->processed, 0);
    IFN_INFER_INIT(r->terminal_error);
    ifn_status rc = prepare(r, input, config, limits);
    if (!rc && r->config.output_kind == IFN_OUTPUT_TEXT && !r->renderer)
        rc = IFN_UNSUPPORTED;
    if (rc) {
        ifn_infer_request_local_release_request(r);
        ifn_infer_unlock(&s->busy);
        return rc == IFN_INFER_CONTEXT_LIMIT
                   ? ifn_infer_error(e, rc, IFN_STAGE_VALIDATE,
                                     "prompt plus reserved output exceeds session context")
                   : ifn_infer_native_error(e, rc, IFN_STAGE_VALIDATE);
    }
    s->children++;
    uint64_t now = ifn_infer_now();
    if (start && now) {
        r->result.prepare_ns = now - start;
        r->result.timing_valid |= IFN_INFER_TIME_PREPARE;
    }
    r->result.input_tokens = r->token_count;
    r->result.resolved_execution_profile = ifn_infer_text(s->profile);
    *out = r;
    ifn_infer_unlock(&s->busy);
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

ifn_status ifn_infer_request_create_tokens(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                           const ifn_infer_request_config_v1 *config,
                                           uint32_t vocabulary, ifn_infer_request **out,
                                           ifn_infer_error_v1 *e) {
    if (!vocabulary || vocabulary > (uint32_t)INT32_MAX + 1u) {
        if (out)
            *out = NULL;
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "invalid vocabulary");
    }
    return ifn_infer_request_build(s, input, config, out, e,
                                   (ifn_infer_input_limits){SIZE_MAX, vocabulary},
                                   sizeof(ifn_infer_request), ifn_infer_prepare_tokens);
}

#ifndef IFN_INFER_COMMON_ONLY
static ifn_status ifn_infer_mini_prepare_input(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                               const ifn_infer_request_config_v1 *c,
                                               ifn_infer_input_limits limits) {
    ifn_infer_inkling_policy io = ifn_infer_mini_policy(r->session);
    return ifn_inkling_prepare_input(r, in, c, limits, &io);
}

ifn_status ifn_infer_request_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                    const ifn_infer_request_config_v1 *config,
                                    ifn_infer_request **out, ifn_infer_error_v1 *e) {
    return ifn_infer_request_build(s, input, config, out, e,
                                   (ifn_infer_input_limits){SIZE_MAX, IFN_INKLING_VOCAB},
                                   sizeof(ifn_infer_mini_request), ifn_infer_mini_prepare_input);
}

static ifn_status ifn_infer_request_local_scope_begin(ifn_infer_request *request) {
    ifn_infer_inkling_request *r = ifn_infer_inkling_input(request);
    ifn_infer_mini_session *s = ifn_infer_mini_lane(request->session);
    bool same = r->scope_bytes && r->scope_bytes == s->cache_scope_bytes &&
                !memcmp(r->scope, s->cache_scope, r->scope_bytes);
    if (!same) {
        ifn_status rc = ifn_session_prefix_cache(s->native, 0);
        s->cache_scope_bytes = 0;
        if (rc)
            return rc;
    }
    if (r->scope_bytes && !same) {
        ifn_status rc = ifn_session_prefix_cache(s->native, 1);
        if (rc)
            return rc;
        memcpy(s->cache_scope, r->scope, r->scope_bytes);
        s->cache_scope_bytes = r->scope_bytes;
    }
    return IFN_OK;
}
#endif

void ifn_infer_request_start(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context) {
    atomic_store_explicit(&r->running, true, memory_order_release);
    atomic_store_explicit(&r->phase, IFN_REQUEST_RUNNING, memory_order_release);
    r->emit = emit;
    r->context = context;
    r->started = ifn_infer_now();
}

ifn_status ifn_infer_request_publish(ifn_infer_request *r, bool eos, ifn_status rc,
                                     ifn_infer_error_v1 *e, ifn_infer_reset_fn reset) {
    ifn_infer_session *s = r->session;
    ifn_infer_error_v1 native_error, cleanup_error;
    IFN_INFER_INIT(native_error);
    IFN_INFER_INIT(cleanup_error);
    if (rc)
        (void)ifn_infer_native_error(&native_error, rc, IFN_STAGE_DECODE);
    if (!rc && r->callback_status)
        rc = r->callback_status;
    if (!rc && !ifn_infer_request_cancelled(r) && r->renderer) {
        rc = r->renderer->finish(r);
        if (!rc && r->callback_status)
            rc = r->callback_status;
    }
    /* One atomic seal is the cancellation/completion linearization point.
     * Session lease stays held through all cancellation/error invalidation. */
    unsigned sealed = atomic_fetch_or_explicit(&r->control, IFN_INFER_SEALED, memory_order_acq_rel);
    bool was_cancelled = (sealed & IFN_INFER_CANCEL) != 0 || rc == IFN_CANCELLED;
    ifn_status cleanup = IFN_OK;
    if (reset && !r->batch && (was_cancelled || rc) && s->state == IFN_HANDLE_READY) {
        cleanup = reset(s);
        if (cleanup)
            (void)ifn_infer_native_error(&cleanup_error, cleanup, IFN_STAGE_DRAIN);
        if (cleanup)
            s->state = IFN_HANDLE_POISONED;
    }
    ifn_status primary = rc;
    if (cleanup && (!rc || rc == IFN_CANCELLED))
        rc = cleanup;
    if (!rc && was_cancelled)
        rc = IFN_CANCELLED;
    r->result.status = rc;
    r->result.cancel_requested = (sealed & IFN_INFER_CANCEL) != 0;
    r->result.generated_tokens = atomic_load_explicit(&r->generated, memory_order_relaxed);
    r->result.finish_reason = rc == IFN_CANCELLED ? IFN_FINISH_CANCELLED_V1
                              : rc                ? IFN_FINISH_ERROR_V1
                              : eos               ? IFN_FINISH_EOS_V1
                              : r->callback_action == IFN_CALLBACK_STOP
                                  ? IFN_FINISH_CALLBACK_V1
                                  : IFN_FINISH_OUTPUT_LIMIT_V1;
    if (r->renderer)
        r->renderer->describe(r);
    uint64_t now = ifn_infer_now();
    if (now && r->started) {
        r->result.run_ns = now - r->started;
        r->result.timing_valid |= IFN_INFER_TIME_RUN;
    }
    if (native_error.status && native_error.status == rc)
        r->terminal_error = native_error;
    else if (cleanup && rc == cleanup)
        r->terminal_error = cleanup_error;
    else
        (void)ifn_infer_error(&r->terminal_error, rc, IFN_STAGE_DECODE,
                              rc ? ifn_status_string(rc) : "");
    if (s->state == IFN_HANDLE_POISONED) {
        r->terminal_error.flags |= IFN_INFER_ERR_SESSION_POISONED;
        if (r->batch)
            r->terminal_error.flags |= IFN_INFER_ERR_CLEANUP_PENDING;
    }
    if (r->sequence)
        r->terminal_error.flags |= IFN_INFER_ERR_OUTPUT_STARTED;
    if (cleanup) {
        r->terminal_error.cleanup_status = cleanup;
        r->terminal_error.cleanup_provider_code =
            cleanup_error.provider == IFN_PROVIDER_CUBLAS ? 10000 + cleanup_error.provider_code
            : cleanup_error.provider == IFN_PROVIDER_CUDA_DRIVER
                ? 20000 + cleanup_error.provider_code
                : cleanup_error.provider_code;
        r->terminal_error.flags |= IFN_INFER_ERR_CLEANUP_PENDING;
        if (primary && primary != IFN_CANCELLED)
            r->terminal_error.status = primary;
    }
    ifn_infer_log_error(s->model, &r->terminal_error);
    r->emit = NULL;
    r->context = NULL;
    atomic_store_explicit(&r->phase,
                          rc == IFN_CANCELLED ? IFN_REQUEST_CANCELLED
                          : rc                ? IFN_REQUEST_FAILED
                                              : IFN_REQUEST_COMPLETED,
                          memory_order_release);
    if (e)
        (void)ifn_infer_output(e, &r->terminal_error, sizeof r->terminal_error);
    /* No access to r after releasing session: close holds the same lease. */
    atomic_store_explicit(&r->running, false, memory_order_release);
    return rc;
}

ifn_status ifn_infer_request_execute(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                     ifn_infer_error_v1 *e, const ifn_infer_executor *executor) {
    if (!r || !executor || !executor->generate ||
        (!emit && r->config.output_kind != IFN_OUTPUT_DISCARD))
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "missing request or output callback");
    ifn_infer_session *s = r->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session already executing");
    bool prepared = atomic_load_explicit(&r->phase, memory_order_acquire) == IFN_REQUEST_PREPARED;
    /* A provider with an unrecoverable worker seals prepared siblings on
     * dispatch. Never emit or touch that worker, even if cancellation raced. */
    bool seal = executor->seal_poisoned && prepared && s->state == IFN_HANDLE_POISONED;
    ifn_status rc = IFN_OK;
    const char *reason = NULL;
    if (s->batch || r->batch || r->batch_profile) {
        rc = s->batch || r->batch ? IFN_BUSY : IFN_UNSUPPORTED;
        reason = "MMA requests require the batch extension";
    } else if (!prepared && (!executor->seal_poisoned || s->state == IFN_HANDLE_READY)) {
        rc = IFN_INFER_INVALID_STATE;
        reason = "request is one-shot";
    } else if (s->state != IFN_HANDLE_READY && !seal) {
        rc = IFN_INFER_NOT_READY;
        reason = "session not ready";
    }
    if (rc) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, rc, IFN_STAGE_VALIDATE, reason);
    }

    ifn_infer_request_start(r, emit, context);
    ifn_infer_generation run = {r->tokens, r->token_count, (size_t)r->config.max_output_tokens,
                                false};
    if (seal)
        rc = IFN_GPU_ERROR;
    else if (executor->begin && !ifn_infer_request_cancelled(r))
        rc = executor->begin(r);
    if (!rc && !ifn_infer_request_cancelled(r)) {
        rc = executor->generate(r, &run);
        if (rc && rc != IFN_CANCELLED)
            s->state = IFN_HANDLE_POISONED;
    }
    rc = ifn_infer_request_publish(r, run.eos, rc, e, executor->reset);
    ifn_infer_unlock(&s->busy);
    return rc;
}

#ifndef IFN_INFER_COMMON_ONLY
static ifn_status ifn_infer_request_local_reset(ifn_infer_session *s) {
    ifn_status rc = ifn_session_reset(ifn_infer_mini_lane(s)->native);
    ifn_infer_mini_lane(s)->cache_scope_bytes = 0;
    return rc;
}

ifn_status ifn_infer_request_complete(ifn_infer_request *r, ifn_decode_stats *stats, ifn_status rc,
                                      ifn_infer_error_v1 *e) {
    return ifn_infer_request_publish(r, stats->generation.finish_reason == IFN_FINISH_EOS, rc, e,
                                     ifn_infer_request_local_reset);
}

static ifn_status ifn_infer_request_local_generate(ifn_infer_request *r,
                                                   ifn_infer_generation *run) {
    ifn_decode_stats stats = {0};
    ifn_infer_mini_request *request = (ifn_infer_mini_request *)r;
    ifn_session *native = ifn_infer_mini_lane(r->session)->native;
    ifn_run_control control = {ifn_infer_request_cancelled, r, ifn_infer_request_prefilled};
    ifn_status rc;
    if (request->has_image)
        rc = ifn_session_generate_image(
            native, run->tokens, run->token_count, run->max_output_tokens, &request->input.decode,
            &request->vision, NULL, 0, ifn_infer_request_token_event, r, &stats, &control);
    else
        rc = ifn_session_generate_controlled(native, run->tokens, run->token_count,
                                             run->max_output_tokens, &request->input.decode,
                                             ifn_infer_request_token_event, r, &stats, &control);
    if (!rc || rc == IFN_CANCELLED) {
        ifn_prefix_info p = IFN_PREFIX_INFO_INIT;
        if (ifn_session_prefix_info(native, &p) == IFN_OK)
            r->result.prefix_reused_tokens = p.reused_tokens;
    }
    run->eos = stats.generation.finish_reason == IFN_FINISH_EOS;
    return rc;
}

ifn_status ifn_infer_request_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                 ifn_infer_error_v1 *e) {
    const ifn_infer_executor executor = {.begin = ifn_infer_request_local_scope_begin,
                                         .generate = ifn_infer_request_local_generate,
                                         .reset = ifn_infer_request_local_reset};
    return ifn_infer_request_execute(r, emit, context, e, &executor);
}
#endif

ifn_status ifn_infer_request_cancel(ifn_infer_request *r, uint32_t *disposition,
                                    ifn_infer_error_v1 *e) {
    if (disposition)
        *disposition = 0;
    if (!r || !disposition)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "missing cancellation arguments");
    unsigned old = atomic_load_explicit(&r->control, memory_order_acquire);
    for (;;) {
        if (old & IFN_INFER_SEALED) {
            *disposition = IFN_CANCEL_TOO_LATE;
            break;
        }
        if (old & IFN_INFER_CANCEL) {
            *disposition = IFN_CANCEL_ALREADY_REQUESTED;
            break;
        }
        if (atomic_compare_exchange_weak_explicit(&r->control, &old, old | IFN_INFER_CANCEL,
                                                  memory_order_acq_rel, memory_order_acquire)) {
            *disposition = IFN_CANCEL_ACCEPTED;
            break;
        }
    }
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

ifn_status ifn_infer_request_progress(const ifn_infer_request *r, ifn_infer_progress_v1 *out,
                                      ifn_infer_error_v1 *e) {
    if (!r)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing request");
    ifn_infer_progress_v1 v = {0};
    v.state = atomic_load_explicit(&r->phase, memory_order_acquire);
    v.cancel_requested =
        (atomic_load_explicit(&r->control, memory_order_acquire) & IFN_INFER_CANCEL) != 0;
    v.generated_tokens = atomic_load_explicit(&r->generated, memory_order_relaxed);
    v.prompt_tokens_processed = atomic_load_explicit(&r->processed, memory_order_acquire);
    return ifn_infer_native_error(e, ifn_infer_output(out, &v, sizeof v), IFN_STAGE_VALIDATE);
}

ifn_status ifn_infer_request_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                    ifn_infer_error_v1 *e) {
    if (!r)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing request");
    unsigned phase = atomic_load_explicit(&r->phase, memory_order_acquire);
    if (phase == IFN_REQUEST_PREPARED || phase == IFN_REQUEST_RUNNING)
        return ifn_infer_error(e, IFN_INFER_NOT_READY, IFN_STAGE_VALIDATE,
                               "request has no terminal result");
    ifn_status rc = ifn_infer_output(out, &r->result, sizeof r->result);
    return ifn_infer_native_error(e, rc, IFN_STAGE_VALIDATE);
}

ifn_status ifn_infer_request_close(ifn_infer_request **ptr, ifn_infer_error_v1 *e) {
    if (!ptr)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE, "missing handle pointer");
    ifn_infer_request *r = *ptr;
    if (!r)
        return ifn_infer_error(e, IFN_OK, 0, NULL);
    ifn_infer_session *s = r->session;
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "session busy");
    if (r->batch || atomic_load_explicit(&r->running, memory_order_acquire)) {
        ifn_infer_unlock(&s->busy);
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_CLOSE, "request running");
    }
    s->children--;
    ifn_infer_request_local_release_request(r);
    *ptr = NULL;
    ifn_infer_unlock(&s->busy);
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}
