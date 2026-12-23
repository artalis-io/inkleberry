/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "synthetic_provider.h"
#include "synthetic_executor.h"
#include "infer_lifecycle.h"

#define IFN_SYNTHETIC_CAPS                                                                         \
    (IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_PREFILL_PROGRESS |        \
     IFN_INFER_CAP_MEMORY_PLAN)
static const char ifn_synthetic_profile[] = "synthetic-countdown";
static atomic_flag ifn_synthetic_owner = ATOMIC_FLAG_INIT;

typedef struct {
    ifn_infer_model base;
    uint32_t seed, vocabulary;
} ifn_synthetic_model;

typedef struct {
    ifn_infer_session base;
    ifn_synthetic_state *prepared;
    bool fail_reset, fail_close;
} ifn_synthetic_session;

static ifn_status ifn_synthetic_reply(ifn_infer_error_v1 *e, ifn_status rc) {
    return ifn_infer_error(e, rc, IFN_STAGE_VALIDATE, rc ? ifn_status_string(rc) : NULL);
}

static ifn_status ifn_synthetic_backend(ifn_infer_backend_info_v1 *out, ifn_infer_error_v1 *e) {
    ifn_infer_backend_info_v1 v = {.backend_id = ifn_infer_text("test.synthetic"),
                                   .engine_revision = ifn_infer_text(ifn_synthetic_profile),
                                   .compiled_features = IFN_SYNTHETIC_CAPS,
                                   .pointer_bits = sizeof(void *) * 8,
                                   .limit_scope = IFN_LIMIT_PROVIDER_PROCESS,
                                   .max_prepared_sessions = 1,
                                   .max_active_runs = 1};
    return ifn_synthetic_reply(e, ifn_infer_output(out, &v, sizeof v));
}

static ifn_status ifn_synthetic_defaults(uint32_t kind, void *out, ifn_infer_error_v1 *e) {
    ifn_status rc = ifn_infer_defaults(kind, out, e);
    if (rc)
        return rc;
    if (kind == IFN_DEFAULT_MODEL) {
        ifn_infer_model_config_v1 *c = out;
        c->device_id = ifn_infer_text("host");
        c->weight_profile = ifn_infer_text("seed");
    } else if (kind == IFN_DEFAULT_SESSION) {
        ifn_infer_session_config_v1 *c = out;
        c->context_tokens = 8;
        c->execution_profile = ifn_infer_text(ifn_synthetic_profile);
    } else {
        ifn_infer_request_config_v1 *c = out;
        c->max_output_tokens = 6;
        c->output_kind = IFN_OUTPUT_RAW_TOKENS;
    }
    return IFN_OK;
}

static ifn_status ifn_synthetic_model_create(const ifn_infer_model_config_v1 *c,
                                             ifn_infer_model **out, ifn_infer_error_v1 *e) {
    if (!out)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    *out = NULL;
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (!rc &&
        (!ifn_infer_equal(c->device_id, "host") || !ifn_infer_equal(c->weight_profile, "seed") ||
         (c->required_features & ~IFN_SYNTHETIC_CAPS) || ifn_infer_no_extensions(c->extensions)))
        rc = IFN_UNSUPPORTED;
    ifn_options options;
    if (!rc)
        rc = ifn_infer_resolve_allocator(c->allocator, &options);
    if (!rc)
        rc = ifn_infer_allocate_model(c, &options, sizeof(ifn_synthetic_model), out);
    return ifn_synthetic_reply(e, rc);
}

/* Two built-in sources distinguish ownership without files or a tokenizer. */
static ifn_status ifn_synthetic_source(const ifn_infer_source_v1 *src, uint32_t *seed) {
    ifn_status rc = ifn_infer_input(src, sizeof *src);
    if (rc)
        return rc;
    if (!ifn_infer_equal(src->format_id, "synthetic"))
        return IFN_UNSUPPORTED;
    if (ifn_infer_equal(src->directory, "zero"))
        *seed = 0;
    else if (ifn_infer_equal(src->directory, "one"))
        *seed = 1;
    else
        return IFN_FORMAT;
    return IFN_OK;
}

static ifn_status ifn_synthetic_model_plan(ifn_infer_model *m, const ifn_infer_source_v1 *src,
                                           ifn_infer_memory_plan_v1 *out, ifn_infer_error_v1 *e) {
    uint32_t seed;
    ifn_status rc = m ? ifn_synthetic_source(src, &seed) : IFN_INVALID_ARGUMENT;
    ifn_infer_memory_plan_v1 v = {.owned_host_bytes = sizeof(ifn_synthetic_model)};
    return ifn_synthetic_reply(e, rc ? rc : ifn_infer_output(out, &v, sizeof v));
}

static ifn_status ifn_synthetic_load(ifn_infer_model *m, const ifn_infer_source_v1 *src,
                                     ifn_infer_error_v1 *e) {
    if (!m)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&m->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    ifn_status rc = m->state == IFN_HANDLE_CREATED
                        ? ifn_synthetic_source(src, &((ifn_synthetic_model *)m)->seed)
                        : IFN_INFER_INVALID_STATE;
    if (!rc) {
        ifn_synthetic_model *model = (ifn_synthetic_model *)m;
        model->vocabulary = IFN_SYNTHETIC_VOCAB + model->seed;
        m->state = IFN_HANDLE_READY;
    }
    ifn_infer_unlock(&m->busy);
    return ifn_infer_error(e, rc, IFN_STAGE_LOAD, rc ? "load failed" : NULL);
}

static ifn_status ifn_synthetic_model_info(ifn_infer_model *m, ifn_infer_model_info_v1 *out,
                                           ifn_infer_error_v1 *e) {
    if (!m)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&m->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    ifn_infer_model_info_v1 v = {.state = m->state,
                                 .max_prepared_sessions = 1,
                                 .supported_features = IFN_SYNTHETIC_CAPS,
                                 .enabled_features =
                                     m->state == IFN_HANDLE_READY ? IFN_SYNTHETIC_CAPS : 0,
                                 .max_context_tokens = 8,
                                 .max_input_bytes = 1,
                                 .max_stops = 1,
                                 .max_stop_bytes = 1,
                                 .max_event_bytes = 65536,
                                 .model_id = ifn_infer_text("countdown"),
                                 .resolved_device_id = ifn_infer_text("host"),
                                 .resolved_weight_profile = ifn_infer_text("seed")};
    ifn_infer_unlock(&m->busy);
    return ifn_synthetic_reply(e, ifn_infer_output(out, &v, sizeof v));
}

static ifn_status ifn_synthetic_model_cleanup(ifn_infer_model *m) {
    (void)m;
    return IFN_OK;
}

static ifn_status ifn_synthetic_model_close(ifn_infer_model **m, ifn_infer_error_v1 *e) {
    return ifn_infer_release_model(m, e, ifn_synthetic_model_cleanup);
}

static ifn_status ifn_synthetic_session_create(ifn_infer_model *m,
                                               const ifn_infer_session_config_v1 *c,
                                               ifn_infer_session **out, ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    if (!out || !m)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (rc)
        return ifn_synthetic_reply(e, rc);
    if (c->context_tokens != 8 || !ifn_infer_equal(c->execution_profile, ifn_synthetic_profile) ||
        ifn_infer_no_extensions(c->extensions))
        return ifn_synthetic_reply(e, IFN_UNSUPPORTED);
    if (!ifn_infer_lock(&m->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    rc = ifn_infer_attach_session_locked(m, c, sizeof(ifn_synthetic_session), out);
    if (!rc) {
        (*out)->profile = ifn_synthetic_profile;
        (*out)->config.context_tokens = 8;
    }
    ifn_infer_unlock(&m->busy);
    return ifn_synthetic_reply(e, rc);
}

static ifn_status ifn_synthetic_session_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                             ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    ifn_infer_memory_plan_v1 v = {0};
    ifn_status rc = ifn_infer_nested_charge(sizeof(ifn_synthetic_state), &v.owned_host_bytes);
    if (!rc) {
        v.owned_host_bytes += sizeof(ifn_synthetic_session);
        rc = ifn_infer_output(out, &v, sizeof v);
    }
    return ifn_synthetic_reply(e, rc);
}

static ifn_status ifn_synthetic_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&s->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    ifn_synthetic_session *owner = (ifn_synthetic_session *)s;
    ifn_status rc = IFN_OK;
    if (s->state != IFN_HANDLE_CREATED)
        rc = IFN_INFER_INVALID_STATE;
    else if (!ifn_infer_lock(&ifn_synthetic_owner))
        rc = IFN_BUSY;
    else {
        owner->prepared = ifn_infer_alloc(&s->allocator, sizeof *owner->prepared);
        if (!owner->prepared) {
            ifn_infer_unlock(&ifn_synthetic_owner);
            rc = IFN_OUT_OF_MEMORY;
        } else {
            *owner->prepared =
                (ifn_synthetic_state){.seed = ((ifn_synthetic_model *)s->model)->seed,
                                      .vocabulary = ((ifn_synthetic_model *)s->model)->vocabulary};
            s->state = IFN_HANDLE_READY;
        }
    }
    ifn_infer_unlock(&s->busy);
    return ifn_infer_error(e, rc, IFN_STAGE_PREPARE, rc ? "prepare failed" : NULL);
}

static ifn_status ifn_synthetic_session_info(ifn_infer_session *s, ifn_infer_session_info_v1 *out,
                                             ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&s->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    ifn_infer_session_info_v1 v = {.state = s->state,
                                   .max_active_runs = 1,
                                   .context_tokens = s->config.context_tokens,
                                   .enabled_features =
                                       s->state == IFN_HANDLE_READY ? IFN_SYNTHETIC_CAPS : 0,
                                   .resolved_execution_profile = ifn_infer_text(s->profile)};
    ifn_infer_unlock(&s->busy);
    return ifn_synthetic_reply(e, ifn_infer_output(out, &v, sizeof v));
}

ifn_synthetic_state *ifn_synthetic_prepared(ifn_infer_request *r) {
    return ((ifn_synthetic_session *)r->session)->prepared;
}

static ifn_status ifn_synthetic_reset(ifn_infer_session *s) {
    ifn_synthetic_session *owner = (ifn_synthetic_session *)s;
    if (owner->fail_reset)
        return IFN_GPU_ERROR;
    owner->prepared->scratch = 0;
    ++owner->prepared->resets;
    return IFN_OK;
}

static ifn_status ifn_synthetic_clear(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&s->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    ifn_status rc = s->children                    ? IFN_BUSY
                    : s->state == IFN_HANDLE_READY ? ifn_synthetic_reset(s)
                                                   : IFN_INFER_NOT_READY;
    ifn_infer_unlock(&s->busy);
    return ifn_synthetic_reply(e, rc);
}

static ifn_status ifn_synthetic_cleanup(ifn_infer_session *s, uint32_t previous) {
    ifn_synthetic_session *owner = (ifn_synthetic_session *)s;
    if (owner->fail_close && previous != IFN_HANDLE_CLOSING)
        return IFN_GPU_ERROR;
    if (owner->prepared) {
        ifn_infer_free(&s->allocator, owner->prepared);
        owner->prepared = NULL;
        ifn_infer_unlock(&ifn_synthetic_owner);
    }
    return IFN_OK;
}

static ifn_status ifn_synthetic_close(ifn_infer_session **s, ifn_infer_error_v1 *e) {
    return ifn_infer_release_session(s, e, ifn_synthetic_cleanup);
}

/* A one-letter test codec. Lowercase input selects the countdown start.
 * Render uppercase letters and suppress a matching optional stop. */
typedef struct {
    char stop;
    bool stopped;
} ifn_synthetic_text;

static int ifn_synthetic_push(ifn_infer_request *r, int32_t token) {
    if (!token)
        return 0;
    ifn_synthetic_text *text = r->render_state;
    char c = (char)('A' + (token - 1) % 26);
    if (c == text->stop) {
        text->stopped = true;
        return 0;
    }
    return ifn_infer_request_text_event(r, IFN_EVENT_CONTENT, &c, 1);
}

static ifn_status ifn_synthetic_finish(ifn_infer_request *r) {
    (void)r;
    return IFN_OK;
}

static void ifn_synthetic_describe(ifn_infer_request *r) {
    const ifn_synthetic_text *text = r->render_state;
    if (!r->result.status && text->stopped)
        r->result.finish_reason = IFN_FINISH_STOP_STRING_V1;
}

static void ifn_synthetic_release(ifn_infer_request *r) {
    ifn_infer_free(&r->allocator, r->render_state);
}

static ifn_status ifn_synthetic_encode(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                       const ifn_infer_request_config_v1 *c,
                                       ifn_infer_input_limits limits) {
    static const ifn_infer_renderer renderer = {ifn_synthetic_push, ifn_synthetic_finish,
                                                ifn_synthetic_describe, ifn_synthetic_release};
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (!rc)
        rc = ifn_infer_input(c, sizeof *c);
    if (rc)
        return rc;
    if (in->reserved || in->tokens || in->token_count || ifn_infer_no_extensions(in->messages) ||
        !in->text.data || in->text.bytes != limits.max_input || c->reserved ||
        !c->max_output_tokens || c->max_event_bytes < 4 || c->max_event_bytes > 65536 ||
        !(c->top_p > 0 && c->top_p <= 1) || c->top_k < 0 || (uint32_t)c->top_k > limits.vocabulary)
        return IFN_INVALID_ARGUMENT;
    if (c->output_kind != IFN_OUTPUT_TEXT || c->temperature != 0 || c->output_flags ||
        c->history_policy || c->cache_scope.data || c->cache_scope.bytes ||
        ifn_infer_no_extensions(c->extensions) ||
        (c->required_features & ~(IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_PREFILL_PROGRESS)))
        return IFN_UNSUPPORTED;
    char letter = *(const char *)in->text.data;
    if (letter < 'a' || letter > 'z')
        return IFN_INVALID_ARGUMENT;
    char stop = 0;
    if (c->stops.count) {
        if (c->stops.count != 1 || !c->stops.data || c->stops.reserved ||
            c->stops.stride < sizeof(ifn_infer_bytes))
            return IFN_INVALID_ARGUMENT;
        ifn_infer_bytes span;
        memcpy(&span, c->stops.data, sizeof span);
        if (span.bytes != 1 || !span.data)
            return IFN_INVALID_ARGUMENT;
        stop = *(const char *)span.data;
        if (stop < 'A' || stop > 'Z')
            return IFN_INVALID_ARGUMENT;
    } else if (ifn_infer_no_extensions(c->stops))
        return IFN_INVALID_ARGUMENT;
    r->config = *c;
    r->config.stops = (ifn_infer_array){0};
    size_t capacity;
    rc = ifn_infer_request_reserve_tokens(r, &capacity);
    if (rc)
        return rc;
    r->tokens[0] = letter - 'a' + 1;
    r->token_count = 1;
    ifn_synthetic_text *text = ifn_infer_alloc(&r->allocator, sizeof *text);
    if (!text)
        return IFN_OUT_OF_MEMORY;
    *text = (ifn_synthetic_text){.stop = stop};
    r->render_state = text;
    r->renderer = &renderer;
    return IFN_OK;
}

static ifn_status ifn_synthetic_create(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                       const ifn_infer_request_config_v1 *c, ifn_infer_request **r,
                                       ifn_infer_error_v1 *e) {
    uint32_t vocabulary = s ? ((ifn_synthetic_model *)s->model)->vocabulary : 0;
    if (in && in->hdr.struct_size >= sizeof *in && in->kind == IFN_INPUT_RAW_TEXT)
        return ifn_infer_request_build(s, in, c, r, e, (ifn_infer_input_limits){1, vocabulary},
                                       ifn_synthetic_encode);
    return ifn_infer_request_create_tokens(s, in, c, vocabulary, r, e);
}

static ifn_status ifn_synthetic_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                    ifn_infer_error_v1 *e) {
    const ifn_infer_executor executor = {
        .generate = ifn_synthetic_generate, .reset = ifn_synthetic_reset, .seal_poisoned = true};
    return ifn_infer_request_execute(r, emit, context, e, &executor);
}

static ifn_status ifn_synthetic_query(uint64_t id, uint32_t version, const void **out,
                                      ifn_infer_error_v1 *e) {
    (void)id;
    (void)version;
    if (out)
        *out = NULL;
    return ifn_synthetic_reply(e, out ? IFN_UNSUPPORTED : IFN_INVALID_ARGUMENT);
}

const ifn_infer_api_v1 ifn_synthetic_api = {.struct_size = sizeof(ifn_infer_api_v1),
                                            .abi_major = IFN_INFER_ABI_MAJOR,
                                            .abi_minor = IFN_INFER_ABI_MINOR,
                                            .backend_info = ifn_synthetic_backend,
                                            .defaults = ifn_synthetic_defaults,
                                            .model_create = ifn_synthetic_model_create,
                                            .model_plan = ifn_synthetic_model_plan,
                                            .model_load = ifn_synthetic_load,
                                            .model_info = ifn_synthetic_model_info,
                                            .model_close = ifn_synthetic_model_close,
                                            .session_create = ifn_synthetic_session_create,
                                            .session_plan = ifn_synthetic_session_plan,
                                            .session_prepare = ifn_synthetic_prepare,
                                            .session_info = ifn_synthetic_session_info,
                                            .session_clear_cache = ifn_synthetic_clear,
                                            .session_close = ifn_synthetic_close,
                                            .request_create = ifn_synthetic_create,
                                            .request_run = ifn_synthetic_run,
                                            .request_cancel = ifn_infer_request_cancel,
                                            .request_progress = ifn_infer_request_progress,
                                            .request_result = ifn_infer_request_result,
                                            .request_close = ifn_infer_request_close,
                                            .query_extension = ifn_synthetic_query};

ifn_synthetic_stats ifn_synthetic_observe(ifn_infer_session *s) {
    ifn_synthetic_state *state = ((ifn_synthetic_session *)s)->prepared;
    return (ifn_synthetic_stats){state->runs, state->resets, atomic_load(&s->budget.live)};
}

void ifn_synthetic_fail_reset(ifn_infer_session *s) {
    ((ifn_synthetic_session *)s)->fail_reset = true;
}

void ifn_synthetic_fail_close(ifn_infer_session *s) {
    ((ifn_synthetic_session *)s)->fail_close = true;
}

/* C16 controls for invalid vocabulary sizes. */
int ifn_synthetic_check_admission(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                  const ifn_infer_request_config_v1 *c) {
    ifn_infer_request *r = NULL;
    return ifn_infer_request_create_tokens(s, in, c, 0, &r, NULL) == IFN_INVALID_ARGUMENT && !r &&
           ifn_infer_request_create_tokens(s, in, c, UINT32_MAX, &r, NULL) ==
               IFN_INVALID_ARGUMENT &&
           !r;
}
