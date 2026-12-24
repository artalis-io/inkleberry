/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "synthetic_provider.h"
#include "synthetic_executor.h"
#include "infer_lifecycle.h"

#define IFN_SYNTHETIC_CAPS                                                                         \
    (IFN_INFER_CAP_TEXT_CHAT | IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_RAW_TOKEN_IO |               \
     IFN_INFER_CAP_PREFILL_PROGRESS | IFN_INFER_CAP_MEMORY_PLAN)
static const char ifn_synthetic_profile[] = "synthetic-countdown";
static atomic_flag ifn_synthetic_owner = ATOMIC_FLAG_INIT;

typedef struct {
    uint32_t coefficients[2]; /* 1 x 2 row for the recurrence */
    uint32_t initial[2];      /* 2 x 1 column of seed and vocabulary */
} ifn_synthetic_weights;

typedef struct {
    ifn_infer_model base;
    ifn_synthetic_weights weights;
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

enum { IFN_SYNTHETIC_ROW, IFN_SYNTHETIC_COLUMN };

typedef struct {
    unsigned role;
    size_t rows, columns, bytes;
    const uint32_t *data;
} ifn_synthetic_tensor;

/* The source and its payloads expire on return. Only publish a complete,
 * validated inventory, independent of the order of its descriptors. */
static ifn_status ifn_synthetic_bind(const ifn_synthetic_tensor *inventory, size_t count,
                                     ifn_synthetic_weights *out) {
    if (count != 2)
        return IFN_FORMAT;
    const uint32_t *row = NULL, *column = NULL;
    for (size_t i = 0; i < count; ++i) {
        const ifn_synthetic_tensor *t = &inventory[i];
        if (!t->data || t->bytes != 2 * sizeof(uint32_t))
            return IFN_FORMAT;
        if (t->role == IFN_SYNTHETIC_ROW && !row && t->rows == 1 && t->columns == 2)
            row = t->data;
        else if (t->role == IFN_SYNTHETIC_COLUMN && !column && t->rows == 2 && t->columns == 1)
            column = t->data;
        else
            return IFN_FORMAT;
    }
    /* Bound the recurrence before any arithmetic in the executor. */
    if (!row || !column || row[0] > 4 || row[1] > 4 || column[0] > 1 ||
        column[1] != IFN_SYNTHETIC_VOCAB + column[0])
        return IFN_FORMAT;
    memcpy(out->coefficients, row, sizeof out->coefficients);
    memcpy(out->initial, column, sizeof out->initial);
    return IFN_OK;
}

static ifn_status ifn_synthetic_source(const ifn_infer_source_v1 *src, ifn_synthetic_weights *out) {
    ifn_status rc = ifn_infer_input(src, sizeof *src);
    if (rc)
        return rc;
    if (!ifn_infer_equal(src->format_id, "synthetic"))
        return IFN_UNSUPPORTED;
    uint32_t row[] = {3, 1}, column[] = {0, IFN_SYNTHETIC_VOCAB};
    ifn_synthetic_tensor tensors[] = {{IFN_SYNTHETIC_ROW, 1, 2, sizeof row, row},
                                      {IFN_SYNTHETIC_COLUMN, 2, 1, sizeof column, column}};
    size_t count = 2;
    if (ifn_infer_equal(src->directory, "one")) {
        ++column[0];
        ++column[1];
        ifn_synthetic_tensor first = tensors[0];
        tensors[0] = tensors[1];
        tensors[1] = first;
    } else if (ifn_infer_equal(src->directory, "double"))
        row[1] = 2;
    else if (ifn_infer_equal(src->directory, "missing"))
        count = 1;
    else if (ifn_infer_equal(src->directory, "duplicate"))
        tensors[1] = tensors[0];
    else if (ifn_infer_equal(src->directory, "unknown"))
        tensors[0].role = 2;
    else if (ifn_infer_equal(src->directory, "transposed")) {
        tensors[0].rows = 2;
        tensors[0].columns = 1;
    } else if (ifn_infer_equal(src->directory, "truncated"))
        --tensors[1].bytes;
    else if (ifn_infer_equal(src->directory, "inconsistent"))
        ++column[1];
    else if (ifn_infer_equal(src->directory, "overflow"))
        row[0] = UINT32_MAX;
    else if (!ifn_infer_equal(src->directory, "zero"))
        return IFN_FORMAT;
    return ifn_synthetic_bind(tensors, count, out);
}

static ifn_status ifn_synthetic_model_plan(ifn_infer_model *m, const ifn_infer_source_v1 *src,
                                           ifn_infer_memory_plan_v1 *out, ifn_infer_error_v1 *e) {
    ifn_synthetic_weights weights;
    ifn_status rc = m ? ifn_synthetic_source(src, &weights) : IFN_INVALID_ARGUMENT;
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
                        ? ifn_synthetic_source(src, &((ifn_synthetic_model *)m)->weights)
                        : IFN_INFER_INVALID_STATE;
    if (!rc)
        m->state = IFN_HANDLE_READY;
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
                                 .max_context_tokens = 64,
                                 .max_messages = 1,
                                 .max_input_bytes = 1,
                                 .max_stops = 1,
                                 .max_stop_bytes = 1,
                                 .max_event_bytes = 65536,
                                 .model_id = ifn_infer_text("countdown"),
                                 .resolved_device_id = ifn_infer_text("host"),
                                 .resolved_weight_profile = ifn_infer_text("seed")};
    /* Fixed test identities for two validated built-in inventories. */
    const ifn_synthetic_weights *weights = &((ifn_synthetic_model *)m)->weights;
    if (m->state == IFN_HANDLE_READY && !weights->initial[0]) {
        v.fingerprint_verified = 1;
        v.tokenizer_id =
            ifn_infer_text("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
        v.artifact_fingerprint = ifn_infer_text(
            weights->coefficients[1] == 1
                ? "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
                : "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc");
    }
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
    if ((c->context_tokens != 8 && c->context_tokens != 64) ||
        !ifn_infer_equal(c->execution_profile, ifn_synthetic_profile) ||
        ifn_infer_no_extensions(c->extensions))
        return ifn_synthetic_reply(e, IFN_UNSUPPORTED);
    if (!ifn_infer_lock(&m->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    rc = ifn_infer_attach_session_locked(m, c, sizeof(ifn_synthetic_session), out);
    if (!rc) {
        (*out)->profile = ifn_synthetic_profile;
    }
    ifn_infer_unlock(&m->busy);
    return ifn_synthetic_reply(e, rc);
}

/* The session owner passes through the model allocator once. Its three
 * preparation allocations each pass through both budget headers. */
static ifn_status ifn_synthetic_charges(uint64_t *total, uint64_t *preparation) {
    uint64_t headers, state, tensor;
    if (ifn_infer_nested_charge(0, &headers) ||
        ifn_infer_nested_charge(sizeof(ifn_synthetic_state), &state) ||
        ifn_infer_nested_charge(2 * sizeof(uint32_t), &tensor) || tensor > (UINT64_MAX - state) / 2)
        return IFN_LIMIT;
    *preparation = state + 2 * tensor;
    uint64_t owner = sizeof(ifn_synthetic_session) + headers / 2;
    if (*preparation > UINT64_MAX - owner)
        return IFN_LIMIT;
    *total = owner + *preparation;
    return IFN_OK;
}

static ifn_status ifn_synthetic_session_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                             ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    ifn_infer_memory_plan_v1 v = {0};
    uint64_t preparation;
    ifn_status rc = ifn_synthetic_charges(&v.owned_host_bytes, &preparation);
    return ifn_synthetic_reply(e, rc ? rc : ifn_infer_output(out, &v, sizeof v));
}

static void ifn_synthetic_release_state(ifn_infer_session *s, ifn_synthetic_state *state) {
    ifn_infer_free(&s->allocator, state->initial);
    ifn_infer_free(&s->allocator, state->coefficients);
    ifn_infer_free(&s->allocator, state);
}

static ifn_status ifn_synthetic_acquire(ifn_synthetic_session *owner) {
    ifn_infer_session *s = &owner->base;
    const ifn_synthetic_weights *w = &((ifn_synthetic_model *)s->model)->weights;
    ifn_synthetic_state *state = ifn_infer_alloc(&s->allocator, sizeof *state);
    if (!state)
        return IFN_OUT_OF_MEMORY;
    *state = (ifn_synthetic_state){0};
    state->coefficients = ifn_infer_alloc(&s->allocator, sizeof w->coefficients);
    if (state->coefficients)
        state->initial = ifn_infer_alloc(&s->allocator, sizeof w->initial);
    if (!state->initial) {
        ifn_synthetic_release_state(s, state);
        return IFN_OUT_OF_MEMORY;
    }
    memcpy(state->coefficients, w->coefficients, sizeof w->coefficients);
    memcpy(state->initial, w->initial, sizeof w->initial);
    owner->prepared = state;
    return IFN_OK;
}

static ifn_status ifn_synthetic_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_synthetic_reply(e, IFN_INVALID_ARGUMENT);
    if (!ifn_infer_lock(&s->busy))
        return ifn_synthetic_reply(e, IFN_BUSY);
    uint64_t total, preparation;
    ifn_infer_budget *parent = &s->model->budget;
    uint64_t live = atomic_load(&parent->live);
    ifn_status rc = IFN_OK;
    if (s->state != IFN_HANDLE_CREATED)
        rc = IFN_INFER_INVALID_STATE;
    else if (ifn_synthetic_charges(&total, &preparation) ||
             total - sizeof(ifn_synthetic_session) > s->budget.limit || live > parent->limit ||
             preparation > parent->limit - live)
        rc = IFN_LIMIT;
    else if (!ifn_infer_lock(&ifn_synthetic_owner))
        rc = IFN_BUSY;
    else {
        rc = ifn_synthetic_acquire((ifn_synthetic_session *)s);
        if (rc)
            ifn_infer_unlock(&ifn_synthetic_owner);
        else
            s->state = IFN_HANDLE_READY;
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
                                   .context_tokens = s->context_tokens,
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
        ifn_synthetic_release_state(s, owner->prepared);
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
    ifn_infer_bytes prompt = in->text;
    if (in->kind == IFN_INPUT_CHAT) {
        if (prompt.data || prompt.bytes || in->messages.count != 1 || !in->messages.data ||
            in->messages.stride != sizeof(ifn_infer_message_v1) || in->messages.reserved)
            return IFN_INVALID_ARGUMENT;
        ifn_infer_message_v1 m;
        memcpy(&m, in->messages.data, sizeof m);
        if (m.hdr.struct_size != sizeof m || m.hdr.flags || m.role != IFN_ROLE_USER ||
            m.content_present != 1 || m.name.data || m.name.bytes || m.reasoning.data ||
            m.reasoning.bytes)
            return IFN_UNSUPPORTED;
        prompt = m.content;
    } else if (ifn_infer_no_extensions(in->messages))
        return IFN_INVALID_ARGUMENT;
    if (in->reserved || in->tokens || in->token_count || !prompt.data ||
        prompt.bytes != limits.max_input || c->reserved || !c->max_output_tokens ||
        c->max_event_bytes < 4 || c->max_event_bytes > 65536 || !(c->top_p > 0 && c->top_p <= 1) ||
        c->top_k < 0 || (uint32_t)c->top_k > limits.vocabulary)
        return IFN_INVALID_ARGUMENT;
    if (c->output_kind != IFN_OUTPUT_TEXT || c->temperature != 0 || c->output_flags ||
        c->history_policy || c->cache_scope.data || c->cache_scope.bytes ||
        ifn_infer_no_extensions(c->extensions) ||
        (c->required_features &
         ~(IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_TEXT_CHAT | IFN_INFER_CAP_PREFILL_PROGRESS)))
        return IFN_UNSUPPORTED;
    char letter = *(const char *)prompt.data;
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
    uint32_t vocabulary = s ? ((ifn_synthetic_model *)s->model)->weights.initial[1] : 0;
    if (in && in->hdr.struct_size >= sizeof *in &&
        (in->kind == IFN_INPUT_RAW_TEXT || in->kind == IFN_INPUT_CHAT))
        return ifn_infer_request_build(s, in, c, r, e, (ifn_infer_input_limits){1, vocabulary},
                                       sizeof(ifn_infer_request), ifn_synthetic_encode);
    return ifn_infer_request_create_tokens(s, in, c, vocabulary, r, e);
}

const ifn_infer_executor ifn_synthetic_executor = {
    .generate = ifn_synthetic_generate, .reset = ifn_synthetic_reset, .seal_poisoned = true};

static ifn_status ifn_synthetic_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                    ifn_infer_error_v1 *e) {
    return ifn_infer_request_execute(r, emit, context, e, &ifn_synthetic_executor);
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
    return ifn_infer_request_build(s, in, c, &r, NULL, (ifn_infer_input_limits){1, 256},
                                   sizeof(ifn_infer_request) - 1,
                                   ifn_synthetic_encode) == IFN_INVALID_ARGUMENT &&
           !r && ifn_infer_request_create_tokens(s, in, c, 0, &r, NULL) == IFN_INVALID_ARGUMENT &&
           !r &&
           ifn_infer_request_create_tokens(s, in, c, UINT32_MAX, &r, NULL) ==
               IFN_INVALID_ARGUMENT &&
           !r;
}
