/* SPDX-License-Identifier: Apache-2.0 */
/* Opt-in Linux qualification provider. Shared ABI handles are first members.
 * Keep CUDA, staging and the research forward out of the request protocol. */
#include "infer_lifecycle.h"
#include "infer_inkling_io.h"
#include "internal.h"
#include "sha256.h"
#include "vision_input.h"
#include "small/geometry.h"
#include "worker.h"
#include "small/small_checkpoint.h"

#define IFN_SMALL_CAPS                                                                             \
    (IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_TEXT_CHAT |               \
     IFN_INFER_CAP_REASONING_OUTPUT | IFN_INFER_CAP_REASONING_HISTORY |                            \
     IFN_INFER_CAP_MEMORY_PLAN | IFN_INFER_CAP_PREFILL_PROGRESS)
static const char ifn_profile[] = "small-bf16-nvfp4x4-review-v1";
static const char ifn_weights[] = "small-nvfp4-mxfp8-885d78bf";
static atomic_flag ifn_owner = ATOMIC_FLAG_INIT;

typedef struct {
    ifn_infer_model base;
    ifn_tokenizer *tokenizer;
    char artifact_fingerprint[65];
    ifn_small_mapped mapping;
    char devices[IFN_SMALL_DEVICE_NAMES];
    bool parallel;
#ifdef IFN_SMALL_VISION
    size_t cells;
#endif
} ifn_small_model;

typedef struct {
    ifn_infer_session base;
    ifn_small_worker *worker;
    ifn_small_plan plan;
    bool reserved;
} ifn_small_session;

static ifn_status ifn_reply(ifn_infer_error_v1 *err, ifn_status rc, uint32_t stage) {
    return ifn_infer_error(err, rc, stage, rc ? ifn_status_string(rc) : NULL);
}

#ifdef IFN_SMALL_VISION
#include "small/vision.h"
#define IFN_SMALL_COMPILED (IFN_SMALL_CAPS | IFN_INFER_CAP_IMAGE_INPUT)
#else
typedef ifn_infer_inkling_request ifn_small_request_owner;
#define IFN_SMALL_COMPILED IFN_SMALL_CAPS
#endif

static uint64_t ifn_small_features(const ifn_infer_model *model) {
#ifdef IFN_SMALL_VISION
    if (((const ifn_small_model *)model)->cells)
        return IFN_SMALL_COMPILED;
#else
    (void)model;
#endif
    return IFN_SMALL_CAPS;
}

static ifn_status ifn_backend(ifn_infer_backend_info_v1 *out, ifn_infer_error_v1 *e) {
    ifn_infer_backend_info_v1 v = {.backend_id =
                                       ifn_infer_text("artalis.inkleberry.small.experimental"),
                                   .engine_revision = ifn_infer_text(ifn_profile),
                                   .compiled_features = IFN_SMALL_COMPILED,
                                   .pointer_bits = 64,
                                   .limit_scope = IFN_LIMIT_PROVIDER_PROCESS,
                                   .max_prepared_sessions = 1,
                                   .max_active_runs = 1};
    return ifn_reply(e, ifn_infer_output(out, &v, sizeof v), IFN_STAGE_VALIDATE);
}

static ifn_status ifn_defaults(uint32_t kind, void *out, ifn_infer_error_v1 *e) {
    ifn_status rc = ifn_infer_defaults(kind, out, e);
    if (rc)
        return rc;
    if (kind == IFN_DEFAULT_MODEL) {
        ifn_infer_model_config_v1 *c = out;
        c->device_id = ifn_infer_text("0,1");
        c->weight_profile = ifn_infer_text(ifn_weights);
    } else if (kind == IFN_DEFAULT_SESSION) {
        ifn_infer_session_config_v1 *c = out;
        c->execution_profile = ifn_infer_text(ifn_profile);
        c->context_tokens = IFN_SMALL_INPUT_LIMIT + IFN_SMALL_OUTPUT_LIMIT;
    }
    return IFN_OK;
}

static ifn_status ifn_model_new(const ifn_infer_model_config_v1 *c, ifn_infer_model **out,
                                ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (!out || rc)
        return ifn_reply(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    uint64_t supported = IFN_SMALL_CAPS;
#ifdef IFN_SMALL_VISION
    size_t cells = 0;
    rc = ifn_small_image_options(c->extensions, &cells);
    if (cells)
        supported = IFN_SMALL_COMPILED;
#else
    rc = ifn_infer_no_extensions(c->extensions);
#endif
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
    if (!ifn_infer_equal(c->weight_profile, ifn_weights) || c->required_features & ~supported)
        return ifn_reply(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    if (c->max_owned_host_bytes < sizeof(ifn_small_model))
        return ifn_reply(e, IFN_LIMIT, IFN_STAGE_VALIDATE);
    ifn_options a;
    rc = ifn_infer_resolve_allocator(c->allocator, &a);
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
    char devices[IFN_SMALL_DEVICE_NAMES] = {0};
    rc = ifn_small_worker_devices(devices);
    if (rc || (!ifn_infer_equal(c->device_id, "0,1") && !ifn_infer_equal(c->device_id, devices)))
        return ifn_reply(e, rc ? rc : IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    ifn_infer_model *base;
    rc = ifn_infer_allocate_model(c, &a, sizeof(ifn_small_model), &base);
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_LOAD);
    ifn_small_model *m = (ifn_small_model *)base;
#ifdef IFN_SMALL_VISION
    m->cells = cells;
#endif
    memcpy(m->devices, devices, sizeof devices);
    m->parallel = !c->allocator.allocate && c->max_owned_host_bytes == UINT64_MAX;
    *out = base;
    return ifn_reply(e, IFN_OK, 0);
}

static ifn_status ifn_source(const ifn_infer_source_v1 *src) {
    ifn_status rc = ifn_infer_input(src, sizeof *src);
    if (rc)
        return rc;
    if (!ifn_infer_equal(src->format_id, "inkling-safetensors"))
        return IFN_UNSUPPORTED;
    return !ifn_infer_span(src->directory, 4000) || !src->directory.bytes ||
                   memchr(src->directory.data, 0, src->directory.bytes)
               ? IFN_INVALID_ARGUMENT
               : IFN_OK;
}

static ifn_status ifn_model_plan_small(ifn_infer_model *m, const ifn_infer_source_v1 *src,
                                       ifn_infer_memory_plan_v1 *out, ifn_infer_error_v1 *e) {
    ifn_status rc = m ? ifn_source(src) : IFN_INVALID_ARGUMENT;
    ifn_infer_memory_plan_v1 v = {.unknown_fields = IFN_INFER_MEMORY_UNKNOWN_HOST};
    size_t n;
    const ifn_small_pin *pins = ifn_small_checkpoint_pins(&n);
    for (size_t i = 0; i < n; ++i)
        if (pins[i].shard)
            v.mapped_file_bytes += pins[i].bytes;
    return ifn_reply(e, rc ? rc : ifn_infer_output(out, &v, sizeof v), IFN_STAGE_VALIDATE);
}

static ifn_status ifn_load_small(ifn_infer_model *m, const ifn_infer_source_v1 *src,
                                 ifn_infer_error_v1 *e) {
    ifn_status rc = m ? ifn_source(src) : IFN_INVALID_ARGUMENT;
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&m->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_LOAD);
    if (m->state != IFN_HANDLE_CREATED)
        rc = IFN_INFER_INVALID_STATE;
    else {
        ifn_small_model *owner = (ifn_small_model *)m;
        char root[4096], path[4096];
        memcpy(root, src->directory.data, src->directory.bytes);
        root[src->directory.bytes] = 0;
        memcpy(path, root, src->directory.bytes);
        memcpy(path + src->directory.bytes, "/tokenizer.json", sizeof "/tokenizer.json");
        size_t n;
        const ifn_small_pin *pins = ifn_small_checkpoint_pins(&n);
        unsigned char digest[32];
        if (n != 28 || strcmp(pins[2].name, "tokenizer.json") ||
            !ifn_sha256_unhex(pins[2].digest, 64, digest))
            rc = IFN_FORMAT;
        if (!rc)
            rc = ifn_tokenizer_open_verified(path, &m->allocator, digest, &owner->tokenizer);
        if (!rc)
            rc = ifn_small_map(&owner->mapping, root, owner->parallel ? NULL : &m->allocator);
        if (!rc) {
            ifn_sha256 hash;
            ifn_sha256_init(&hash);
            for (size_t i = 0; i < n; ++i)
                (void)ifn_sha256_update(&hash, pins[i].digest, 64);
#ifdef IFN_SMALL_VISION
            if (owner->cells)
                rc = ifn_small_check_image(owner, root, &hash);
#endif
            if (!rc) {
                ifn_sha256_final(&hash, digest);
                ifn_sha256_hex(digest, owner->artifact_fingerprint);
            }
        }
        m->state = rc ? IFN_HANDLE_FAILED : IFN_HANDLE_READY;
    }
    ifn_infer_unlock(&m->busy);
    return ifn_reply(e, rc, IFN_STAGE_LOAD);
}

static ifn_status ifn_info_small(ifn_infer_model *m, ifn_infer_model_info_v1 *out,
                                 ifn_infer_error_v1 *e) {
    if (!m)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&m->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_model_info_v1 v = {
        .state = m->state,
        .max_prepared_sessions = 1,
        .supported_features = IFN_SMALL_COMPILED,
        .enabled_features = m->state == IFN_HANDLE_READY ? ifn_small_features(m) : 0,
        .max_context_tokens = IFN_SMALL_INPUT_LIMIT + IFN_SMALL_OUTPUT_LIMIT,
        .max_messages = 1024,
        .max_input_bytes = IFN_INFER_MAX_INPUT,
        .max_stops = 8,
        .max_stop_bytes = 64,
        .max_event_bytes = 65536,
        .model_id = ifn_infer_text("Inkling-2-Small"),
        .resolved_weight_profile = ifn_infer_text(ifn_weights),
        .resolved_device_id = ifn_infer_text(((ifn_small_model *)m)->devices)};
    if (m->state == IFN_HANDLE_READY) {
        v.fingerprint_verified = 1;
        v.artifact_fingerprint = ifn_infer_text(((ifn_small_model *)m)->artifact_fingerprint);
        size_t n;
        const ifn_small_pin *pins = ifn_small_checkpoint_pins(&n);
        v.tokenizer_id = ifn_infer_text(pins[2].digest);
        v.template_id = ifn_infer_text(pins[3].digest);
    }
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&m->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_small_model_cleanup(ifn_infer_model *m) {
    ifn_small_unmap(&((ifn_small_model *)m)->mapping);
    ifn_tokenizer_close(((ifn_small_model *)m)->tokenizer);
    return IFN_OK;
}

static ifn_status ifn_close_small(ifn_infer_model **p, ifn_infer_error_v1 *e) {
    return ifn_infer_release_model(p, e, ifn_small_model_cleanup);
}

static ifn_status ifn_new_lane(ifn_infer_model *m, const ifn_infer_session_config_v1 *c,
                               ifn_infer_session **out, ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (!m || !out || rc)
        return ifn_reply(e, rc ? rc : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (ifn_infer_no_extensions(c->extensions) ||
        !ifn_infer_equal(c->execution_profile, ifn_profile))
        return ifn_reply(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    ifn_small_plan plan;
    rc = ifn_small_worker_plan(&plan);
#ifdef IFN_SMALL_VISION
    if (!rc)
        rc = ifn_small_image_budget(((ifn_small_model *)m)->cells, &plan);
#endif
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
    size_t peak, host;
    if (!ifn_size_add(plan.peak.device[0], plan.peak.device[1], &peak) ||
        !ifn_size_add(plan.peak.host, sizeof(ifn_small_session), &host))
        return ifn_reply(e, IFN_LIMIT, IFN_STAGE_VALIDATE);
    if (c->context_tokens < 2 ||
        c->context_tokens > IFN_SMALL_INPUT_LIMIT + IFN_SMALL_OUTPUT_LIMIT ||
        peak > c->max_owned_device_bytes || peak > m->device_budget ||
        host > c->max_owned_host_bytes)
        return ifn_reply(e, IFN_LIMIT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&m->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    if (m->state != IFN_HANDLE_READY)
        rc = IFN_INFER_NOT_READY;
    else if (m->children)
        rc = IFN_BUSY;
    else if (host > m->budget.limit - atomic_load(&m->budget.live))
        rc = IFN_LIMIT;
    else {
        ifn_infer_session *base;
        rc = ifn_infer_attach_session_locked(m, c, sizeof(ifn_small_session), &base);
        if (!rc) {
            ((ifn_small_session *)base)->plan = plan;
            base->profile = ifn_profile;
            *out = base;
        }
    }
    ifn_infer_unlock(&m->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_lane_plan(ifn_infer_session *s, ifn_infer_memory_plan_v1 *out,
                                ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    const ifn_small_limits *p = &((ifn_small_session *)s)->plan.peak;
    ifn_infer_memory_plan_v1 v = {.owned_host_bytes = p->host + sizeof(ifn_small_session),
                                  .peak_owned_device_bytes = p->device[0] + p->device[1],
                                  .unknown_fields = IFN_INFER_MEMORY_UNKNOWN_DEVICE |
                                                    IFN_INFER_MEMORY_UNKNOWN_VENDOR};
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_lane_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_PREPARE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_PREPARE);
    ifn_small_session *lane = (ifn_small_session *)s;
    ifn_status rc = IFN_OK;
    if (s->state != IFN_HANDLE_CREATED)
        rc = IFN_INFER_INVALID_STATE;
    else if (!ifn_infer_lock(&ifn_owner))
        rc = IFN_BUSY;
    else {
        lane->reserved = true;
        rc = ifn_small_worker_open(&lane->worker, &((ifn_small_model *)s->model)->mapping,
                                   &lane->plan, &s->allocator);
#ifdef IFN_SMALL_VISION
        size_t cells = ((ifn_small_model *)s->model)->cells;
        if (!rc && cells)
            rc = ifn_small_worker_enable_vision(lane->worker, cells);
#endif
        s->state = rc == IFN_GPU_ERROR ? IFN_HANDLE_POISONED
                   : rc                ? IFN_HANDLE_FAILED
                                       : IFN_HANDLE_READY;
    }
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, IFN_STAGE_PREPARE);
}

static ifn_status ifn_lane_info(ifn_infer_session *s, ifn_infer_session_info_v1 *out,
                                ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_session_info_v1 v = {
        .state = s->state,
        .max_active_runs = 1,
        .context_tokens = s->context_tokens,
        .enabled_features = s->state == IFN_HANDLE_READY ? ifn_small_features(s->model) : 0,
        .resolved_execution_profile = ifn_infer_text(ifn_profile)};
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_lane_clear(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_small_session_cleanup(ifn_infer_session *s, uint32_t previous) {
    ifn_small_session *lane = (ifn_small_session *)s;
    ifn_status rc = ifn_small_worker_close(&lane->worker);
    /* A poisoned worker or uncertain teardown permanently consumes the lease.
     * Retrying close can release the handles but cannot re-admit the GPUs. */
    if (!rc && lane->reserved && previous != IFN_HANDLE_POISONED && previous != IFN_HANDLE_CLOSING)
        ifn_infer_unlock(&ifn_owner);
    return rc;
}

static ifn_status ifn_lane_close(ifn_infer_session **p, ifn_infer_error_v1 *e) {
    return ifn_infer_release_session(p, e, ifn_small_session_cleanup);
}

#ifndef IFN_SMALL_VISION
/* Extensions are rejected before admission. Keep Inkling's reserved
 * placeholder check without constructing a Mini vision owner. */
static ifn_status ifn_small_text_only(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                      const ifn_infer_request_config_v1 *c) {
    (void)in;
    (void)c;
    size_t zero = 0;
    return ifn_vision_validate_spans(r->tokens, r->token_count, NULL, 0, &zero, 0);
}

#endif

static ifn_infer_inkling_policy ifn_small_io(ifn_infer_session *s) {
    return (ifn_infer_inkling_policy){.vocabulary = IFN_SMALL_MODEL_VOCAB,
                                      .tokenizer = ((ifn_small_model *)s->model)->tokenizer,
                                      .features = ifn_small_features(s->model),
#ifdef IFN_SMALL_VISION
                                      .attach = ifn_small_image_attach
#else
                                      .attach = ifn_small_text_only
#endif
    };
}

static ifn_status ifn_small_prepare_input(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                          const ifn_infer_request_config_v1 *c,
                                          ifn_infer_input_limits limits) {
    const ifn_infer_inkling_policy io = ifn_small_io(r->session);
    return ifn_inkling_prepare_input(r, in, c, limits, &io);
}

static ifn_status ifn_small_config(const ifn_infer_request_config_v1 *c) {
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (rc)
        return rc;
    if (c->temperature != 0 || c->cache_scope.bytes || (c->required_features & ~IFN_SMALL_COMPILED))
        return IFN_UNSUPPORTED;
    if (c->max_output_tokens > IFN_SMALL_OUTPUT_LIMIT)
        return IFN_INFER_CONTEXT_LIMIT;
#ifdef IFN_SMALL_VISION
    if (c->extensions.count) {
        ifn_infer_extension_v1 ext;
        if (c->extensions.count != 1 || !c->extensions.data || c->extensions.reserved ||
            c->extensions.stride < sizeof ext || c->extensions.stride > IFN_INFER_RECORD_MAX_BYTES)
            return IFN_INVALID_ARGUMENT;
        memcpy(&ext, c->extensions.data, sizeof ext);
        return ext.id == IFN_INFER_EXT_IMAGE_INPUT ? IFN_OK : IFN_UNSUPPORTED;
    }
#endif
    return ifn_infer_no_extensions(c->extensions);
}

#ifdef IFN_SMALL_VISION
static ifn_status ifn_small_image_plan(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                       const ifn_infer_request_config_v1 *c,
                                       ifn_infer_vision_plan_v1 *out, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (!rc)
        rc = ifn_small_config(c);
    if (!rc && (in->reserved || c->stops.reserved ||
                (!c->stops.count && (c->stops.data || c->stops.stride))))
        rc = IFN_INVALID_ARGUMENT;
    if (!rc && (c->history_policy || c->stops.count))
        rc = IFN_UNSUPPORTED;
    if (!rc && in->token_count > IFN_SMALL_INPUT_LIMIT)
        rc = IFN_INFER_CONTEXT_LIMIT;
    if (!rc) {
        ifn_infer_inkling_request tmp = {0};
        tmp.base.session = s;
        ifn_chat_options chat;
        ifn_infer_inkling_policy io = ifn_small_io(s);
        rc = ifn_infer_request_options(&tmp.base, c, &chat, &io);
    }
    if (!rc) {
        ifn_infer_vision_policy policy = ifn_small_image_policy(s);
        rc = ifn_infer_vision_measure(&policy, in, c, out);
    }
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static const ifn_infer_vision_api_v1 ifn_small_vision_api = {sizeof(ifn_infer_vision_api_v1),
                                                             1,
                                                             {0, 0},
                                                             ifn_small_image_defaults,
                                                             ifn_small_image_caps,
                                                             ifn_small_image_plan};
#endif

static ifn_status ifn_new_request(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                  const ifn_infer_request_config_v1 *c, ifn_infer_request **out,
                                  ifn_infer_error_v1 *e) {
    if (out)
        *out = NULL;
    ifn_status rc = ifn_small_config(c);
    if (rc)
        return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
    return ifn_infer_request_build(
        s, in, c, out, e, (ifn_infer_input_limits){IFN_SMALL_INPUT_LIMIT, IFN_SMALL_MODEL_VOCAB},
        sizeof(ifn_small_request_owner), ifn_small_prepare_input);
}

static ifn_status ifn_small_request_generate(ifn_infer_request *r, ifn_infer_generation *run) {
    ifn_small_worker *w = ((ifn_small_session *)r->session)->worker;
    ifn_status rc = IFN_OK;
    int32_t previous = 0;
    bool advanced = false;
    for (size_t i = 0; i < run->max_output_tokens && !ifn_infer_request_cancelled(r); ++i) {
        int32_t id;
#ifdef IFN_SMALL_VISION
        ifn_small_request_owner *owner = (ifn_small_request_owner *)r;
        if (!i && owner->count) {
            ifn_options staging = IFN_OPTIONS_INIT;
            staging.context = owner;
            staging.allocate = ifn_small_image_allocate;
            staging.release = ifn_small_image_release;
            rc = ifn_small_worker_image(w, run->tokens, run->token_count, owner->images, &staging,
                                        &id, ifn_infer_request_cancelled, r);
        } else
#endif
            rc = ifn_small_worker_step(w, i ? &previous : run->tokens, i ? 1 : run->token_count,
                                       &id, ifn_infer_request_cancelled, r);
        if (rc)
            break;
        advanced = true;
        if (!i)
            ifn_infer_request_prefilled(r, run->token_count);
        if (ifn_infer_request_cancelled(r))
            break;
        if (id == 200006)
            run->eos = true;
        if (!ifn_infer_request_token_event(r, id) || id == 200006)
            break;
        previous = id;
    }
    /* Interrupted forwards have already drained and invalidated both lanes.
     * A fault wins over a racing cancellation, even on the last token. */
    if (!rc && advanced)
        rc = ifn_small_worker_retire(w);
    return rc;
}

static ifn_status ifn_run_small(ifn_infer_request *r, ifn_infer_emit_fn emit, void *ctx,
                                ifn_infer_error_v1 *e) {
    const ifn_infer_executor executor = {.generate = ifn_small_request_generate,
                                         .seal_poisoned = true};
    return ifn_infer_request_execute(r, emit, ctx, e, &executor);
}

#ifdef IFN_SMALL_PAIR_ROWS
#include "batch.h"
#endif

static ifn_status ifn_query_small(uint64_t id, uint32_t version, const void **out,
                                  ifn_infer_error_v1 *e) {
#ifdef IFN_SMALL_VISION
    if (out && id == IFN_INFER_EXT_VISION_API && version <= 1) {
        *out = &ifn_small_vision_api;
        return ifn_reply(e, IFN_OK, 0);
    }
#endif
#ifdef IFN_SMALL_PAIR_ROWS
    if (out && version <= 1) {
        if (id == IFN_INFER_EXT_BATCH_API)
            *out = &ifn_small_batches;
        else if (id == IFN_INFER_EXT_BATCH_REFILL_API)
            *out = &ifn_small_refills;
        else
            *out = NULL;
        return ifn_reply(e, *out ? IFN_OK : IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    }
#else
    (void)id;
    (void)version;
#endif
    if (out)
        *out = NULL;
    return ifn_reply(e, out ? IFN_UNSUPPORTED : IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
}

static const ifn_infer_api_v1 ifn_small_api = {sizeof(ifn_infer_api_v1),
                                               IFN_INFER_ABI_MAJOR,
                                               IFN_INFER_ABI_MINOR,
                                               0,
                                               ifn_backend,
                                               ifn_defaults,
                                               ifn_model_new,
                                               ifn_model_plan_small,
                                               ifn_load_small,
                                               ifn_info_small,
                                               ifn_close_small,
                                               ifn_new_lane,
                                               ifn_lane_plan,
                                               ifn_lane_prepare,
                                               ifn_lane_info,
                                               ifn_lane_clear,
                                               ifn_lane_close,
                                               ifn_new_request,
                                               ifn_run_small,
                                               ifn_infer_request_cancel,
                                               ifn_infer_request_progress,
                                               ifn_infer_request_result,
                                               ifn_infer_request_close,
                                               ifn_query_small};

ifn_status ifn_infer_get_api(uint32_t major, uint32_t minor, const void **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (major != IFN_INFER_ABI_MAJOR || minor > IFN_INFER_ABI_MINOR || sizeof(void *) != 8)
        return IFN_INFER_ABI_MISMATCH;
    *out = &ifn_small_api;
    return IFN_OK;
}
