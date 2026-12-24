/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_mini.h"
#include "file_map.h"
#include "mini_geometry.h"
#include "sha256.h"
#include <stdio.h>

static const char *const ifn_infer_vision_hashes[] = {
    "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2",
    "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
    "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"};

void ifn_infer_vision_identity(ifn_sha256 *identity) {
    (void)ifn_sha256_update(identity, IFN_INFER_VISION_FP32_V1, sizeof IFN_INFER_VISION_FP32_V1);
    for (unsigned i = 0; i < 3; ++i)
        (void)ifn_sha256_update(identity, ifn_infer_vision_hashes[i], 64);
}

static ifn_status ifn_infer_vision_defaults(ifn_infer_vision_model_v1 *out, ifn_infer_error_v1 *e) {
    if (!out || out->hdr.struct_size < sizeof *out ||
        out->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE,
                               "invalid vision options");
    uint32_t capacity = out->hdr.struct_size;
    IFN_INFER_INIT(*out);
    out->hdr.struct_size = capacity;
    out->max_images = 1;
    out->max_image_tokens = IFN_INFER_VISION_DEFAULT_CELLS;
    out->numerical_profile = ifn_infer_text(IFN_INFER_VISION_FP32_V1);
    out->processor_profile = ifn_infer_text(IFN_INFER_VISION_PROCESSOR_V1);
    out->config_sha256 = ifn_infer_text(ifn_infer_vision_hashes[0]);
    out->processor_sha256 = ifn_infer_text(ifn_infer_vision_hashes[1]);
    out->template_sha256 = ifn_infer_text(ifn_infer_vision_hashes[2]);
    return ifn_infer_error(e, IFN_OK, 0, NULL);
}

ifn_status ifn_infer_vision_options(const ifn_infer_vision_model_v1 *v, size_t *tokens) {
    ifn_status rc = ifn_infer_input(v, sizeof *v);
    if (rc)
        return rc;
    if (v->reserved || (!v->max_images || v->max_images > IFN_VISION_REQUEST_IMAGES) ||
        !v->max_image_tokens || v->max_image_tokens > IFN_INFER_VISION_MAX_CELLS)
        return IFN_INVALID_ARGUMENT;
    if (!ifn_infer_equal(v->numerical_profile, IFN_INFER_VISION_FP32_V1) ||
        !ifn_infer_equal(v->processor_profile, IFN_INFER_VISION_PROCESSOR_V1))
        return IFN_UNSUPPORTED;
    ifn_infer_bytes hashes[] = {v->config_sha256, v->processor_sha256, v->template_sha256};
    for (unsigned i = 0; i < 3; ++i)
        if (!ifn_infer_equal(hashes[i], ifn_infer_vision_hashes[i]))
            return IFN_UNSUPPORTED;
    *tokens = (size_t)v->max_image_tokens;
    return IFN_OK;
}

ifn_status ifn_infer_vision_verify(const ifn_infer_source_v1 *source, const ifn_options *a) {
    const char *names[] = {"config.json", "processor_config.json", "chat_template.jinja"};
    for (unsigned i = 0; i < 3; ++i) {
        char path[4096];
        int n = snprintf(path, sizeof path, "%.*s/%s", (int)source->directory.bytes,
                         (const char *)source->directory.data, names[i]);
        if (n < 0 || (size_t)n >= sizeof path)
            return IFN_LIMIT;
        ifn_file_map map = {0};
        ifn_status rc = ifn_file_map_open(path, 1, 1024 * 1024, a, &map);
        if (rc)
            return rc;
        unsigned char actual[32], expected[32];
        ifn_sha256 sha;
        ifn_sha256_init(&sha);
        (void)ifn_sha256_update(&sha, map.data, map.size);
        ifn_sha256_final(&sha, actual);
        ifn_file_map_close(&map);
        if (!ifn_sha256_unhex(ifn_infer_vision_hashes[i], 64, expected) ||
            memcmp(actual, expected, 32))
            return ifn_error(IFN_FORMAT, "vision metadata checksum mismatch");
    }
    return IFN_OK;
}

/* Extents are validated before memcpy, including strided future-sized records. */
static ifn_status ifn_infer_vision_record(ifn_infer_array a, size_t index, void *out, size_t n) {
    if (index >= a.count || !a.data || a.reserved || a.stride < n ||
        a.stride > IFN_INFER_RECORD_MAX_BYTES)
        return IFN_INVALID_ARGUMENT;
    const unsigned char *row = (const unsigned char *)a.data + index * a.stride;
    ifn_infer_in h;
    memcpy(&h, row, sizeof h);
    if (h.struct_size > a.stride)
        return IFN_INVALID_ARGUMENT;
    ifn_status rc = ifn_infer_input(row, n);
    if (!rc)
        memcpy(out, row, n);
    return rc;
}

typedef struct {
    ifn_vision_pixels pixels[IFN_VISION_REQUEST_IMAGES];
    ifn_vision_plan plans[IFN_VISION_REQUEST_IMAGES];
    ifn_vision_span spans[IFN_VISION_REQUEST_IMAGES];
    size_t count, tokens, bytes;
} ifn_infer_vision_layout;

static ifn_status ifn_infer_vision_validate(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                            const ifn_infer_request_config_v1 *c,
                                            const ifn_infer_image_input_v1 *v,
                                            ifn_infer_vision_layout *layout) {
    ifn_status rc = ifn_infer_input(v, sizeof *v);
    if (rc)
        return rc;
    ifn_infer_image_input_v1 owned_view;
    memcpy(&owned_view, v, sizeof owned_view);
    v = &owned_view;
    if (!ifn_infer_mini_owner(s->model)->vision_tokens || !ifn_infer_mini_owner(s->model)->vision ||
        ifn_infer_mini_lane(s)->config.use_graphs || ifn_infer_batch_profile_kind(s) ||
        c->cache_scope.bytes ||
        (c->required_features & (IFN_INFER_CAP_PREFIX_CACHE | IFN_INFER_CAP_SPECULATION)))
        return IFN_UNSUPPORTED;
    if (in->kind != IFN_INPUT_TOKENS || in->text.bytes || in->text.data ||
        ifn_infer_no_extensions(in->messages) || !in->tokens || !in->token_count ||
        c->output_kind == IFN_OUTPUT_TEXT)
        return IFN_INVALID_ARGUMENT;
    if (!v->images.count || v->images.count > ifn_infer_mini_owner(s->model)->vision_images ||
        v->images.count != v->spans.count)
        return IFN_INVALID_ARGUMENT;
    layout->count = (size_t)v->images.count;
    size_t cells[IFN_VISION_REQUEST_IMAGES];
    for (size_t i = 0; i < layout->count; ++i) {
        ifn_infer_image_v1 image = {0};
        ifn_infer_image_span_v1 place = {0};
        rc = ifn_infer_vision_record(v->images, i, &image, sizeof image);
        if (!rc)
            rc = ifn_infer_vision_record(v->spans, i, &place, sizeof place);
        if (rc)
            return rc;
        if (image.reserved || place.reserved || place.image_index >= layout->count ||
            image.pixels.bytes > SIZE_MAX || image.row_stride > SIZE_MAX ||
            place.first_token > SIZE_MAX || place.token_count > SIZE_MAX)
            return IFN_INVALID_ARGUMENT;
        layout->pixels[i] =
            (ifn_vision_pixels){image.pixels.data, (size_t)image.pixels.bytes, image.width,
                                image.height,      (size_t)image.row_stride,   image.pixel_format};
        ifn_vision_plan *plan = &layout->plans[i];
        if (layout->tokens == ifn_infer_mini_owner(s->model)->vision_tokens)
            return IFN_LIMIT;
        rc = ifn_vision_plan_pixels(&layout->pixels[i],
                                    ifn_infer_mini_owner(s->model)->vision_tokens - layout->tokens,
                                    plan);
        if (rc)
            return rc;
        cells[i] = plan->tokens;
        layout->tokens += plan->tokens;
        if (!ifn_size_add(layout->bytes, plan->pixel_bytes, &layout->bytes))
            return IFN_LIMIT;
        layout->spans[i] = (ifn_vision_span){(size_t)place.first_token, (size_t)place.token_count,
                                             place.image_index};
    }
    if (in->token_count > ifn_infer_mini_lane(s)->config.context_tokens ||
        c->max_output_tokens > ifn_infer_mini_lane(s)->config.context_tokens - in->token_count)
        return IFN_INFER_CONTEXT_LIMIT;
    for (size_t i = 0; i < in->token_count; ++i)
        if (in->tokens[i] < 0 || in->tokens[i] >= IFN_INKLING_VOCAB)
            return IFN_INVALID_ARGUMENT;
    return ifn_vision_validate_spans(in->tokens, (size_t)in->token_count, layout->spans,
                                     layout->count, cells, layout->count);
}

static ifn_status ifn_infer_vision_find(const ifn_infer_request_config_v1 *c,
                                        const ifn_infer_image_input_v1 **out) {
    *out = NULL;
    if (c->extensions.reserved || c->extensions.count > 2 ||
        (c->extensions.count &&
         (!c->extensions.data || c->extensions.stride < sizeof(ifn_infer_extension_v1) ||
          c->extensions.stride > IFN_INFER_RECORD_MAX_BYTES)))
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < c->extensions.count; ++i) {
        const unsigned char *p =
            (const unsigned char *)c->extensions.data + i * c->extensions.stride;
        ifn_infer_extension_v1 ext;
        memcpy(&ext, p, sizeof ext);
        if (ext.hdr.struct_size > c->extensions.stride || ifn_infer_input(p, sizeof ext))
            return IFN_INVALID_ARGUMENT;
        if (ext.id != IFN_INFER_EXT_IMAGE_INPUT)
            continue; /* Existing request-option validator checks other extensions. */
        if (*out || ext.version != 1 || !ext.payload ||
            ext.payload_bytes < sizeof(ifn_infer_image_input_v1) ||
            ext.payload_bytes > IFN_INFER_RECORD_MAX_BYTES)
            return IFN_INVALID_ARGUMENT;
        ifn_infer_in h;
        memcpy(&h, ext.payload, sizeof h);
        if (h.struct_size > ext.payload_bytes)
            return IFN_INVALID_ARGUMENT;
        *out = ext.payload;
    }
    return IFN_OK;
}

ifn_status ifn_infer_vision_create(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                   const ifn_infer_request_config_v1 *c) {
    const ifn_infer_image_input_v1 *v;
    ifn_status rc = ifn_infer_vision_find(c, &v);
    if (rc)
        return rc;
    if (!v) {
        if (c->required_features & IFN_INFER_CAP_IMAGE_INPUT)
            return IFN_UNSUPPORTED;
        size_t zero = 0;
        return ifn_vision_validate_spans(r->tokens, r->token_count, NULL, 0, &zero, 0);
    }
    ifn_infer_mini_request *request = (ifn_infer_mini_request *)r;
    if (request->input.decode.draft_tokens || request->input.decode.adaptive ||
        request->input.decode.prompt_lookup || r->batch_profile)
        return IFN_UNSUPPORTED;
    ifn_infer_vision_layout layout = {0};
    rc = ifn_infer_vision_validate(r->session, in, c, v, &layout);
    if (rc)
        return rc;
    r->input_storage = ifn_infer_alloc(&r->allocator, layout.bytes);
    if (!r->input_storage)
        return IFN_OUT_OF_MEMORY;
    request->vision.encoder = ifn_infer_mini_owner(r->session->model)->vision;
    request->vision.image_count = layout.count;
    float *pixels = r->input_storage;
    for (size_t i = 0; i < layout.count; ++i) {
        ifn_vision_span span = layout.spans[i];
        const ifn_vision_plan *plan = &layout.plans[span.image];
        rc = ifn_vision_preprocess(&layout.pixels[span.image], plan->tokens, pixels, plan->floats);
        if (rc)
            return rc;
        span.image = i;
        request->vision.images[i] =
            (ifn_vision_request_image){pixels, plan->rows, plan->cols, plan->floats, span};
        pixels += plan->floats;
    }
    request->has_image = true;
    return IFN_OK;
}

static ifn_status ifn_infer_vision_capabilities(ifn_infer_session *s,
                                                ifn_infer_vision_capabilities_v1 *out,
                                                ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_infer_vision_capabilities_v1 v = {0};
    v.enabled = s->state == IFN_HANDLE_READY && ifn_infer_mini_owner(s->model)->vision &&
                !ifn_infer_mini_lane(s)->config.use_graphs && !ifn_infer_batch_profile_kind(s);
    v.max_images = v.enabled ? (uint32_t)ifn_infer_mini_owner(s->model)->vision_images : 0;
    v.max_image_tokens = v.enabled ? ifn_infer_mini_owner(s->model)->vision_tokens : 0;
    v.pixel_formats = (1u << IFN_INFER_IMAGE_RGB8) | (1u << IFN_INFER_IMAGE_RGBA8);
    v.context_tokens = ifn_infer_mini_lane(s)->config.context_tokens;
    v.numerical_profile = ifn_infer_text(IFN_INFER_VISION_FP32_V1);
    v.processor_profile = ifn_infer_text(IFN_INFER_VISION_PROCESSOR_V1);
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_infer_native_error(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_infer_vision_plan(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                        const ifn_infer_request_config_v1 *c,
                                        ifn_infer_vision_plan_v1 *out, ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (!rc)
        rc = ifn_infer_input(c, sizeof *c);
    ifn_infer_inkling_request temporary = {0};
    temporary.base.session = s;
    /* The authoritative request validator is shared: it also checks all options,
     * unknown extensions, incompatible arithmetic and output bounds, without allocation. */
    ifn_chat_options chat;
    if (!rc) {
        ifn_infer_inkling_policy io = ifn_infer_mini_policy(s);
        rc = ifn_infer_request_options(&temporary.base, c, &chat, &io);
    }
    const ifn_infer_image_input_v1 *v = NULL;
    if (!rc)
        rc = ifn_infer_vision_find(c, &v);
    ifn_infer_vision_layout layout = {0};
    if (!rc)
        rc = v ? ifn_infer_vision_validate(s, in, c, v, &layout) : IFN_INVALID_ARGUMENT;
    ifn_infer_vision_plan_v1 result = {0};
    if (!rc) {
        result.image_tokens = layout.tokens;
        result.prompt_tokens = in->token_count;
        result.canonical_pixel_bytes = layout.bytes;
        /* Request-owned canonical pixels + runtime's owned feature attachment.
         * Normal request/token/ring budget stays in the existing session plan. */
        result.additional_owned_host_bytes = layout.bytes + layout.tokens * 2304 * 4 + 256;
        rc = ifn_infer_output(out, &result, sizeof result);
    }
    ifn_infer_unlock(&s->busy);
    return ifn_infer_native_error(e, rc, IFN_STAGE_VALIDATE);
}

const ifn_infer_vision_api_v1 ifn_infer_vision_api = {sizeof(ifn_infer_vision_api_v1),
                                                      1,
                                                      {0, 0},
                                                      ifn_infer_vision_defaults,
                                                      ifn_infer_vision_capabilities,
                                                      ifn_infer_vision_plan};
