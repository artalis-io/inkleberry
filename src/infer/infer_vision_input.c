/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_vision_input.h"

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
    size_t count, tokens, bytes, host;
} ifn_infer_vision_layout;

static ifn_status ifn_infer_vision_validate(const ifn_infer_vision_policy *policy,
                                            const ifn_infer_input_v1 *in,
                                            const ifn_infer_request_config_v1 *c,
                                            const ifn_infer_image_input_v1 *v,
                                            ifn_infer_vision_layout *layout) {
    ifn_status rc = ifn_infer_input(v, sizeof *v);
    if (rc)
        return rc;
    ifn_infer_image_input_v1 owned_view;
    memcpy(&owned_view, v, sizeof owned_view);
    v = &owned_view;
    if (!policy->enabled || !policy->max_cells || !policy->geometry.width || !policy->vocabulary ||
        c->cache_scope.bytes ||
        (c->required_features & (IFN_INFER_CAP_PREFIX_CACHE | IFN_INFER_CAP_SPECULATION)))
        return IFN_UNSUPPORTED;
    if (in->kind != IFN_INPUT_TOKENS || in->text.bytes || in->text.data ||
        ifn_infer_no_extensions(in->messages) || !in->tokens || !in->token_count ||
        in->token_count > SIZE_MAX / sizeof *in->tokens || c->output_kind == IFN_OUTPUT_TEXT)
        return IFN_INVALID_ARGUMENT;
    if (!v->images.count || v->images.count > IFN_VISION_REQUEST_IMAGES ||
        v->images.count > policy->max_images || v->images.count != v->spans.count)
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
        if (layout->tokens == policy->max_cells)
            return IFN_LIMIT;
        rc = ifn_vision_plan_pixels(&layout->pixels[i], policy->max_cells - layout->tokens, plan);
        if (rc)
            return rc;
        cells[i] = plan->tokens;
        layout->tokens += plan->tokens;
        if (!ifn_size_add(layout->bytes, plan->pixel_bytes, &layout->bytes))
            return IFN_LIMIT;
        layout->spans[i] = (ifn_vision_span){(size_t)place.first_token, (size_t)place.token_count,
                                             place.image_index};
    }
    if (in->token_count > policy->context_tokens ||
        c->max_output_tokens > policy->context_tokens - in->token_count)
        return IFN_INFER_CONTEXT_LIMIT;
    for (size_t i = 0; i < in->token_count; ++i)
        if (in->tokens[i] < 0 || (uint32_t)in->tokens[i] >= policy->vocabulary)
            return IFN_INVALID_ARGUMENT;
    rc = ifn_vision_validate_spans(in->tokens, (size_t)in->token_count, layout->spans,
                                   layout->count, cells, layout->count);
    if (rc)
        return rc;
    size_t features;
    if (!ifn_vision_feature_bytes(policy->geometry, layout->tokens, sizeof(float), &features) ||
        !ifn_size_add(layout->bytes, features, &layout->host) ||
        !ifn_size_add(layout->host, 256, &layout->host))
        return IFN_LIMIT;
    return IFN_OK;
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

ifn_status ifn_infer_vision_measure(const ifn_infer_vision_policy *policy,
                                    const ifn_infer_input_v1 *in,
                                    const ifn_infer_request_config_v1 *c,
                                    ifn_infer_vision_plan_v1 *out) {
    if (!policy || !in || !c || !out)
        return IFN_INVALID_ARGUMENT;
    const ifn_infer_image_input_v1 *v = NULL;
    ifn_status rc = ifn_infer_vision_find(c, &v);
    ifn_infer_vision_layout layout = {0};
    if (!rc)
        rc = v ? ifn_infer_vision_validate(policy, in, c, v, &layout) : IFN_INVALID_ARGUMENT;
    if (rc)
        return rc;
    ifn_infer_vision_plan_v1 result = {0};
    result.image_tokens = layout.tokens;
    result.prompt_tokens = in->token_count;
    result.canonical_pixel_bytes = layout.bytes;
    result.additional_owned_host_bytes = layout.host;
    return ifn_infer_output(out, &result, sizeof result);
}

ifn_status ifn_infer_vision_attach(const ifn_infer_vision_policy *policy, ifn_infer_request *r,
                                   const ifn_infer_input_v1 *in,
                                   const ifn_infer_request_config_v1 *c,
                                   ifn_vision_request_image images[IFN_VISION_REQUEST_IMAGES],
                                   size_t *count, size_t *storage_bytes) {
    if (!policy || !r || !in || !c || !images || !count || r->input_storage)
        return IFN_INVALID_ARGUMENT;
    *count = 0;
    if (storage_bytes)
        *storage_bytes = 0;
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
    ifn_infer_vision_layout layout = {0};
    rc = ifn_infer_vision_validate(policy, in, c, v, &layout);
    if (rc)
        return rc;
    float *storage = ifn_infer_alloc(&r->allocator, storage_bytes ? layout.host : layout.bytes);
    if (!storage)
        return IFN_OUT_OF_MEMORY;
    ifn_vision_request_image views[IFN_VISION_REQUEST_IMAGES] = {0};
    float *pixels = storage;
    for (size_t i = 0; i < layout.count; i++) {
        ifn_vision_span span = layout.spans[i];
        const ifn_vision_plan *plan = &layout.plans[span.image];
        rc = ifn_vision_preprocess(&layout.pixels[span.image], plan->tokens, pixels, plan->floats);
        if (rc) {
            ifn_infer_free(&r->allocator, storage);
            return rc;
        }
        span.image = i;
        views[i] = (ifn_vision_request_image){pixels, plan->rows, plan->cols, plan->floats, span};
        pixels += plan->floats;
    }
    memcpy(images, views, layout.count * sizeof *views);
    r->input_storage = storage;
    if (storage_bytes)
        *storage_bytes = layout.host;
    *count = layout.count;
    return IFN_OK;
}
