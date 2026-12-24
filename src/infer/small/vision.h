/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_PROVIDER_VISION_H
#define IFN_SMALL_PROVIDER_VISION_H
#include "infer_vision_input.h"
#include "file_map.h"
#include "vision_model.h"
#include "vision_block_layout.h"
#include <stdio.h>

#define IFN_SMALL_IMAGE_PROFILE "small-vision-native-fp32-v1"
#define IFN_SMALL_IMAGE_GEOMETRY ((ifn_vision_geometry){IFN_SMALL_MODEL_HIDDEN})
static const char ifn_small_processor[] =
    "b326f9a5d49c037c463045bec4d80229f5463048df7d6de95b597667888228ae";

typedef struct {
    ifn_infer_inkling_request input;
    ifn_vision_request_image images[IFN_VISION_REQUEST_IMAGES];
    size_t count;
    void *staging;
    size_t available;
} ifn_small_request_owner;

static ifn_status ifn_small_image_defaults(ifn_infer_vision_model_v1 *out, ifn_infer_error_v1 *e) {
    if (!out || out->hdr.struct_size < sizeof *out ||
        out->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    size_t count;
    const ifn_small_pin *pins = ifn_small_checkpoint_pins(&count);
    if (count != 28 || strcmp(pins[0].name, "config.json") ||
        strcmp(pins[3].name, "chat_template.jinja"))
        return ifn_reply(e, IFN_FORMAT, IFN_STAGE_VALIDATE);
    uint32_t capacity = out->hdr.struct_size;
    IFN_INFER_INIT(*out);
    out->hdr.struct_size = capacity;
    out->max_images = 1;
    out->max_image_tokens = IFN_VISION_SMALL_MAX_CELLS;
    out->numerical_profile = ifn_infer_text(IFN_SMALL_IMAGE_PROFILE);
    out->processor_profile = ifn_infer_text(IFN_INFER_VISION_PROCESSOR_V1);
    out->config_sha256 = ifn_infer_text(pins[0].digest);
    out->processor_sha256 = ifn_infer_text(ifn_small_processor);
    out->template_sha256 = ifn_infer_text(pins[3].digest);
    return ifn_reply(e, IFN_OK, 0);
}

static ifn_status ifn_small_image_options(ifn_infer_array a, size_t *cells) {
    if (!a.count)
        return ifn_infer_no_extensions(a);
    ifn_infer_extension_v1 ext;
    if (a.count != 1 || !a.data || a.reserved || a.stride < sizeof ext ||
        a.stride > IFN_INFER_RECORD_MAX_BYTES)
        return IFN_INVALID_ARGUMENT;
    memcpy(&ext, a.data, sizeof ext);
    if (ext.hdr.struct_size > a.stride || ifn_infer_input(a.data, sizeof ext))
        return IFN_INVALID_ARGUMENT;
    if (ext.id != IFN_INFER_EXT_VISION_MODEL || ext.version != 1)
        return IFN_UNSUPPORTED;
    ifn_infer_vision_model_v1 v, expected;
    if (!ext.payload || ext.payload_bytes < sizeof v ||
        ext.payload_bytes > IFN_INFER_RECORD_MAX_BYTES)
        return IFN_INVALID_ARGUMENT;
    memcpy(&v, ext.payload, sizeof v);
    if (v.hdr.struct_size > ext.payload_bytes || ifn_infer_input(ext.payload, sizeof v) ||
        v.reserved || v.max_images != 1 || !v.max_image_tokens ||
        v.max_image_tokens > IFN_VISION_SMALL_MAX_CELLS)
        return IFN_INVALID_ARGUMENT;
    IFN_INFER_INIT(expected);
    if (ifn_small_image_defaults(&expected, NULL) ||
        !ifn_infer_equal(v.numerical_profile, IFN_SMALL_IMAGE_PROFILE) ||
        !ifn_infer_equal(v.processor_profile, IFN_INFER_VISION_PROCESSOR_V1) ||
        !ifn_infer_equal(v.config_sha256, expected.config_sha256.data) ||
        !ifn_infer_equal(v.processor_sha256, ifn_small_processor) ||
        !ifn_infer_equal(v.template_sha256, expected.template_sha256.data))
        return IFN_UNSUPPORTED;
    *cells = (size_t)v.max_image_tokens;
    return IFN_OK;
}

/* Small mapping already verifies config, template, tokenizer and all 24 shards. */
static ifn_status ifn_small_check_image(ifn_small_model *m, const char *root,
                                        ifn_sha256 *identity) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/processor_config.json", root);
    if (n < 0 || (size_t)n >= sizeof path)
        return IFN_LIMIT;
    ifn_file_map map = {0};
    ifn_status rc = ifn_file_map_open(path, 1, 1u << 20, &m->base.allocator, &map);
    if (rc)
        return rc;
    unsigned char hash[32], expected[32];
    bool verified = ifn_sha256_hash(map.data, map.size, hash) &&
                    ifn_sha256_unhex(ifn_small_processor, 64, expected) &&
                    !memcmp(hash, expected, 32);
    ifn_file_map_close(&map);
    if (!verified)
        return IFN_FORMAT;
    ifn_vision_weights binding;
    rc = ifn_vision_bind_weights(IFN_SMALL_IMAGE_GEOMETRY,
                                 m->mapping.shard[IFN_SMALL_MODEL_SHARDS - 1], &binding);
    if (rc)
        return rc;
    if (!ifn_sha256_update(identity, IFN_SMALL_IMAGE_PROFILE, sizeof IFN_SMALL_IMAGE_PROFILE) ||
        !ifn_sha256_update(identity, ifn_small_processor, 64))
        return IFN_LIMIT;
    return IFN_OK;
}

static ifn_status ifn_small_image_budget(size_t cells, ifn_small_plan *plan) {
    if (!cells)
        return IFN_OK;
    size_t host, device;
    ifn_status rc = ifn_vision_plan_encoder(IFN_SMALL_IMAGE_GEOMETRY, cells, &host, &device);
    if (rc)
        return rc;
    if (!ifn_size_add(plan->peak.device[0], device, &plan->peak.device[0]) ||
        !ifn_size_add(plan->peak.host, host, &plan->peak.host))
        return IFN_LIMIT;
    return IFN_OK;
}

static ifn_infer_vision_policy ifn_small_image_policy(ifn_infer_session *s) {
    size_t cells = ((ifn_small_model *)s->model)->cells;
    return (ifn_infer_vision_policy){IFN_SMALL_IMAGE_GEOMETRY,
                                     1,
                                     cells,
                                     s->context_tokens,
                                     IFN_SMALL_MODEL_VOCAB,
                                     cells && s->state == IFN_HANDLE_READY};
}

static ifn_status ifn_small_image_caps(ifn_infer_session *s, ifn_infer_vision_capabilities_v1 *out,
                                       ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_reply(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_infer_lock(&s->busy))
        return ifn_reply(e, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_vision_policy p = ifn_small_image_policy(s);
    ifn_infer_vision_capabilities_v1 v = {
        .enabled = p.enabled,
        .max_images = p.enabled ? 1 : 0,
        .max_image_tokens = p.enabled ? p.max_cells : 0,
        .context_tokens = s->context_tokens,
        .pixel_formats = (1u << IFN_INFER_IMAGE_RGB8) | (1u << IFN_INFER_IMAGE_RGBA8),
        .numerical_profile = ifn_infer_text(IFN_SMALL_IMAGE_PROFILE),
        .processor_profile = ifn_infer_text(IFN_INFER_VISION_PROCESSOR_V1)};
    ifn_status rc = ifn_infer_output(out, &v, sizeof v);
    ifn_infer_unlock(&s->busy);
    return ifn_reply(e, rc, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_small_image_attach(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                         const ifn_infer_request_config_v1 *c) {
    ifn_small_request_owner *owner = (ifn_small_request_owner *)r;
    ifn_infer_vision_policy p = ifn_small_image_policy(r->session);
    size_t bytes;
    ifn_status rc = ifn_infer_vision_attach(&p, r, in, c, owner->images, &owner->count, &bytes);
    if (!rc && owner->count) {
        size_t used;
        if (!ifn_size_mul(owner->images[0].count, sizeof(float), &used) || used > bytes ||
            used % _Alignof(max_align_t))
            return IFN_LIMIT;
        owner->staging = (unsigned char *)r->input_storage + used;
        owner->available = bytes - used;
    }
    return rc;
}

/* The synchronous handoff takes one allocation. Request close releases
 * the entire buffer, including on cancellation before the first step. */
static void *ifn_small_image_allocate(void *context, size_t bytes) {
    ifn_small_request_owner *owner = context;
    if (bytes > owner->available)
        return NULL;
    owner->available = 0;
    return owner->staging;
}

static void ifn_small_image_release(void *context, void *memory) {
    (void)context;
    (void)memory;
}
#endif
