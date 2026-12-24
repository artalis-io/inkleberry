/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_mini.h"
#include "file_map.h"
#include "mini_vision.h"
#include "infer_vision_input.h"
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

static ifn_infer_vision_policy
ifn_infer_mini_vision_policy(ifn_infer_session *s, const ifn_infer_inkling_request *request) {
    const ifn_infer_mini_model *owner = ifn_infer_mini_owner(s->model);
    bool enabled = s->state == IFN_HANDLE_READY && owner->vision &&
                   !ifn_infer_mini_lane(s)->config.use_graphs && !ifn_infer_batch_profile_kind(s);
    if (request && (request->decode.draft_tokens || request->decode.adaptive ||
                    request->decode.prompt_lookup || request->base.batch_profile))
        enabled = false;
    return (ifn_infer_vision_policy){IFN_MINI_VISION_GEOMETRY, owner->vision_images,
                                     owner->vision_tokens,     s->context_tokens,
                                     IFN_INKLING_VOCAB,        enabled};
}

ifn_status ifn_infer_vision_create(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                   const ifn_infer_request_config_v1 *c) {
    ifn_infer_mini_request *request = (ifn_infer_mini_request *)r;
    ifn_infer_vision_policy policy = ifn_infer_mini_vision_policy(r->session, &request->input);
    ifn_status rc = ifn_infer_vision_attach(&policy, r, in, c, request->vision.images,
                                            &request->vision.image_count, NULL);
    if (!rc && request->vision.image_count) {
        request->vision.encoder = ifn_infer_mini_owner(r->session->model)->vision;
        request->has_image = true;
    }
    return rc;
}

static ifn_status ifn_infer_vision_capabilities(ifn_infer_session *s,
                                                ifn_infer_vision_capabilities_v1 *out,
                                                ifn_infer_error_v1 *e) {
    if (!s)
        return ifn_infer_error(e, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE, "missing session");
    if (!ifn_infer_lock(&s->busy))
        return ifn_infer_error(e, IFN_BUSY, IFN_STAGE_VALIDATE, "session busy");
    ifn_infer_vision_capabilities_v1 v = {0};
    ifn_infer_vision_policy policy = ifn_infer_mini_vision_policy(s, NULL);
    v.enabled = policy.enabled;
    v.max_images = v.enabled ? (uint32_t)policy.max_images : 0;
    v.max_image_tokens = v.enabled ? policy.max_cells : 0;
    v.pixel_formats = (1u << IFN_INFER_IMAGE_RGB8) | (1u << IFN_INFER_IMAGE_RGBA8);
    v.context_tokens = policy.context_tokens;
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
    if (!rc) {
        ifn_infer_vision_policy policy = ifn_infer_mini_vision_policy(s, &temporary);
        rc = ifn_infer_vision_measure(&policy, in, c, out);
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
