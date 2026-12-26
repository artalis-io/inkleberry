/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_model.h"

static bool ifn_reject_encoder;
static unsigned ifn_image_runs;

ifn_status ifn_small_worker_enable_vision(ifn_small_worker *w, size_t cells) {
    IFN_CHECK(w == &worker && cells == 1);
    return ifn_reject_encoder ? IFN_LIMIT : IFN_OK;
}

ifn_status ifn_small_worker_image(ifn_small_worker *w, const int32_t *ids, size_t n,
                                  const ifn_vision_request_image *image, const ifn_options *a,
                                  int32_t *out, bool (*cancelled)(void *), void *ctx) {
    IFN_CHECK(w == &worker && n == 2 && ids[0] == 42 && ids[1] == 200054);
    IFN_CHECK(image->span.first == 1 && image->span.count == 1 && image->count == 4800 &&
              image->pixels[0] == 1 && image->pixels[1] == -1);
    size_t bytes = 4608 * sizeof(float) + 256;
    IFN_CHECK(!a->allocate(a->context, bytes + 1));
    float *p = a->allocate(a->context, bytes);
    IFN_CHECK(p && !a->allocate(a->context, 1));
    memset(p, 0, bytes);
    a->release(a->context, p);
    IFN_CHECK(!cancelled(ctx));
    ++ifn_image_runs;
    *out = 200006;
    return IFN_OK;
}

static uint32_t ifn_image_emit(void *ctx, const ifn_infer_event_v1 *event) {
    IFN_CHECK(event->token_count == 1 && event->tokens[0] == 200006);
    ++*(int *)ctx;
    return IFN_CALLBACK_CONTINUE;
}

static void ifn_check_images(void) {
    const void *table = NULL;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_VISION_API, 2, &table, NULL) == IFN_UNSUPPORTED &&
              !table);
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, NULL));
    const ifn_infer_vision_api_v1 *v = table;
    ifn_infer_vision_model_v1 vm;
    IFN_INFER_INIT(vm);
    IFN_CHECK(!v->defaults(&vm, NULL) && vm.max_image_tokens == 512 && vm.max_images == 1);
    ifn_infer_model *m = NULL;
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    ifn_test_allocator a = {0};
    mc.allocator = (ifn_infer_allocator){&a, ifn_test_allocate, ifn_test_release};
    mc.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_UNSUPPORTED && !m);
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_INFER_EXT_VISION_MODEL;
    ext.version = 1;
    ext.payload = &vm;
    ext.payload_bytes = sizeof vm;
    mc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    vm.max_image_tokens = 513;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_INVALID_ARGUMENT && !m);
    vm.max_image_tokens = 1;
    vm.processor_sha256 = ifn_infer_text("wrong");
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_UNSUPPORTED && !m);
    IFN_CHECK(!v->defaults(&vm, NULL));
    vm.max_image_tokens = 1;
    IFN_CHECK(!api->model_create(&mc, &m, NULL));
    m->state = IFN_HANDLE_READY;
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    ifn_infer_session *s = NULL;
    size_t host;
    IFN_CHECK(!ifn_vision_plan_encoder((ifn_vision_geometry){4608}, 1, &host, &extra_device));
    sc.max_owned_device_bytes = extra_device + 21;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_LIMIT && !s);
    ++sc.max_owned_device_bytes;
    sc.max_owned_host_bytes = host - 1;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_LIMIT && !s);
    sc.max_owned_host_bytes = UINT64_MAX;
    IFN_CHECK(!api->session_create(m, &sc, &s, NULL));
    ifn_reject_encoder = true;
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_LIMIT && !api->session_close(&s, NULL));
    ifn_reject_encoder = false;
    IFN_CHECK(!api->session_create(m, &sc, &s, NULL) && !api->session_prepare(s, NULL));
    ifn_infer_vision_capabilities_v1 cap;
    IFN_INFER_INIT(cap);
    IFN_CHECK(!v->capabilities(s, &cap, NULL) && cap.enabled && cap.max_image_tokens == 1);
    int32_t ids[] = {42, 200054};
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = ids;
    in.token_count = 2;
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.max_output_tokens = 1;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    ifn_infer_request *r = NULL;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    unsigned char rgba[] = {255, 0, 0, 255};
    ifn_infer_image_v1 image;
    IFN_INFER_INIT(image);
    image.width = image.height = 1;
    image.pixel_format = 4;
    image.row_stride = 4;
    image.pixels = (ifn_infer_bytes){rgba, 4};
    ifn_infer_image_span_v1 span;
    IFN_INFER_INIT(span);
    span.token_count = 1;
    ifn_infer_image_input_v1 payload;
    IFN_INFER_INIT(payload);
    payload.images = (ifn_infer_array){&image, 1, sizeof image, 0};
    payload.spans = (ifn_infer_array){&span, 1, sizeof span, 0};
    ext.id = IFN_INFER_EXT_IMAGE_INPUT;
    ext.payload = &payload;
    ext.payload_bytes = sizeof payload;
    c.extensions = mc.extensions;
    ifn_infer_vision_plan_v1 plan;
    IFN_INFER_INIT(plan);
    IFN_CHECK(v->plan(s, &in, &c, &plan, NULL) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    span.first_token = 1;
    a.reject = 37000;
    IFN_CHECK(!v->plan(s, &in, &c, &plan, NULL) && plan.additional_owned_host_bytes == 37888);
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_OUT_OF_MEMORY && !r && a.live == 2);
    a.reject = 0;
    IFN_CHECK(!api->request_create(s, &in, &c, &r, NULL));
    memset(rgba, 0, sizeof rgba);
    ids[1] = 0;
    span.first_token = 0;
    a.fail = true;
    int seen = 0;
    IFN_CHECK(!api->request_run(r, ifn_image_emit, &seen, NULL) && seen == 1 &&
              ifn_image_runs == 1);
    a.fail = false;
    IFN_CHECK(!api->request_close(&r, NULL) && !api->session_close(&s, NULL) &&
              !api->model_close(&m, NULL) && !a.live);
    retired = 0;
    extra_device = 0;
    puts("Small singleton provider image admission and ownership passed");
}
