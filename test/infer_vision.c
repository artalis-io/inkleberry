/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real facade with fake native execution. No GPU/quality claims. */
#include "infer_mini.h"
#include <stdio.h>
#include <stdlib.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "vision provider:%d: %s\n", __LINE__, #x);                             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)
extern atomic_uint ifn_infer_mock_images, ifn_infer_mock_close_fail;
extern float ifn_infer_mock_first_pixel;
static size_t ifn_vision_allocations, ifn_vision_frees, ifn_vision_fail;

static void *ifn_vision_allocate(void *context, size_t n) {
    (void)context;
    if (++ifn_vision_allocations == ifn_vision_fail)
        return NULL;
    return malloc(n);
}

static void ifn_vision_release(void *context, void *p) {
    (void)context;
    if (p)
        ++ifn_vision_frees;
    free(p);
}

static uint32_t ifn_vision_collect(void *context, const ifn_infer_event_v1 *e) {
    size_t *n = context;
    if (e->kind != IFN_EVENT_TOKENS || !e->token_count || e->sequence != *n)
        return 99;
    ++*n;
    return IFN_CALLBACK_CONTINUE;
}

int main(void) {
    const void *table = NULL;
    IFN_CHECK(ifn_infer_get_api(1, 1, &table) == IFN_OK);
    const ifn_infer_api_v1 *api = table;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, NULL) == IFN_OK);
    const ifn_infer_vision_api_v1 *vision = table;
    IFN_CHECK(vision->version == 1 && vision->struct_size == sizeof *vision);
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_VISION_API, 2, &table, NULL) == IFN_UNSUPPORTED &&
              !table);
    ifn_infer_vision_model_v1 options;
    IFN_INFER_INIT(options);
    IFN_CHECK(vision->defaults(&options, NULL) == IFN_OK);
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_CHECK(api->defaults(IFN_DEFAULT_MODEL, &mc, NULL) == IFN_OK);
    mc.allocator = (ifn_infer_allocator){NULL, ifn_vision_allocate, ifn_vision_release};
    mc.required_features |= IFN_INFER_CAP_IMAGE_INPUT;
    ifn_infer_model *m = NULL;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_UNSUPPORTED && !m);
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_INFER_EXT_VISION_MODEL;
    ext.version = 1;
    ext.payload = &options;
    ext.payload_bytes = sizeof options;
    mc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    options.max_images = 3;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_INVALID_ARGUMENT && !m);
    options.max_images = 1;
    options.max_image_tokens = IFN_INFER_VISION_MAX_CELLS + 1;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_INVALID_ARGUMENT && !m);
    options.max_image_tokens = 512;
    options.template_sha256 = ifn_infer_text("wrong");
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_UNSUPPORTED && !m);
    IFN_CHECK(vision->defaults(&options, NULL) == IFN_OK);
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_OK);
    /* Existing host tests use the same explicit fake-ready adapter. */
    IFN_CHECK(ifn_gpu_weights_create(&ifn_infer_mini_owner(m)->weights_config, &m->allocator,
                                     &ifn_infer_mini_owner(m)->weights) == IFN_OK);
    IFN_CHECK(ifn_vision_session_encoder_create(NULL, 512, 0, &m->allocator,
                                                &ifn_infer_mini_owner(m)->vision) == IFN_OK);
    m->state = IFN_HANDLE_READY;
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_CHECK(api->defaults(IFN_DEFAULT_SESSION, &sc, NULL) == IFN_OK);
    sc.execution_profile = ifn_infer_text("fp8-eager");
    ifn_infer_session *s = NULL;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_OK);
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_OK);
    ifn_infer_vision_capabilities_v1 cap;
    IFN_INFER_INIT(cap);
    IFN_CHECK(vision->capabilities(s, &cap, NULL) == IFN_OK && cap.enabled && cap.max_images == 1);
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    IFN_CHECK(api->defaults(IFN_DEFAULT_REQUEST, &c, NULL) == IFN_OK);
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.max_output_tokens = 4;
    c.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    unsigned char pixels[] = {255, 255, 255, 255};
    int32_t tokens[] = {IFN_VISION_PLACEHOLDER, 65};
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = 2;
    ifn_infer_image_v1 image;
    IFN_INFER_INIT(image);
    image.width = image.height = 1;
    image.row_stride = 4;
    image.pixel_format = IFN_INFER_IMAGE_RGBA8;
    image.pixels = (ifn_infer_bytes){pixels, sizeof pixels};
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
    c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    ifn_infer_vision_plan_v1 plan;
    IFN_INFER_INIT(plan);
    uint64_t before = atomic_load(&s->budget.live);
    image.pixels.data = (const void *)(uintptr_t)1; /* Plan never reads contents. */
    IFN_CHECK(vision->plan(s, &in, &c, &plan, NULL) == IFN_OK && plan.image_tokens == 1 &&
              plan.canonical_pixel_bytes == 4800 * 4 &&
              plan.additional_owned_host_bytes == (4800 + 2304) * 4 + 256 &&
              atomic_load(&s->budget.live) == before);
    image.pixels.data = pixels;
    ifn_infer_request *r = NULL;
    /* An explicit speculative profile cannot pass planning and fail only
     * after the caller has reserved image storage. */
    {
        ifn_infer_inkling_request_v1 tuning;
        IFN_INFER_INIT(tuning);
        tuning.draft_tokens = 1;
        ifn_infer_extension_v1 extensions[] = {ext, ext};
        extensions[1].id = IFN_INFER_EXT_INKLING_REQUEST;
        extensions[1].payload = &tuning;
        extensions[1].payload_bytes = sizeof tuning;
        c.extensions = (ifn_infer_array){extensions, 2, sizeof ext, 0};
        ifn_infer_mini_owner(m)->weights_config.with_mtp = 1;
        IFN_CHECK(vision->plan(s, &in, &c, &plan, NULL) == IFN_UNSUPPORTED);
        IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
        ifn_infer_mini_owner(m)->weights_config.with_mtp = 0;
        c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    }
    tokens[1] = IFN_VISION_PLACEHOLDER;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    tokens[1] = 65;
    span.first_token = 1;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    span.first_token = 0;
    image.row_stride = 3;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    image.row_stride = 4;
    for (unsigned field = 0; field < 4; ++field) {
        if (field == 0)
            image.reserved = 1;
        if (field == 1)
            span.hdr.flags = 1;
        if (field == 2)
            payload.images.reserved = 1;
        if (field == 3)
            ext.version = 2;
        IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
        image.reserved = span.hdr.flags = payload.images.reserved = 0;
        ext.version = 1;
    }
    c.cache_scope = ifn_infer_text("tenant");
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    c.cache_scope = (ifn_infer_bytes){0};
    ifn_infer_mini_lane(s)->config.use_graphs = 1;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    ifn_infer_mini_lane(s)->config.use_graphs = 0;
    /* Unaligned future-sized records: zero tails work, nonzero tails fail. */
    {
        unsigned char row[sizeof image + 9];
        memset(row, 0, sizeof row);
        image.hdr.struct_size = (uint32_t)sizeof image + 8;
        memcpy(row + 1, &image, sizeof image);
        payload.images.data = row + 1;
        payload.images.stride = (uint32_t)sizeof image + 8;
        IFN_CHECK(vision->plan(s, &in, &c, &plan, NULL) == IFN_OK);
        row[sizeof row - 1] = 1;
        IFN_CHECK(vision->plan(s, &in, &c, &plan, NULL) == IFN_UNSUPPORTED);
        image.hdr.struct_size = sizeof image;
        payload.images.data = &image;
        payload.images.stride = sizeof image;
    }
    /* Every creation allocation failure leaves no child/budget residue. */
    unsigned failures = 0;
    for (size_t i = 1; i < 10; ++i) {
        size_t live = (size_t)atomic_load(&s->budget.live);
        ifn_vision_fail = ifn_vision_allocations + i;
        ifn_status status = api->request_create(s, &in, &c, &r, NULL);
        ifn_vision_fail = 0;
        if (status == IFN_OK) {
            IFN_CHECK(api->request_close(&r, NULL) == IFN_OK);
            break;
        }
        IFN_CHECK(status == IFN_OUT_OF_MEMORY && !r && !s->children &&
                  atomic_load(&s->budget.live) == live);
        ++failures;
    }
    IFN_CHECK(failures >= 3);
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_OK);
    memset(pixels, 0, sizeof pixels);
    tokens[0] = 65;
    span.token_count = 999;
    size_t events = 0;
    IFN_CHECK(api->request_run(r, ifn_vision_collect, &events, NULL) == IFN_OK && events == 4 &&
              atomic_load(&ifn_infer_mock_images) == 1 && ifn_infer_mock_first_pixel == 1.0f);
    IFN_CHECK(api->request_close(&r, NULL) == IFN_OK);
    memset(pixels, 255, sizeof pixels);
    tokens[0] = IFN_VISION_PLACEHOLDER;
    span.token_count = 1;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_OK);
    uint32_t accepted = 0;
    IFN_CHECK(api->request_cancel(r, &accepted, NULL) == IFN_OK && accepted);
    events = 0;
    IFN_CHECK(api->request_run(r, ifn_vision_collect, &events, NULL) == IFN_CANCELLED && !events);
    IFN_CHECK(api->request_close(&r, NULL) == IFN_OK);
    /* Next ordinary text request recovers without an image or worker restart. */
    c.extensions = (ifn_infer_array){0};
    c.required_features = 0;
    tokens[0] = 65;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_OK);
    events = 0;
    IFN_CHECK(api->request_run(r, ifn_vision_collect, &events, NULL) == IFN_OK && events == 4);
    IFN_CHECK(api->request_close(&r, NULL) == IFN_OK);
    IFN_CHECK(api->session_close(&s, NULL) == IFN_OK);
    atomic_store(&ifn_infer_mock_close_fail, 1);
    IFN_CHECK(api->model_close(&m, NULL) == IFN_GPU_ERROR && m && ifn_infer_mini_owner(m)->vision);
    atomic_store(&ifn_infer_mock_close_fail, 0);
    IFN_CHECK(api->model_close(&m, NULL) == IFN_OK && !m);
    ext.id = IFN_INFER_EXT_VISION_MODEL;
    ext.payload = &options;
    ext.payload_bytes = sizeof options;
    options.max_images = 2;
    options.max_image_tokens = 2;
    IFN_CHECK(api->model_create(&mc, &m, NULL) == IFN_OK);
    IFN_CHECK(ifn_gpu_weights_create(&ifn_infer_mini_owner(m)->weights_config, &m->allocator,
                                     &ifn_infer_mini_owner(m)->weights) == IFN_OK);
    IFN_CHECK(ifn_vision_session_encoder_create(NULL, 2, 0, &m->allocator,
                                                &ifn_infer_mini_owner(m)->vision) == IFN_OK);
    m->state = IFN_HANDLE_READY;
    IFN_CHECK(api->session_create(m, &sc, &s, NULL) == IFN_OK);
    IFN_CHECK(api->session_prepare(s, NULL) == IFN_OK);
    IFN_CHECK(vision->capabilities(s, &cap, NULL) == IFN_OK && cap.max_images == 2);
    unsigned char black[] = {0, 0, 0, 255};
    ifn_infer_image_v1 pair[] = {image, image};
    pair[0].pixels.data = black;
    int32_t prompt[] = {IFN_VISION_PLACEHOLDER, 65, IFN_VISION_PLACEHOLDER};
    ifn_infer_image_span_v1 spans[] = {span, span};
    spans[0].image_index = 1;
    spans[1].first_token = 2;
    payload.images = (ifn_infer_array){pair, 2, sizeof pair[0], 0};
    payload.spans = (ifn_infer_array){spans, 2, sizeof spans[0], 0};
    ext.id = IFN_INFER_EXT_IMAGE_INPUT;
    ext.payload = &payload;
    ext.payload_bytes = sizeof payload;
    c.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    in.tokens = prompt;
    in.token_count = 3;
    IFN_CHECK(vision->plan(s, &in, &c, &plan, NULL) == IFN_OK && plan.image_tokens == 2);
    spans[1].image_index = 1;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    spans[1].image_index = 0;
    IFN_CHECK(api->request_create(s, &in, &c, &r, NULL) == IFN_OK);
    events = 0;
    IFN_CHECK(api->request_run(r, ifn_vision_collect, &events, NULL) == IFN_OK && events == 4 &&
              ifn_infer_mock_first_pixel == 1.0f);
    IFN_CHECK(api->request_close(&r, NULL) == IFN_OK);
    IFN_CHECK(api->session_close(&s, NULL) == IFN_OK);
    IFN_CHECK(api->model_close(&m, NULL) == IFN_OK);
    /* Failed allocation attempts have no matching release. */
    IFN_CHECK(ifn_vision_allocations == ifn_vision_frees + failures);
    puts("vision provider: copied pixels/spans, planning, validation, allocation faults, "
         "cancel/recovery and close retry passed (mock native)");
    return 0;
}
