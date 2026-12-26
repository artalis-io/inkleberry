/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Installed ABI consumer. Run only inside the guarded pair reservation. */
#include <stdbool.h>
#include <ifn_infer_batch.h>
#include <ifn_infer_vision.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "Small provider:%d %s (%s)\n", __LINE__, #x, error.message);           \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)

typedef struct {
    int32_t ids[96];
    size_t count;
    bool cancel;
} ifn_answers;

static uint32_t ifn_collect(void *ctx, const ifn_infer_event_v1 *ev) {
    ifn_answers *out = ctx;
    if (ev->kind != IFN_EVENT_TOKENS || ev->sequence != out->count || !ev->token_count ||
        ev->token_count > 96 - out->count)
        return 99;
    memcpy(out->ids + out->count, ev->tokens, ev->token_count * sizeof(int32_t));
    out->count += ev->token_count;
    return out->cancel ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

static int ifn_read(const char *root, const char *name, void *buffer, size_t bytes) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/%s", root, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    int bad = fread(buffer, 1, bytes, f) != bytes || fgetc(f) != EOF || ferror(f);
    return fclose(f) || bad;
}

static ifn_infer_bytes ifn_bytes(const char *s) {
    return (ifn_infer_bytes){s, strlen(s)};
}

int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    setbuf(stdout, NULL);
    int status = 1;
    const void *table = NULL;
    const ifn_infer_api_v1 *api = NULL;
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL;
    ifn_infer_request *r = NULL;
    unsigned char *pixels = NULL;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    IFN_CHECK(!ifn_infer_get_api(1, 1, &table));
    api = table;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_BATCH_API, 1, &table, &error) == IFN_UNSUPPORTED &&
              !table);
    IFN_CHECK(!api->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, &error));
    const ifn_infer_vision_api_v1 *v = table;
    ifn_infer_vision_model_v1 vm;
    IFN_INFER_INIT(vm);
    IFN_CHECK(!v->defaults(&vm, &error) && vm.max_images == 1 && vm.max_image_tokens == 512);
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_MODEL, &mc, &error));
    mc.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    IFN_CHECK(api->model_create(&mc, &m, &error) == IFN_UNSUPPORTED && !m);
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_INFER_EXT_VISION_MODEL;
    ext.version = 1;
    ext.payload = &vm;
    ext.payload_bytes = sizeof vm;
    mc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    IFN_CHECK(!api->model_create(&mc, &m, &error));
    memset(&vm, 0, sizeof vm);
    ifn_infer_source_v1 src;
    IFN_INFER_INIT(src);
    src.directory = ifn_bytes(argv[1]);
    src.format_id = ifn_bytes("inkling-safetensors");
    IFN_CHECK(!api->model_load(m, &src, &error));
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    IFN_CHECK(!api->model_info(m, &info, &error) && info.fingerprint_verified &&
              (info.enabled_features & IFN_INFER_CAP_IMAGE_INPUT));
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    IFN_CHECK(!api->defaults(IFN_DEFAULT_SESSION, &sc, &error));
    IFN_CHECK(!api->session_create(m, &sc, &s, &error));
    ifn_infer_vision_capabilities_v1 caps;
    IFN_INFER_INIT(caps);
    IFN_CHECK(!v->capabilities(s, &caps, &error) && !caps.enabled);
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    IFN_CHECK(!api->session_plan(s, &plan, &error) && plan.peak_owned_device_bytes);
    printf("host=%llu device=%llu\n", (unsigned long long)plan.owned_host_bytes,
           (unsigned long long)plan.peak_owned_device_bytes);
    IFN_CHECK(!api->session_close(&s, &error));
    sc.max_owned_device_bytes = plan.peak_owned_device_bytes - 1;
    IFN_CHECK(api->session_create(m, &sc, &s, &error) == IFN_LIMIT && !s);
    sc.max_owned_device_bytes++;
    IFN_CHECK(!api->session_create(m, &sc, &s, &error));
    IFN_CHECK(!api->session_prepare(s, &error));
    IFN_CHECK(!v->capabilities(s, &caps, &error) && caps.enabled && caps.max_image_tokens == 512 &&
              caps.max_images == 1);

    const char *names[] = {"name", "hat", "water"};
    const size_t bytes = 640 * (1280 * 3 + 7) - 7;
    int32_t text[] = {40, 12, 309, 17, 40, 12};
    ifn_answers baseline = {0};
    for (int test = -1; test <= 5; ++test) {
        bool image = test >= 0 && test < 5;
        int32_t prompt[4098], gold[97];
        ifn_infer_input_v1 in;
        IFN_INFER_INIT(in);
        in.kind = IFN_INPUT_TOKENS;
        in.tokens = text;
        in.token_count = 6;
        ifn_infer_request_config_v1 c;
        IFN_INFER_INIT(c);
        IFN_CHECK(!api->defaults(IFN_DEFAULT_REQUEST, &c, &error));
        c.output_kind = IFN_OUTPUT_RAW_TOKENS;
        c.max_output_tokens = 4;
        ifn_infer_image_v1 im;
        ifn_infer_image_span_v1 span;
        ifn_infer_image_input_v1 payload;
        if (image) {
            char path[64];
            const char *task = names[test < 2 ? 0 : test - 2];
            snprintf(path, sizeof path, "%s.input", task);
            IFN_CHECK(!ifn_read(argv[2], path, prompt, sizeof prompt));
            snprintf(path, sizeof path, "%s.output", task);
            IFN_CHECK(!ifn_read(argv[2], path, gold, sizeof gold));
            IFN_CHECK(prompt[0] >= 512 && prompt[0] <= 4096 && prompt[1] >= 0 &&
                      prompt[1] <= prompt[0] - 512 && gold[0] >= 1 && gold[0] <= 96);
            in.tokens = prompt + 2;
            in.token_count = prompt[0];
            pixels = malloc(bytes);
            IFN_CHECK(pixels && !ifn_read(argv[3], "logo.pixels", pixels, bytes));
            IFN_INFER_INIT(im);
            im.width = 1280;
            im.height = 640;
            im.pixel_format = IFN_INFER_IMAGE_RGB8;
            im.row_stride = 1280 * 3 + 7;
            im.pixels = (ifn_infer_bytes){pixels, bytes};
            IFN_INFER_INIT(span);
            span.first_token = prompt[1];
            span.token_count = 512;
            IFN_INFER_INIT(payload);
            payload.images = (ifn_infer_array){&im, 1, sizeof im, 0};
            payload.spans = (ifn_infer_array){&span, 1, sizeof span, 0};
            ext.id = IFN_INFER_EXT_IMAGE_INPUT;
            ext.payload = &payload;
            ext.payload_bytes = sizeof payload;
            c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
            c.max_output_tokens = 96;
            c.required_features = IFN_INFER_CAP_IMAGE_INPUT;
            ifn_infer_vision_plan_v1 measured;
            IFN_INFER_INIT(measured);
            IFN_CHECK(!v->plan(s, &in, &c, &measured, &error) && measured.image_tokens == 512 &&
                      measured.additional_owned_host_bytes == 512ull * (4800 + 4608) * 4 + 256);
        }
        IFN_CHECK(!api->request_create(s, &in, &c, &r, &error));
        free(pixels);
        pixels = NULL;
        memset(prompt, 0, sizeof prompt);
        memset(&payload, 0, sizeof payload);
        ifn_answers answers = {.cancel = test == 1};
        if (test == 0) {
            uint32_t reply;
            IFN_CHECK(!api->request_cancel(r, &reply, &error) && reply == IFN_CANCEL_ACCEPTED);
        }
        ifn_status rc = api->request_run(r, ifn_collect, &answers, &error);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        IFN_CHECK(!api->request_result(r, &result, &error) &&
                  result.generated_tokens == answers.count);
        if (test == 0 || test == 1) {
            IFN_CHECK(rc == IFN_CANCELLED && answers.count == (size_t)test);
        } else {
            IFN_CHECK(!rc && answers.count);
            if (image) {
                IFN_CHECK(answers.count == (size_t)gold[0] &&
                          !memcmp(answers.ids, gold + 1, answers.count * sizeof(int32_t)) &&
                          result.finish_reason == IFN_FINISH_EOS_V1);
            } else if (test < 0)
                baseline = answers;
            else
                IFN_CHECK(answers.count == baseline.count &&
                          !memcmp(answers.ids, baseline.ids, sizeof answers.ids));
        }
        IFN_CHECK(!api->request_close(&r, &error));
        printf("case=%d tokens=%zu passed\n", test, answers.count);
    }
    status = 0;
done:
    free(pixels);
    if (r && api->request_close(&r, NULL))
        status = 1;
    if (s && api->session_close(&s, NULL))
        status = 1;
    if (m && api->model_close(&m, NULL))
        status = 1;
    return status;
}
