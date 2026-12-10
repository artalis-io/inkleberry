/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Installed public-ABI native client. UUID idle guard required. */
#include <ifn_infer_vision.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "provider vision:%d: %s (%s)\n", __LINE__, #x, error.message);         \
            goto done;                                                                             \
        }                                                                                          \
    } while (0)

typedef struct {
    int32_t tokens[128];
    size_t count;
    int cancel;
} ifn_vision_output;

static uint32_t ifn_vision_collect(void *context, const ifn_infer_event_v1 *e) {
    ifn_vision_output *o = context;
    if (e->kind != IFN_EVENT_TOKENS || e->sequence != o->count || e->token_count > 128 - o->count)
        return 99;
    memcpy(o->tokens + o->count, e->tokens, (size_t)e->token_count * sizeof(int32_t));
    o->count += (size_t)e->token_count;
    return o->cancel ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

static int ifn_vision_number(FILE *f, unsigned limit, unsigned *out) {
    int c;
    unsigned n = 0;
    do {
        c = fgetc(f);
    } while (c == ' ' || c == '\t' || c == '\r' || c == '\n');
    if (c < '0' || c > '9')
        return 1;
    do {
        unsigned digit = (unsigned)(c - '0');
        if (n > limit / 10 || (n == limit / 10 && digit > limit % 10))
            return 1;
        n = n * 10 + digit;
        c = fgetc(f);
    } while (c >= '0' && c <= '9');
    if (c != EOF && c != ' ' && c != '\t' && c != '\r' && c != '\n')
        return 1;
    *out = n;
    return 0;
}

static int ifn_vision_close(FILE **file) {
    int rc = fclose(*file);
    *file = NULL;
    return rc;
}

static ifn_infer_bytes ifn_vision_text(const char *s) {
    ifn_infer_bytes v = {s, strlen(s)};
    return v;
}

static int ifn_vision_golden(const ifn_infer_api_v1 *api, ifn_infer_session *s, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return 1;
    unsigned mode = 0, kv = 0, n = 0, count = 0, value = 0;
    int bad = 0;
    int32_t tokens[4096], expected[64];
    bad = ifn_vision_number(f, 2, &mode) || mode != 2 || ifn_vision_number(f, 1, &kv) || kv != 1 ||
          ifn_vision_number(f, 4096, &n) || !n || ifn_vision_number(f, 64, &count) || !count;
    for (unsigned i = 0; !bad && i < n + count; ++i) {
        bad = ifn_vision_number(f, 200057, &value);
        if (i < n)
            tokens[i] = (int32_t)value;
        else
            expected[i - n] = (int32_t)value;
    }
    if (fclose(f))
        bad = 1;
    if (bad)
        return 1;
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = n;
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    if (api->defaults(IFN_DEFAULT_REQUEST, &c, NULL))
        return 1;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.max_output_tokens = count;
    c.seed = 42;
    ifn_infer_request *r = NULL;
    if (api->request_create(s, &in, &c, &r, NULL))
        return 1;
    ifn_vision_output o = {0};
    bad = api->request_run(r, ifn_vision_collect, &o, NULL) != IFN_OK || o.count != count ||
          memcmp(o.tokens, expected, count * sizeof(int32_t));
    if (api->request_close(&r, NULL))
        bad = 1;
    return bad;
}

int main(int argc, char **argv) {
    if (argc != 8)
        return 2; /* MODEL REF PROMPTS V2_EXPECTED GOLDEN TOKENIZER_SHA OUTPUT */
    int failed = 1;
    const void *table = NULL;
    const ifn_infer_api_v1 *api = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_request *r = NULL;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    unsigned char *pixels = NULL;
    FILE *f = NULL;
    char path[4096];
    ifn_infer_model_config_v1 mc;
    IFN_INFER_INIT(mc);
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    ifn_infer_vision_model_v1 options;
    IFN_INFER_INIT(options);
    ifn_infer_artifact_manifest_v1 manifest;
    IFN_INFER_INIT(manifest);
    ifn_infer_memory_plan_v1 memory;
    IFN_INFER_INIT(memory);
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    IFN_CHECK(ifn_infer_get_api(1, 0, &table) == IFN_OK);
    api = table;
    IFN_CHECK(api->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, &error) == IFN_OK);
    const ifn_infer_vision_api_v1 *vision = table;
    IFN_CHECK(vision->defaults(&options, &error) == IFN_OK);
    IFN_CHECK(api->defaults(IFN_DEFAULT_MODEL, &mc, &error) == IFN_OK);
    IFN_CHECK(api->defaults(IFN_DEFAULT_SESSION, &sc, &error) == IFN_OK);
    sc.execution_profile = ifn_vision_text("fp8-eager");
    manifest.tokenizer_sha256 = ifn_vision_text(argv[6]);
    manifest.weights_sha256 =
        ifn_vision_text("65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1");
    ifn_infer_extension_v1 model_ext[2];
    for (unsigned i = 0; i < 2; ++i) {
        IFN_INFER_INIT(model_ext[i]);
        model_ext[i].version = 1;
    }
    model_ext[0].id = IFN_INFER_EXT_VISION_MODEL;
    model_ext[0].payload = &options;
    model_ext[0].payload_bytes = sizeof options;
    model_ext[1].id = IFN_INFER_EXT_ARTIFACT_MANIFEST;
    model_ext[1].payload = &manifest;
    model_ext[1].payload_bytes = sizeof manifest;
    mc.extensions = (ifn_infer_array){model_ext, 2, sizeof model_ext[0], 0};
    mc.required_features = IFN_INFER_CAP_IMAGE_INPUT | IFN_INFER_CAP_ARTIFACT_VERIFY;
    source.directory = ifn_vision_text(argv[1]);
    source.format_id = ifn_vision_text("inkling-safetensors");
    IFN_CHECK(api->model_create(&mc, &model, &error) == IFN_OK);
    IFN_CHECK(api->model_plan(model, &source, &memory, &error) == IFN_OK);
    printf("model_peak_device_bytes=%llu\n", (unsigned long long)memory.peak_owned_device_bytes);
    IFN_CHECK(api->model_load(model, &source, &error) == IFN_OK);
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    IFN_CHECK(api->model_info(model, &info, &error) == IFN_OK && info.fingerprint_verified &&
              (info.enabled_features & IFN_INFER_CAP_IMAGE_INPUT));
    IFN_CHECK(api->session_create(model, &sc, &session, &error) == IFN_OK);
    IFN_CHECK(api->session_prepare(session, &error) == IFN_OK);
    IFN_CHECK(ifn_vision_golden(api, session, argv[5]) == 0);
    const char *names[] = {"name", "hat", "water"};
    unsigned golden_checks = 1;
    for (unsigned task = 0; task < 3; ++task) {
        unsigned n = 0, first = 0, count = 0, budget = 0, value = 0;
        int32_t tokens[4096], expected[128];
        unsigned expected_count = 0;
        snprintf(path, sizeof path, "%s/%s.tokens", argv[3], names[task]);
        f = fopen(path, "rb");
        IFN_CHECK(f);
        IFN_CHECK(!ifn_vision_number(f, 4096, &n) && n && !ifn_vision_number(f, 4096, &first) &&
                  !ifn_vision_number(f, 512, &count) && count == 512 &&
                  !ifn_vision_number(f, 96, &budget) && budget == 96);
        for (unsigned i = 0; i < n; ++i) {
            IFN_CHECK(!ifn_vision_number(f, 200057, &value));
            tokens[i] = (int32_t)value;
        }
        IFN_CHECK(ifn_vision_close(&f) == 0);
        snprintf(path, sizeof path, "%s/%s.output", argv[4], names[task]);
        f = fopen(path, "rb");
        IFN_CHECK(f && !ifn_vision_number(f, 96, &expected_count) && expected_count);
        /* Ignore only the original elapsed nanoseconds, never original token IDs. */
        int c;
        do {
            c = fgetc(f);
        } while (c == ' ' || c == '\n' || c == '\t' || c == '\r');
        IFN_CHECK(c >= '0' && c <= '9');
        do {
            c = fgetc(f);
        } while (c >= '0' && c <= '9');
        IFN_CHECK(c == '\n' || c == ' ' || c == '\r');
        for (unsigned i = 0; i < expected_count; ++i) {
            IFN_CHECK(!ifn_vision_number(f, 200057, &value));
            expected[i] = (int32_t)value;
        }
        IFN_CHECK(ifn_vision_close(&f) == 0);
        size_t bytes = 640 * (1280 * 3 + 7);
        pixels = malloc(bytes);
        IFN_CHECK(pixels);
        snprintf(path, sizeof path, "%s/case-12.pixels", argv[2]);
        f = fopen(path, "rb");
        IFN_CHECK(f && fread(pixels, 1, bytes, f) == bytes && fgetc(f) == EOF);
        IFN_CHECK(ifn_vision_close(&f) == 0);
        ifn_infer_image_v1 image;
        IFN_INFER_INIT(image);
        image.width = 1280;
        image.height = 640;
        image.pixel_format = IFN_INFER_IMAGE_RGB8;
        image.row_stride = 1280 * 3 + 7;
        image.pixels = (ifn_infer_bytes){pixels, bytes};
        ifn_infer_image_span_v1 span;
        IFN_INFER_INIT(span);
        span.first_token = first;
        span.token_count = count;
        ifn_infer_image_input_v1 payload;
        IFN_INFER_INIT(payload);
        payload.images = (ifn_infer_array){&image, 1, sizeof image, 0};
        payload.spans = (ifn_infer_array){&span, 1, sizeof span, 0};
        ifn_infer_extension_v1 ext;
        IFN_INFER_INIT(ext);
        ext.id = IFN_INFER_EXT_IMAGE_INPUT;
        ext.version = 1;
        ext.payload = &payload;
        ext.payload_bytes = sizeof payload;
        ifn_infer_input_v1 in;
        IFN_INFER_INIT(in);
        in.kind = IFN_INPUT_TOKENS;
        in.tokens = tokens;
        in.token_count = n;
        ifn_infer_request_config_v1 rc;
        IFN_INFER_INIT(rc);
        IFN_CHECK(api->defaults(IFN_DEFAULT_REQUEST, &rc, &error) == IFN_OK);
        rc.output_kind = IFN_OUTPUT_RAW_TOKENS;
        rc.max_output_tokens = budget;
        rc.temperature = 0;
        rc.seed = 42;
        rc.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
        rc.required_features = IFN_INFER_CAP_IMAGE_INPUT;
        ifn_infer_vision_plan_v1 plan;
        IFN_INFER_INIT(plan);
        IFN_CHECK(vision->plan(session, &in, &rc, &plan, &error) == IFN_OK &&
                  plan.image_tokens == 512 && plan.prompt_tokens == n);
        IFN_CHECK(api->request_create(session, &in, &rc, &r, &error) == IFN_OK);
        memset(pixels, 0, bytes);
        free(pixels);
        pixels = NULL;
        memset(tokens, 0, sizeof tokens);
        memset(&span, 0, sizeof span);
        ifn_vision_output o = {0};
        IFN_CHECK(api->request_run(r, ifn_vision_collect, &o, &error) == IFN_OK &&
                  o.count == expected_count &&
                  !memcmp(o.tokens, expected, o.count * sizeof(int32_t)));
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        IFN_CHECK(api->request_result(r, &result, &error) == IFN_OK && result.input_tokens == n &&
                  result.generated_tokens == o.count);
        IFN_CHECK(api->request_close(&r, &error) == IFN_OK);
        printf("%s: tokens=%zu prompt=%u exact_v2=true run_ns=%llu\n", names[task], o.count, n,
               (unsigned long long)result.run_ns);
        IFN_CHECK(ifn_vision_golden(api, session, argv[5]) == 0);
        ++golden_checks;
    }
    /* Active cancellation uses a deterministic callback, not a sleep deadline. */
    {
        unsigned char rgb[] = {255, 255, 255};
        int32_t tokens[] = {200054, 40, 40};
        ifn_infer_image_v1 image;
        IFN_INFER_INIT(image);
        image.width = image.height = 1;
        image.pixel_format = 3;
        image.row_stride = 3;
        image.pixels = (ifn_infer_bytes){rgb, 3};
        ifn_infer_image_span_v1 span;
        IFN_INFER_INIT(span);
        span.token_count = 1;
        ifn_infer_image_input_v1 payload;
        IFN_INFER_INIT(payload);
        payload.images = (ifn_infer_array){&image, 1, sizeof image, 0};
        payload.spans = (ifn_infer_array){&span, 1, sizeof span, 0};
        ifn_infer_extension_v1 ext;
        IFN_INFER_INIT(ext);
        ext.id = IFN_INFER_EXT_IMAGE_INPUT;
        ext.version = 1;
        ext.payload = &payload;
        ext.payload_bytes = sizeof payload;
        ifn_infer_input_v1 in;
        IFN_INFER_INIT(in);
        in.kind = IFN_INPUT_TOKENS;
        in.tokens = tokens;
        in.token_count = 3;
        ifn_infer_request_config_v1 c;
        IFN_INFER_INIT(c);
        IFN_CHECK(api->defaults(IFN_DEFAULT_REQUEST, &c, &error) == IFN_OK);
        c.output_kind = IFN_OUTPUT_RAW_TOKENS;
        c.max_output_tokens = 8;
        c.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
        for (unsigned which = 0; which < 2; ++which) {
            IFN_CHECK(api->request_create(session, &in, &c, &r, &error) == IFN_OK);
            uint32_t accepted = 0;
            if (!which)
                IFN_CHECK(api->request_cancel(r, &accepted, &error) == IFN_OK && accepted);
            ifn_vision_output o = {0};
            o.cancel = 1;
            IFN_CHECK(api->request_run(r, ifn_vision_collect, &o, &error) == IFN_CANCELLED &&
                      o.count == which);
            IFN_CHECK(api->request_close(&r, &error) == IFN_OK);
            IFN_CHECK(ifn_vision_golden(api, session, argv[5]) == 0);
            ++golden_checks;
        }
    }
    IFN_CHECK(golden_checks == 6);
    IFN_CHECK(api->session_close(&session, &error) == IFN_OK);
    IFN_CHECK(api->model_close(&model, &error) == IFN_OK);
    snprintf(path, sizeof path, "%s/provider.json", argv[7]);
    f = fopen(path, "wbx");
    IFN_CHECK(f);
    fprintf(f, "{\"format_version\":1,\"tasks\":3,\"exact_v2\":3,\"copied_inputs\":true,\"golden_"
               "checks\":6,\"cancellation\":2,\"cleanup\":true}\n");
    IFN_CHECK(ifn_vision_close(&f) == 0);
    failed = 0;
done:
    if (f)
        fclose(f);
    free(pixels);
    if (api) {
        if (api->request_close(&r, NULL))
            failed = 1;
        if (api->session_close(&session, NULL))
            failed = 1;
        if (api->model_close(&model, NULL))
            failed = 1;
    }
    return failed;
}
