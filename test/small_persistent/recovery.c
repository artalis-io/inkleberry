/* SPDX-License-Identifier: Apache-2.0 */
/* Dedicated qualification child. Never link the deliberate stall into a provider. */
#define _POSIX_C_SOURCE 200809L
#include <ifn_infer.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    int32_t tokens[8192], expected[4];
    unsigned emitted;
    int stall;
} ifn_probe;

static uint32_t ifn_capture(void *context, const ifn_infer_event_v1 *e) {
    ifn_probe *p = context;
    if (e->kind != IFN_EVENT_TOKENS || e->token_count != 1 || e->sequence != p->emitted ||
        p->emitted >= 4 || e->tokens[0] != p->expected[p->emitted])
        return IFN_CALLBACK_CANCEL;
    ++p->emitted;
    if (p->stall) {
        puts("partial");
        for (;;)
            pause();
    }
    return IFN_CALLBACK_CONTINUE;
}

static int ifn_check(const ifn_infer_api_v1 *api, ifn_infer_session *s, ifn_probe *p) {
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = p->tokens;
    in.token_count = 8192;
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(c);
    if (api->defaults(IFN_DEFAULT_REQUEST, &c, NULL))
        return 1;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.max_output_tokens = 4;
    ifn_infer_request *r = NULL;
    ifn_infer_result_v1 res;
    IFN_INFER_INIT(res);
    p->emitted = 0;
    return api->request_create(s, &in, &c, &r, NULL) || api->request_run(r, ifn_capture, p, NULL) ||
           api->request_result(r, &res, NULL) || res.status || res.generated_tokens != 4 ||
           res.finish_reason != IFN_FINISH_OUTPUT_LIMIT_V1 || p->emitted != 4 ||
           api->request_close(&r, NULL);
}

int main(int argc, char **argv) {
    if (argc != 4 || (strcmp(argv[3], "stall") && strcmp(argv[3], "replace")))
        return 2;
    setbuf(stdout, NULL);
    ifn_probe p[2] = {0};
    FILE *f = fopen(argv[2], "r");
    if (!f)
        return 1;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 8192; ++j)
            if (fscanf(f, "%d", &p[i].tokens[j]) != 1)
                return 1;
        for (int j = 0; j < 4; ++j)
            if (fscanf(f, "%d", &p[i].expected[j]) != 1)
                return 1;
    }
    fclose(f);
    const void *t = NULL;
    if (ifn_infer_get_api(1, 1, &t))
        return 1;
    const ifn_infer_api_v1 *api = t;
    ifn_infer_model_config_v1 m;
    ifn_infer_session_config_v1 c;
    ifn_infer_source_v1 src;
    IFN_INFER_INIT(m);
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(src);
    src.directory = (ifn_infer_bytes){argv[1], strlen(argv[1])};
    src.format_id = (ifn_infer_bytes){"inkling-safetensors", sizeof "inkling-safetensors" - 1};
    ifn_infer_model *model = NULL;
    ifn_infer_session *s = NULL;
    const char *pair = getenv("CUDA_VISIBLE_DEVICES");
    if (!pair || api->defaults(IFN_DEFAULT_MODEL, &m, NULL) ||
        api->defaults(IFN_DEFAULT_SESSION, &c, NULL))
        return 1;
    m.device_id = (ifn_infer_bytes){pair, strlen(pair)};
    if (api->model_create(&m, &model, NULL) || api->model_load(model, &src, NULL) ||
        api->session_create(model, &c, &s, NULL) || api->session_prepare(s, NULL))
        return 1;
    puts("prepared");
    if (ifn_check(api, s, p) || ifn_check(api, s, p + 1))
        return 1;
    puts("ready");
    p->stall = !strcmp(argv[3], "stall");
    if (ifn_check(api, s, p->stall ? p : p + 1) || api->session_close(&s, NULL) ||
        api->model_close(&model, NULL))
        return 1;
    puts("complete");
    return 0;
}
