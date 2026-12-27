/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private single-turn qualification consumer. Never print raw model bytes. */
#include "infer/cpu/nemochonk/executor.h"
#include "nemochonk/tekken.h"
#include <stdio.h>
#include <string.h>

static uint32_t IFN_INFER_CALL ifn_reply(void *ctx, const ifn_infer_event_v1 *event) {
    if (event->kind != IFN_EVENT_TOKENS || event->token_count != 1 || !event->tokens ||
        event->tokens[0] < 0)
        return IFN_CALLBACK_CANCEL;
    uint32_t id = (uint32_t)event->tokens[0];
    printf("token %u", (unsigned)id);
    if (id >= 1000) {
        const void *bytes;
        size_t length;
        if (ifn_nano_decode(ctx, id, &bytes, &length))
            return IFN_CALLBACK_CANCEL;
        printf(" bytes ");
        for (size_t j = 0; j < length; j++)
            printf("%02x", (unsigned)((const unsigned char *)bytes)[j]);
    }
    return puts("") < 0 || fflush(stdout) ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    ifn_nano_vocab *v = NULL;
    ifn_tokenizer_scratch *s = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_request *request = NULL;
    uint32_t tokens[8192];
    int32_t ids[8192];
    size_t n = 0;
    ifn_status status = ifn_nano_vocab_open(argv[1], NULL, &v);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &s);
    if (!status)
        status = ifn_nano_prompt(v, s, argv[2], strlen(argv[2]), tokens, 8192 - 8, &n);
    ifn_tokenizer_scratch_destroy(s);
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    for (size_t i = 0; !status && i < n; i++)
        ids[i] = (int32_t)tokens[i];
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ids;
    input.token_count = n;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (!status)
        status = ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL);
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = 8;
    ifn_infer_allocator allocator = {0};
    if (!status)
        status = ifn_nano_model_open(argv[1], n + 8, allocator, UINT64_MAX, &model);
    if (!status)
        status = ifn_nano_session_open(model, UINT64_MAX, &session);
    if (!status)
        status = ifn_nano_request_create(session, &input, &cfg, &request, NULL);
    if (!status)
        status = ifn_nano_request_run(request, ifn_reply, v, NULL);
    if (status)
        fprintf(stderr, "Nano chat status %u\n", (unsigned)status);
    int failed = ifn_infer_request_close(&request, NULL) != IFN_OK;
    failed |= ifn_nano_session_close(&session) != IFN_OK;
    failed |= ifn_nano_model_close(&model) != IFN_OK;
    ifn_nano_vocab_close(v);
    return status || failed;
}
