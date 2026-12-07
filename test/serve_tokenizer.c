/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../apps/serve/serve_tokenizer.h"
#include <ifn_chat.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    assert(argc == 4);
    ifn_serve_tokenizer *counter = NULL;
    assert(ifn_serve_tokenizer_open(argv[1], argv[3], &counter) == IFN_OK);
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    assert(ifn_tokenizer_open(argv[2], NULL, &tokenizer) == IFN_OK);
    assert(ifn_tokenizer_scratch_create(NULL, &scratch) == IFN_OK);
    const char *texts[] = {"hello", "", "Árvíztűrő tükörfúrógép", "<|message_system|>abc"};
    for (size_t i = 0; i < sizeof texts / sizeof *texts; i++) {
        ifn_infer_message_v1 message = {0};
        IFN_INFER_INIT(message);
        message.role = IFN_ROLE_USER;
        message.content_present = 1;
        message.content = (ifn_infer_bytes){texts[i], strlen(texts[i])};
        ifn_infer_input_v1 input = {0};
        IFN_INFER_INIT(input);
        input.kind = IFN_INPUT_CHAT;
        input.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
        ifn_infer_request_config_v1 config = {0};
        IFN_INFER_INIT(config);
        uint64_t count = 0;
        assert(ifn_serve_tokenizer_count(counter, &input, &config, &count) == IFN_OK);
        ifn_chat_message chat = {IFN_CHAT_USER, 0, texts[i], strlen(texts[i]), NULL, 0, NULL, 0};
        ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
        size_t needed = 0;
        uint32_t prefix = 0;
        assert(ifn_chat_encode(tokenizer, &chat, 1, &options, scratch, NULL, 0, &needed, &prefix) ==
               IFN_BUFFER_TOO_SMALL);
        assert(count == needed);
        input.kind = IFN_INPUT_RAW_TEXT;
        input.text = message.content;
        assert(ifn_serve_tokenizer_count(counter, &input, &config, &count) == IFN_OK);
        ifn_status status = ifn_tokenizer_encode(tokenizer, texts[i], strlen(texts[i]), 0, scratch,
                                                 NULL, 0, &needed);
        assert(status == IFN_BUFFER_TOO_SMALL || status == IFN_OK);
        assert(count == needed);
    }
    char wrong[65];
    memset(wrong, '0', 64);
    wrong[64] = 0;
    ifn_serve_tokenizer *rejected = (void *)1;
    assert(ifn_serve_tokenizer_open(argv[1], wrong, &rejected) != IFN_OK && !rejected);
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    ifn_serve_tokenizer_close(counter);
    puts("serve tokenizer: canonical chat/raw parity and checksum refusal passed");
    return 0;
}
