/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification-only exact user-chat count through the public host API. */
#include <ifn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    FILE *file = fopen(argv[2], "rb");
    if (!file)
        return 2;
    size_t capacity = 1024 * 1024;
    char *text = malloc(capacity + 1);
    if (!text) {
        fclose(file);
        return 2;
    }
    size_t bytes = fread(text, 1, capacity + 1, file);
    int failed = ferror(file) || bytes > capacity;
    fclose(file);
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_status status = failed ? IFN_LIMIT : ifn_tokenizer_open(argv[1], NULL, &tokenizer);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &scratch);
    ifn_chat_message message = {0};
    message.role = IFN_CHAT_USER;
    message.content = text;
    message.content_bytes = bytes;
    ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
    size_t tokens = 0;
    uint32_t prefix = 0;
    if (!status) {
        status =
            ifn_chat_encode(tokenizer, &message, 1, &options, scratch, NULL, 0, &tokens, &prefix);
        if (status == IFN_BUFFER_TOO_SMALL)
            status = IFN_OK;
    }
    if (!status)
        printf("%zu\n", tokens);
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    free(text);
    return status ? 1 : 0;
}
