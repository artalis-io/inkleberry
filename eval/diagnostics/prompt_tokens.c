/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Diagnostic consumer of the installed public host API; no inference internals. */
#include <ifn_chat.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    ifn_tokenizer *tokenizer = NULL;
    ifn_tokenizer_scratch *scratch = NULL;
    ifn_status status = ifn_tokenizer_open(argv[1], NULL, &tokenizer);
    if (status == IFN_OK)
        status = ifn_tokenizer_scratch_create(NULL, &scratch);
    ifn_chat_message message = {0};
    message.role = IFN_CHAT_USER;
    message.content = argv[2];
    message.content_bytes = strlen(argv[2]);
    ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
    int32_t ids[4096];
    size_t count = 0;
    uint32_t prefix = 0;
    if (status == IFN_OK)
        status = ifn_chat_encode(tokenizer, &message, 1, &options, scratch, ids,
                                 sizeof ids / sizeof *ids, &count, &prefix);
    if (status == IFN_OK) {
        putchar('[');
        for (size_t i = 0; i < count; i++)
            printf("%s%d", i ? "," : "", ids[i]);
        puts("]");
    }
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    return status != IFN_OK || ferror(stdout);
}
