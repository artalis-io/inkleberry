/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification-only exact template counts through public host/adapter APIs. */
#include <ifn.h>
#include <serving/ifn_tools_inkling.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    ifn_tokenizer *tokenizer;
    ifn_tokenizer_scratch *scratch;
} ifn_context_codec;

static ifn_status ifn_context_encode(void *context, const char *p, size_t n, uint32_t special,
                                     int32_t *out, size_t capacity, size_t *needed) {
    ifn_context_codec *c = context;
    return ifn_tokenizer_encode(c->tokenizer, p, n, special, c->scratch, out, capacity, needed);
}

static ifn_status ifn_context_decode(void *context, int32_t id, const void **out, size_t *bytes) {
    return ifn_tokenizer_decode(((ifn_context_codec *)context)->tokenizer, id, 0, out, bytes);
}

static void *ifn_context_allocate(void *context, size_t bytes) {
    (void)context;
    return malloc(bytes);
}

static void ifn_context_release(void *context, void *pointer) {
    (void)context;
    free(pointer);
}

int main(int argc, char **argv) {
    if (argc != 3 && (argc != 4 || (strcmp(argv[3], "--tools") && strcmp(argv[3], "--ids"))))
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
    size_t tokens = 0;
    if (!status && argc == 4 && !strcmp(argv[3], "--tools")) {
        ifn_context_codec context = {tokenizer, scratch};
        ifn_tool_codec codec = {&context, ifn_context_encode, ifn_context_decode};
        const ifn_tool_api *api = ifn_inkling_tools_api();
        ifn_tool_turn *turn = NULL;
        size_t owned = 0;
        ifn_infer_allocator allocator = {NULL, ifn_context_allocate, ifn_context_release};
        status = api->create(&codec, allocator, (ifn_infer_bytes){text, bytes}, 0, &turn, &owned);
        if (!status)
            status = api->prepare(turn);
        if (!status)
            tokens = (size_t)api->input(turn)->token_count;
        api->destroy(turn);
    } else if (!status) {
        ifn_chat_message message = {0};
        message.role = IFN_CHAT_USER;
        message.content = text;
        message.content_bytes = bytes;
        ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
        uint32_t prefix = 0;
        status =
            ifn_chat_encode(tokenizer, &message, 1, &options, scratch, NULL, 0, &tokens, &prefix);
        if (status == IFN_BUFFER_TOO_SMALL)
            status = IFN_OK;
        if (!status && argc == 4) {
            int32_t *ids = tokens && tokens <= 65536 ? malloc(tokens * sizeof *ids) : NULL;
            if (!ids)
                status = IFN_LIMIT;
            else {
                size_t written = 0;
                status = ifn_chat_encode(tokenizer, &message, 1, &options, scratch, ids, tokens,
                                         &written, &prefix);
                if (!status && written != tokens)
                    status = IFN_INVALID_ARGUMENT;
                if (!status) {
                    putchar('[');
                    for (size_t i = 0; i < written; i++)
                        printf("%s%d", i ? "," : "", (int)ids[i]);
                    puts("]");
                }
                free(ids);
            }
        }
    }
    if (!status && (argc == 3 || !strcmp(argv[3], "--tools")))
        printf("%zu\n", tokens);
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_tokenizer_close(tokenizer);
    free(text);
    return status ? 1 : 0;
}
