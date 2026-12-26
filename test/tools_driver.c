/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "tools_codec.h"
#include <ifn_core.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <stdbool.h>
static size_t ifn_tool_test_live;
static bool ifn_tool_test_fail;

static void *ifn_tool_test_alloc(void *context, size_t bytes) {
    (void)context;
    if (ifn_tool_test_fail)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        ifn_tool_test_live++;
    return p;
}

static void ifn_tool_test_free(void *context, void *p) {
    (void)context;
    if (p) {
        assert(ifn_tool_test_live);
        ifn_tool_test_live--;
        free(p);
    }
}

typedef struct {
    ifn_tokenizer *tokenizer;
    ifn_tokenizer_scratch *scratch;
} ifn_tool_test_native;

static ifn_status ifn_tool_test_native_encode(void *context, const char *p, size_t n,
                                              uint32_t special, int32_t *out, size_t cap,
                                              size_t *needed) {
    ifn_tool_test_native *c = context;
    return ifn_tokenizer_encode(c->tokenizer, p, n, special, c->scratch, out, cap, needed);
}

static ifn_status ifn_tool_test_native_decode(void *context, int32_t id, const void **out,
                                              size_t *bytes) {
    ifn_tool_test_native *c = context;
    return ifn_tokenizer_decode(c->tokenizer, id, 0, out, bytes);
}

int main(int argc, char **argv) {
    assert(argc >= 3 && argc <= 5);
    ifn_tool_codec codec = ifn_tool_test_codec();
    ifn_tool_test_native native = {0};
    if (argc == 5) {
        assert(!ifn_tokenizer_open(argv[4], NULL, &native.tokenizer));
        assert(!ifn_tokenizer_scratch_create(NULL, &native.scratch));
        codec = (ifn_tool_codec){&native, ifn_tool_test_native_encode, ifn_tool_test_native_decode};
    }
    char body[65537];
    FILE *f = fopen(argv[1], "rb");
    assert(f);
    size_t bytes = fread(body, 1, sizeof body, f);
    fclose(f);
    assert(bytes < sizeof body);
    ifn_tool_test_fail = argc > 3 && !strcmp(argv[3], "oom");
    const char *mode = argc > 3 ? argv[3] : "";
    bool image = !strcmp(mode, "image") || !strcmp(mode, "image-limit") ||
                 !strcmp(mode, "image-reasoning") || !strcmp(mode, "image-limit-reasoning");
    bool limit = !strcmp(mode, "limit") || !strcmp(mode, "image-limit") ||
                 !strcmp(mode, "image-limit-reasoning");
    uint32_t flags = !strcmp(mode, "image-reasoning") || !strcmp(mode, "image-limit-reasoning")
                         ? IFN_INFER_OUTPUT_REASONING
                         : 0;
    const ifn_tool_image_api *images = ifn_inkling_images_api();
    const ifn_tool_api *a = image ? images->base : ifn_inkling_tools_api();
    ifn_tool_turn *t = NULL;
    size_t owned = 0;
    ifn_infer_allocator allocator = {NULL, ifn_tool_test_alloc, ifn_tool_test_free};
    ifn_infer_bytes request = {body, bytes};
    ifn_status status = image ? images->create(&codec, allocator, request, flags, 512, &t, &owned)
                              : a->create(&codec, allocator, request, flags, &t, &owned);
    if (!status)
        status = a->prepare(t);
    printf("{\"prepared_status\":%u,\"prompt_tokens\":[", status);
    if (!status) {
        ifn_infer_input_v1 *input = a->input(t);
        for (size_t i = 0; i < input->token_count; i++)
            printf("%s%d", i ? "," : "", (int)input->tokens[i]);
    }
    printf("],\"deltas\":[");
    bool comma = false;
    f = fopen(argv[2], "r");
    assert(f);
    int token;
    while (!status && fscanf(f, "%d", &token) == 1) {
        status = a->push(t, (int32_t)token);
        while (!status) {
            ifn_infer_bytes delta;
            status = a->next(t, 42, &delta);
            if (status || !delta.bytes)
                break;
            printf("%s%.*s", comma ? "," : "", (int)delta.bytes, (const char *)delta.data);
            comma = true;
        }
    }
    fclose(f);
    if (!status)
        status = a->finish(t, limit ? IFN_FINISH_OUTPUT_LIMIT_V1 : IFN_FINISH_EOS_V1);
    while (!status) {
        ifn_infer_bytes delta;
        status = a->next(t, 42, &delta);
        if (status || !delta.bytes)
            break;
        printf("%s%.*s", comma ? "," : "", (int)delta.bytes, (const char *)delta.data);
        comma = true;
    }
    printf("],\"status\":%u", status);
    if (!status) {
        ifn_infer_bytes message;
        status = a->message(t, 42, &message);
        if (!status)
            printf(",\"message\":%.*s", (int)message.bytes, (const char *)message.data);
    }
    a->destroy(t);
    ifn_tokenizer_scratch_destroy(native.scratch);
    ifn_tokenizer_close(native.tokenizer);
    printf(",\"live\":%zu}\n", ifn_tool_test_live);
    return ifn_tool_test_live ? 1 : 0;
}
