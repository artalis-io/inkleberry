/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Byte tokenizer with one boundary-sensitive merge; never model-quality evidence. */
#ifndef IFN_TEST_TOOLS_CODEC_H
#define IFN_TEST_TOOLS_CODEC_H
#include <serving/ifn_tools_inkling.h>
#include <string.h>

static const struct {
    const char *tag;
    int32_t id;
} ifn_tool_test_tags[] = {
    {"<|message_user|>", 200000},     {"<|message_model|>", 200001},
    {"<|message_system|>", 200002},   {"<|message_tool|>", 200003},
    {"<|content_image|>", 200005},    {"<|unused_200054|>", 200054},
    {"<|content_text|>", 200004},     {"<|content_model_end_sampling|>", 200006},
    {"<|content_thinking|>", 200008}, {"<|end_message|>", 200010},
    {"<|content_xml|>", 200024},      {"<|content_invoke_tool_json|>", 200049}};

static inline ifn_status ifn_tool_test_encode(void *context, const char *p, size_t bytes,
                                              uint32_t special, int32_t *out, size_t cap,
                                              size_t *needed) {
    (void)context;
    size_t count = 0;
    for (size_t at = 0; at < bytes;) {
        int32_t id = (unsigned char)p[at];
        size_t take = 1;
        if (special)
            for (unsigned j = 0; j < sizeof ifn_tool_test_tags / sizeof *ifn_tool_test_tags; j++) {
                size_t n = strlen(ifn_tool_test_tags[j].tag);
                if (n <= bytes - at && !memcmp(p + at, ifn_tool_test_tags[j].tag, n)) {
                    id = ifn_tool_test_tags[j].id;
                    take = n;
                    break;
                }
            }
        if (take == 1 && at + 1 < bytes && p[at] == ':' && p[at + 1] == '"') {
            id = 256;
            take = 2;
        }
        if (count < cap && out)
            out[count] = id;
        count++;
        at += take;
    }
    *needed = count;
    return count > cap ? IFN_BUFFER_TOO_SMALL : IFN_OK;
}

static inline ifn_status ifn_tool_test_decode(void *context, int32_t id, const void **out,
                                              size_t *bytes) {
    const unsigned char *table = context;
    /* Fixtures initialize once before any test worker starts. */
    if (id == 256) {
        *out = ":\"";
        *bytes = 2;
        return IFN_OK;
    }
    if (id < 0 || id > 255)
        return IFN_INVALID_ARGUMENT;
    *out = &table[id];
    *bytes = 1;
    return IFN_OK;
}

static inline ifn_tool_codec ifn_tool_test_codec(void) {
    /* Storage-free deterministic decode: immutable byte literals. */
    static unsigned char table[256];
    for (unsigned i = 0; i < 256; i++)
        table[i] = (unsigned char)i;
    return (ifn_tool_codec){table, ifn_tool_test_encode, ifn_tool_test_decode};
}
#endif
