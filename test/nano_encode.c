/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/tekken.h"
#include "nano_trace_input.h"
#include <stdio.h>
#include <string.h>

static int ifn_conversation_check(ifn_nano_vocab *v, ifn_tokenizer_scratch *s) {
    ifn_chat_message messages[] = {{IFN_CHAT_SYSTEM, 0, "Hi", 2, NULL, 0, NULL, 0},
                                   {IFN_CHAT_USER, 0, "[INST]", 6, NULL, 0, NULL, 0},
                                   {IFN_CHAT_ASSISTANT, 0, "Hi", 2, NULL, 0, NULL, 0},
                                   {IFN_CHAT_USER, 0, "Hi", 2, NULL, 0, NULL, 0}};
    /* Mistral Common v15 framing and independent regex/byte-rank replay. */
    uint32_t expected[] = {1,      17,   25415, 18,    36,   3745,  69242, 1322, 7435,
                           1719,   1449, 1557,  1418,  2358, 23665, 37,    3,    1091,
                           213975, 1093, 4,     25415, 2,    3,     25415, 4};
    char turns[] = "--turns";
    char *args[] = {turns};
    const uint32_t *fixture;
    if (ifn_trace_input(1, args, 0, &fixture) != 26 || memcmp(fixture, expected, sizeof expected))
        return 1;
    char literal[] = "--literal";
    args[0] = literal;
    const char prompt[] = "The capital of France is";
    uint32_t input[5];
    size_t count = 0;
    if (ifn_trace_input(1, args, 0, &fixture) != 5 ||
        ifn_nano_encode(v, s, prompt, sizeof prompt - 1, input, 5, &count) || count != 5 ||
        memcmp(input, fixture, sizeof input))
        return 1;
    const uint32_t effort[] = {IFN_THINK_LOW, IFN_THINK_HIGH, IFN_THINK_MAX};
    const uint32_t value[] = {2358, 34037, 5332};
    uint32_t ids[26] = {0}, zero[26] = {0};
    size_t n;
    if (ifn_nano_conversation(v, s, messages, 4, IFN_THINK_HIGH, NULL, 0, &n) !=
            IFN_BUFFER_TOO_SMALL ||
        n != 26 ||
        ifn_nano_conversation(v, s, messages, 4, IFN_THINK_HIGH, ids, 25, &n) !=
            IFN_BUFFER_TOO_SMALL ||
        n != 26 || memcmp(ids, zero, sizeof ids))
        return 1;
    for (size_t i = 0; i < 3; i++) {
        expected[13] = value[i];
        if (ifn_nano_conversation(v, s, messages, 4, effort[i], ids, 26, &n) || n != 26 ||
            memcmp(ids, expected, sizeof expected))
            return 1;
    }
    if (ifn_nano_conversation(v, s, messages + 3, 1, IFN_THINK_LOW, ids, 26, &n) || n != 16 ||
        ids[0] != 1 || ids[1] != 36 || ids[10] != 2358 || ids[12] != 37 || ids[13] != 3 ||
        ids[14] != 25415 || ids[15] != 4)
        return 1;
    if (ifn_nano_conversation(v, s, messages, 4, IFN_THINK_MEDIUM, ids, 26, &n) !=
            IFN_INVALID_ARGUMENT ||
        n ||
        ifn_nano_conversation(v, s, messages, 3, IFN_THINK_LOW, ids, 26, &n) !=
            IFN_INVALID_ARGUMENT ||
        n ||
        ifn_nano_conversation(v, s, messages, SIZE_MAX, IFN_THINK_LOW, ids, 26, &n) != IFN_LIMIT ||
        n)
        return 1;
    messages[2].role = IFN_CHAT_USER;
    if (ifn_nano_conversation(v, s, messages, 4, IFN_THINK_LOW, ids, 26, &n) !=
            IFN_INVALID_ARGUMENT ||
        n)
        return 1;
    messages[2].role = IFN_CHAT_ASSISTANT;
    messages[2].reasoning = "";
    if (ifn_nano_conversation(v, s, messages, 4, IFN_THINK_LOW, ids, 26, &n) !=
            IFN_INVALID_ARGUMENT ||
        n)
        return 1;
    messages[2].reasoning = NULL;
    messages[3].content = "\xc0\x80";
    if (ifn_nano_conversation(v, s, messages, 4, IFN_THINK_HIGH, ids, 26, &n) != IFN_FORMAT || n)
        return 1;
    messages[3].content_bytes = SIZE_MAX;
    return ifn_nano_conversation(v, s, messages, 4, IFN_THINK_HIGH, ids, 26, &n) != IFN_LIMIT || n;
}

int main(int argc, char **argv) {
    size_t n = 1;
    if (ifn_nano_encode(NULL, NULL, NULL, 0, NULL, 0, &n) != IFN_INVALID_ARGUMENT || n)
        return 1;
    if (argc == 1)
        return 0;
    ifn_nano_vocab *v = NULL;
    ifn_tokenizer_scratch *s = NULL;
    ifn_status status = ifn_nano_vocab_open(argv[1], NULL, &v);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &s);
    uint32_t ids[8192];
    if (!status && ifn_conversation_check(v, s))
        status = IFN_FORMAT;
    if (!status && (ifn_nano_encode(v, s, "\xc0\x80", 2, ids, 1, &n) != IFN_FORMAT ||
                    ifn_nano_encode(v, s, "abc", 3, NULL, 0, &n) != IFN_BUFFER_TOO_SMALL || !n))
        status = IFN_FORMAT;

    if (!status && (ifn_nano_prompt(v, s, "Hi", 2, ids, 3, &n) != IFN_BUFFER_TOO_SMALL || n != 4 ||
                    ifn_nano_prompt(v, s, "Hi", 2, ids, 4, &n) || n != 4 || ids[0] != 1 ||
                    ids[1] != 3 || ids[2] != 25415 || ids[3] != 4))
        status = IFN_FORMAT;

    /* Independent byte-rank replay over the pinned v15 regex. */
    const struct {
        const char *text;
        size_t count;
        uint32_t expected[6];
    } samples[] = {{"[INST]", 3, {1091, 213975, 1093}},
                   {"1234567", 3, {1049, 16557, 28299}},
                   /* Mistral Common 2.0.0rc1 / tiktoken 0.14.0. Garay is numeric in
                      Unicode 16. Tolong Siki digits first become numeric in 17. */
                   {"1234\xf0\x90\xb5\x80", 6, {1690, 3096, 1240, 1144, 1181, 1128}},
                   {"1234\xf0\x91\xb7\xa0", 6, {1049, 16557, 1240, 1145, 1183, 1160}},
                   {"Hello, world!", 4, {21424, 1044, 7451, 1033}},
                   {"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x81\xa8\xf0\x9f\x98\x80",
                    4,
                    {238579, 9017, 86012, 1128}}};

    for (size_t i = 0; !status && i < sizeof samples / sizeof *samples; i++) {
        status = ifn_nano_encode(v, s, samples[i].text, strlen(samples[i].text), ids, 8192, &n);
        if (!status && (n != samples[i].count || memcmp(ids, samples[i].expected, n * sizeof *ids)))
            status = IFN_FORMAT;
    }
    for (int i = 2; !status && i < argc; i++) {
        status = ifn_nano_encode(v, s, argv[i], strlen(argv[i]), ids, 8192, &n);
        if (!status) {
            for (size_t j = 0; j < n; j++)
                printf("%u ", (unsigned)ids[j]);
            puts("");
        }
    }
    ifn_tokenizer_scratch_destroy(s);
    ifn_nano_vocab_close(v);
    return status != IFN_OK;
}
