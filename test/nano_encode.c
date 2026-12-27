/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/tekken.h"
#include <stdio.h>
#include <string.h>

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
        uint32_t expected[4];
    } samples[] = {{"[INST]", 3, {1091, 213975, 1093}},
                   {"1234567", 3, {1049, 16557, 28299}},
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
