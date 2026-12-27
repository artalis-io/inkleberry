/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/tekken.h"
#include <string.h>

static int ifn_reply_check(void) {
    ifn_nano_reply a = {0}, b = {0};
    bool visible = true;
    if (ifn_nano_reply_push(NULL, 2, &visible) != IFN_INVALID_ARGUMENT || visible ||
        ifn_nano_reply_push(&a, 34, NULL) != IFN_INVALID_ARGUMENT || a.count ||
        ifn_nano_reply_push(&a, 34, &visible) || visible ||
        ifn_nano_reply_push(&b, 1000, &visible) || !visible ||
        ifn_nano_reply_push(&a, 1000, &visible) || visible ||
        ifn_nano_reply_push(&b, 34, &visible) != IFN_FORMAT || visible ||
        ifn_nano_reply_push(&b, 1000, &visible) != IFN_FORMAT || visible ||
        ifn_nano_reply_push(&a, 35, &visible) || visible ||
        ifn_nano_reply_push(&a, 262143, &visible) || !visible || a.done ||
        ifn_nano_reply_push(&a, 2, &visible) || visible || !a.done || a.count != 5 ||
        ifn_nano_reply_push(&a, 1000, &visible) != IFN_FORMAT || visible)
        return 1;
    ifn_nano_reply limit = {0};
    for (size_t i = 0; i < 8192; ++i)
        if (ifn_nano_reply_push(&limit, 1000, &visible) || !visible)
            return 1;
    return ifn_nano_reply_push(&limit, 2, &visible) != IFN_LIMIT || visible || limit.done;
}

static int ifn_answer_check(void) {
    const struct {
        uint32_t tokens[6];
        size_t count, first;
        ifn_status status;
    } trials[] = {{{2}, 1, 0, IFN_OK},
                  {{25415, 2}, 2, 0, IFN_OK},
                  {{34, 25415, 35, 1049, 2}, 5, 3, IFN_OK},
                  {{34, 35, 2}, 3, 2, IFN_OK},
                  {{34, 25415, 2}, 3, 0, IFN_FORMAT},
                  {{34, 34, 35, 2}, 4, 0, IFN_FORMAT},
                  {{35, 2}, 2, 0, IFN_FORMAT},
                  {{25415, 34, 35, 2}, 4, 0, IFN_FORMAT},
                  {{2, 25415, 2}, 3, 0, IFN_FORMAT},
                  {{34, 9, 35, 2}, 4, 0, IFN_UNSUPPORTED},
                  {{9, 2}, 2, 0, IFN_UNSUPPORTED},
                  {{262144, 2}, 2, 0, IFN_FORMAT},
                  {{25415}, 1, 0, IFN_FORMAT}};

    size_t first;
    for (size_t i = 0; i < sizeof trials / sizeof *trials; i++) {
        first = SIZE_MAX;
        if (ifn_nano_answer(trials[i].tokens, trials[i].count, &first) != trials[i].status ||
            first != trials[i].first)
            return 1;
    }
    return ifn_nano_answer(trials[0].tokens, SIZE_MAX, &first) != IFN_LIMIT || first;
}

int main(int argc, char **argv) {
    ifn_nano_vocab *v = NULL;
    if (ifn_reply_check() || ifn_answer_check() ||
        ifn_nano_vocab_open(NULL, NULL, &v) != IFN_INVALID_ARGUMENT || v ||
        ifn_nano_rank(NULL, "x", 1) != -1)
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2 || ifn_nano_vocab_open(argv[1], NULL, &v))
        return 1;
    const void *bytes = NULL;
    size_t n = 0;
    int failed = ifn_nano_decode(v, 1, &bytes, &n) != IFN_NOT_FOUND ||
                 ifn_nano_decode(v, UINT32_MAX, &bytes, &n) != IFN_NOT_FOUND ||
                 ifn_nano_rank(v, "**", 2) != 1468;
    for (uint32_t id = 1000; !failed && id < 262144; id++) {
        failed = ifn_nano_decode(v, id, &bytes, &n) || !n ||
                 ifn_nano_rank(v, bytes, n) != (int32_t)id ||
                 (id < 1256 && (n != 1 || *(const unsigned char *)bytes != id - 1000));
    }
    ifn_nano_vocab_close(v);
    return failed;
}
