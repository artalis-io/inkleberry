/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Small qualification only. Search committed IDs in reverse order.
 * No draft model or future continuation may be consulted here. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

int32_t ifn_small_suffix_next(const int32_t *ids, size_t count) {
    enum { length = 4, window = 8192 };
    if (!ids || count <= length)
        return -1;
    const size_t first = count > window ? count - window : 0;
    for (size_t next = count - 1; next >= first + length; --next) {
        if (ids[next - 1] == ids[count - 1] &&
            !memcmp(ids + next - length, ids + count - length, length * sizeof(*ids)))
            return ids[next];
    }
    return -1;
}

/* Only draft when all longest matches in the committed window agree.
 * A longer match supersedes any conflict at a shorter length. */
int32_t ifn_small_suffix_consensus(const int32_t *ids, size_t count) {
    enum { window = 8192, maximum = 16 };
    if (!ids || count < 3)
        return -1;
    const size_t first = count > window ? count - window : 0;
    size_t best = 1;
    int32_t guess = -1;
    for (size_t next = first + 2; next < count; ++next) {
        if (ids[next - 1] != ids[count - 1] || ids[next - 2] != ids[count - 2])
            continue;
        size_t length = 2;
        while (length < maximum && length < next - first &&
               ids[next - length - 1] == ids[count - length - 1])
            ++length;
        if (length > best) {
            best = length;
            guess = ids[next];
        } else if (length == best && ids[next] != guess) {
            guess = -1;
        }
    }
    return guess;
}

#ifdef IFN_SMALL_SUFFIX_REPLAY
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    static int32_t ids[32768];
    unsigned prompt, outputs;
    int fields;
    while ((fields = scanf("%u%u", &prompt, &outputs)) == 2) {
        if (!prompt || prompt > 32768 || outputs < 2 || outputs > 32768 - prompt)
            return 1;
        for (size_t i = 0; i < prompt + outputs; ++i) {
            if (scanf("%" SCNd32, &ids[i]) != 1 || ids[i] < 0)
                return 1;
            if (i >= prompt && i + 1 < prompt + outputs)
                printf("%" PRId32 " ", ifn_small_suffix_next(ids, i + 1));
        }
        puts("");
    }
    return fields == EOF && feof(stdin) && !ferror(stdin) && !ferror(stdout) ? 0 : 1;
}
#endif
