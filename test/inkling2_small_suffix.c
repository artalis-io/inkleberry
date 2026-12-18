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
