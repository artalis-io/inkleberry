/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Replay token histories through the existing lookup index. Return only
 * matching prefix lengths. A miss is -1, a rejected first guess is 0. */
#include "lookup.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    ifn_lookup *index = calloc(1, sizeof *index);
    int status = 1;
    unsigned prompts, outputs;
    if (!index)
        return status;
    int fields;
    while ((fields = scanf("%u%u", &prompts, &outputs)) == 2) {
        if (!prompts || prompts > 8192 || outputs < 2 || outputs > 131072)
            goto done;
        ifn_lookup_reset(index);
        for (unsigned i = 0; i < prompts; ++i) {
            int id;
            if (scanf("%d", &id) != 1)
                goto done;
            ifn_lookup_push(index, id);
        }
        static int32_t tokens[131072];
        for (unsigned i = 0; i < outputs; ++i) {
            int token;
            if (scanf("%d", &token) != 1)
                goto done;
            tokens[i] = token;
        }
        for (unsigned i = 1; i < outputs; ++i) {
            int32_t proposal[7];
            ifn_lookup_push(index, tokens[i - 1]);
            if (!ifn_lookup_match(index, proposal)) {
                printf("-1 ");
                continue;
            }
            unsigned n = 0;
            while (n < 7 && i + n < outputs && proposal[n] == tokens[i + n])
                ++n;
            printf("%u ", n);
        }
        puts("");
    }
    status = fields == EOF && feof(stdin) && !ferror(stdin) && !ferror(stdout) ? 0 : 1;
done:
    free(index);
    return status;
}
