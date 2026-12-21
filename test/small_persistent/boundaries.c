/* SPDX-License-Identifier: Apache-2.0 */
/* Replay interruptions at exact layer entry, independent of host timing. */
#include "executor.h"
#include <stdio.h>
#include "sha256.h"

static bool ifn_cut(void *ctx, size_t layer) {
    return layer == *(size_t *)ctx;
}

static int ifn_probe(ifn_executor *w, const int *prompt, unsigned char hash[32]) {
    ifn_sha256 h;
    ifn_sha256_init(&h);
    int id;
    for (int i = 0; i < 4; i++) {
        if (ifn_evaluate_one(w, i ? &id : prompt, i ? 1 : 33, &id) ||
            !ifn_sha256_update(&h, w->logits, sizeof w->logits))
            return 1;
    }
    ifn_sha256_final(&h, hash);
    return ifn_reset_one(w);
}

static int ifn_cases(ifn_executor *w, const int *prompt) {
    unsigned char baseline[32], digest[32];
    if (ifn_probe(w, prompt, baseline))
        return 1;
    size_t splits[] = {0, 11, 23, 24, 36, 47};
    for (int decode = 0; decode <= 1; decode++) {
        for (size_t i = 0; i < sizeof splits / sizeof *splits; ++i) {
            int id = 0;
            if (decode && ifn_evaluate_one(w, prompt, 33, &id))
                return 1;
            w->request = &splits[i];
            w->interrupt = ifn_cut;
            ifn_status rc = ifn_step(w, decode ? &id : prompt, decode ? 1 : 33);
            w->interrupt = NULL;
            w->request = NULL;
            if (rc != IFN_CANCELLED || w->split != (int)splits[i] || w->poisoned ||
                ifn_probe(w, prompt, digest) || memcmp(baseline, digest, sizeof digest))
                return 1;
            printf("decode=%d split=%zu replay=exact\n", decode, splits[i]);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int prompt[33];
    FILE *f = fopen(argv[2], "r");
    if (!f)
        return 1;
    for (int i = 0; i < 33; ++i)
        if (fscanf(f, "%d", &prompt[i]) != 1) {
            fclose(f);
            return 1;
        }
    fclose(f);
    ifn_small_mapped *m = calloc(1, sizeof *m);
    ifn_executor *w = calloc(1, sizeof *w);
    int fail = !m || !w || ifn_small_map(m, argv[1], NULL);
    if (!fail) {
        ifn_small_plan plan;
        fail = ifn_execution_plan(1, false, &plan) || ifn_prepare(w, m, NULL, &plan, 0) ||
               ifn_cases(w, prompt);
        fail |= ifn_worker_close(w);
        ifn_small_unmap(m);
    }
    free(w);
    free(m);
    return fail;
}
