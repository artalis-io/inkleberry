/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private single-turn qualification consumer. Never print raw model bytes. */
#include "cpu/nemochonk/lane.h"
#include "nemochonk/tekken.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ifn_status ifn_reply(const ifn_nano_vocab *v, ifn_nano_lane *lane, const uint32_t *tokens,
                            size_t n, float *logits) {
    for (size_t i = 0; i < n; i++) {
        bool last = i + 1 == n;
        ifn_status status = ifn_nano_step(lane, tokens[i], last ? logits : NULL, last ? 262144u : 0,
                                          NULL, NULL, NULL, NULL);
        if (status)
            return status;
    }
    for (size_t i = 0; i < 8; i++) {
        uint32_t best = 0;
        for (uint32_t id = 1; id < 262144; id++)
            if (logits[id] > logits[best])
                best = id;
        printf("token %u", (unsigned)best);
        if (best >= 1000) {
            const void *bytes;
            size_t length;
            ifn_status status = ifn_nano_decode(v, best, &bytes, &length);
            if (status)
                return status;
            printf(" bytes ");
            for (size_t j = 0; j < length; j++)
                printf("%02x", (unsigned)((const unsigned char *)bytes)[j]);
        }
        puts("");
        fflush(stdout);
        if (best == 2 || i == 7)
            break;
        ifn_status status = ifn_nano_step(lane, best, logits, 262144, NULL, NULL, NULL, NULL);
        if (status)
            return status;
    }
    return IFN_OK;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    ifn_nano_vocab *v = NULL;
    ifn_tokenizer_scratch *s = NULL;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_lane *lane = NULL;
    uint32_t tokens[8192];
    size_t n = 0;
    ifn_status status = ifn_nano_vocab_open(argv[1], NULL, &v);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &s);
    if (!status)
        status = ifn_nano_prompt(v, s, argv[2], strlen(argv[2]), tokens, 8192 - 7, &n);
    ifn_tokenizer_scratch_destroy(s);
    if (!status)
        status = ifn_nano_open(argv[1], n + 7, NULL, &owner);
    if (!status)
        status = ifn_nano_lane_create(&owner, NULL, &lane);
    float *logits = NULL;
    if (!status) {
        logits = malloc(262144 * sizeof *logits);
        if (!logits)
            status = IFN_OUT_OF_MEMORY;
    }
    if (!status)
        status = ifn_reply(v, lane, tokens, n, logits);
    if (status)
        fprintf(stderr, "Nano chat status %u at %zu\n", (unsigned)status,
                ifn_nano_lane_position(lane));
    free(logits);
    ifn_nano_lane_destroy(lane);
    ifn_nano_close(&owner);
    ifn_nano_vocab_close(v);
    return status != IFN_OK;
}
