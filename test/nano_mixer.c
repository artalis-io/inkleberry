/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/mixer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ifn_trial(ifn_safetensors *const *files, size_t count, ifn_nano_history *lanes,
                     ifn_nano_workspace *w, bool sequence) {
    ifn_nano_gdp g;
    if (ifn_nano_bind_gdp(files, count, 5, &g) != IFN_INVALID_ARGUMENT || g.q)
        return 1;
    if (ifn_nano_bind_gdp(files, count, 0, &g))
        return 1;
    float x[3072] = {0};
    const float signal[] = {1, 0.5f, -1, 2, 0.25f};
    for (size_t i = 0; i < (sequence ? 26u : 6u); i++) {
        if (!sequence && i == 5)
            memset(lanes, 0, 2 * sizeof *lanes);
        ifn_nano_history *current = lanes + i % 2, *next = lanes + 1 - i % 2;
        x[0] = signal[i % 5];
        if (ifn_nano_mixer(&g, ifn_cpu_bf16_dot, x, current, next, w, true) != IFN_CANCELLED)
            return 1;
        if (ifn_nano_mixer(&g, ifn_cpu_bf16_dot, x, current, next, w, false) ||
            next->position != (sequence ? i : i % 5) + 1)
            return 1;
        for (size_t h = 0; h < 24; h++) {
            if (sequence) {
                for (size_t r = 0; r < 64; r++)
                    for (size_t k = r ? 0 : 2; k < 128; k++)
                        if (next->state[h][r][k] != 0)
                            return 1;
            }
            printf("%.9g %.9g %.9g %.9g %.9g %.9g\n", w->projected[h * 128], w->conv[h * 128],
                   next->state[h][0][0], next->state[h][0][1], w->gated[h * 64], w->output[h]);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 3)
        return 1;
    ifn_safetensors *fixture = NULL;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_history *lanes = calloc(2, sizeof *lanes);
    ifn_nano_workspace *w = malloc(sizeof *w);
    int failed = 1;
    if (lanes && w) {
        bool sequence = argc == 3 && !strcmp(argv[1], "--sequence");
        if ((argc == 2 || sequence) && !ifn_safetensors_open(argv[argc - 1], NULL, &fixture))
            failed = ifn_trial(&fixture, 1, lanes, w, sequence);
        if (argc == 3 && !strcmp(argv[1], "--checkpoint") &&
            !ifn_nano_open(argv[2], 8192, NULL, &owner))
            failed = ifn_trial(owner.shards, 4, lanes, w, false);
    }
    free(w);
    free(lanes);
    ifn_safetensors_close(fixture);
    ifn_nano_close(&owner);
    return failed;
}
