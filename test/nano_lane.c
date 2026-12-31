/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/lane.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *ifn_deny(void *ctx, size_t n) {
    *(size_t *)ctx = n;
    return NULL;
}

static void ifn_unused(void *ctx, void *p) {
    (void)ctx;
    (void)p;
}

static bool ifn_cancel(void *ctx) {
    return ++*(size_t *)ctx == 6;
}

static int ifn_run(ifn_nano_checkpoint *owner, float *logits) {
    size_t calls = 0;
    ifn_options opts = IFN_OPTIONS_INIT;
    opts.context = &calls;
    opts.allocate = ifn_deny;
    opts.release = ifn_unused;
    ifn_nano_lane *lane = NULL;
    if (ifn_nano_lane_create(owner, &opts, &lane) != IFN_OUT_OF_MEMORY || !calls || lane)
        return 1;
    size_t full = calls;
    calls = 0;
    if (ifn_nano_lane_create_sized(owner, 0, &opts, &lane) != IFN_LIMIT || calls || lane ||
        ifn_nano_lane_create_sized(owner, 3, &opts, &lane) != IFN_LIMIT || calls || lane ||
        ifn_nano_lane_create_sized(owner, 1, &opts, &lane) != IFN_OUT_OF_MEMORY || !calls || lane ||
        full <= calls || full - calls != 8 * (256 + 256 + 128) * sizeof(float))
        return 1;
    if (ifn_nano_lane_create(owner, NULL, &lane))
        return 1;
    calls = 0;
    int failed =
        ifn_nano_step(lane, 1, logits, 1, NULL, NULL, NULL, NULL) != IFN_INVALID_ARGUMENT ||
        ifn_nano_step(lane, 262144, NULL, 0, NULL, NULL, NULL, NULL) != IFN_INVALID_ARGUMENT ||
        ifn_nano_step(lane, 1, NULL, 0, ifn_cancel, &calls, NULL, NULL) != IFN_CANCELLED ||
        ifn_nano_lane_position(lane) != 0;
    for (size_t pass = 0; !failed && pass < 2; pass++) {
        if (pass)
            ifn_nano_lane_reset(lane);
        for (size_t t = 0; t < 2; t++) {
            if (pass && !t) {
                if (ifn_nano_step(lane, 1, NULL, 0, NULL, NULL, NULL, NULL) ||
                    ifn_nano_lane_position(lane) != 1) {
                    failed = 1;
                    break;
                }
                continue;
            }
            float *out = logits + (pass * 2 + t) * 262144;
            ifn_status status =
                ifn_nano_step(lane, t ? 42u : 1u, out, 262144, NULL, NULL, NULL, NULL);
            if (status || ifn_nano_lane_position(lane) != t + 1 ||
                (pass && memcmp(out, logits + t * 262144, 262144 * sizeof(float)))) {
                fprintf(stderr, "pass %zu token %zu status %u\n", pass, t, (unsigned)status);
                failed = 1;
                break;
            }
            size_t best = 0;
            for (size_t i = 1; i < 262144; i++)
                if (out[i] > out[best])
                    best = i;
            printf("pass %zu token %zu greedy %zu logit %.9g\n", pass, t, best, (double)out[best]);
            fflush(stdout);
        }
        if (ifn_nano_step(lane, 1, NULL, 0, NULL, NULL, NULL, NULL) != IFN_LIMIT)
            failed = 1;
    }
    ifn_nano_lane_destroy(lane);
    return failed;
}

int main(int argc, char **argv) {
    ifn_nano_lane *lane = NULL;
    ifn_nano_lane_reset(NULL);
    ifn_nano_lane_destroy(NULL);
    if (ifn_nano_lane_create(NULL, NULL, &lane) != IFN_INVALID_ARGUMENT || lane ||
        ifn_nano_step(NULL, 0, NULL, 0, NULL, NULL, NULL, NULL) != IFN_INVALID_ARGUMENT)
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {0};
    if (ifn_nano_open(argv[1], 2, NULL, &owner))
        return 1;
    float *logits = malloc(4 * 262144 * sizeof(float));
    int failed = !logits || ifn_run(&owner, logits);
    free(logits);
    ifn_nano_close(&owner);
    return failed;
}
