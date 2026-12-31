/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private CPU trace. Pipe only to the local qualification harness. */
#include "cpu/nemochonk/lane.h"
#include "nano_trace_input.h"
#include <stdio.h>
#include <stdlib.h>

static bool ifn_put(const void *p, size_t n) {
    return fwrite(p, 4, n, stdout) == n;
}

static ifn_status ifn_capture(void *context, const ifn_nano_trace *t) {
    size_t pos = *(size_t *)context;
    if (!ifn_put(t->input, 3072))
        return IFN_IO;
    if (t->gdp) {
        const ifn_nano_workspace *g = t->gdp;
        if (!ifn_put(g->projected, 16896) || !ifn_put(g->conv, 16896) ||
            !ifn_put(t->next->state, 24 * 64 * 128) || !ifn_put(g->gated, 1536))
            return IFN_IO;
    } else {
        const ifn_nano_query *q = t->query;
        const ifn_nano_cache *c = t->cache;
        if (!ifn_put(q->q, 4096) || !ifn_put(q->iq, 512) || !ifn_put(q->coeff, 4) ||
            !ifn_put(c->index + 128 * pos, 128) || !ifn_put(c->keys + 256 * pos, 256) ||
            !ifn_put(c->values + 256 * pos, 256) || !ifn_put(q->ids, pos + 1) ||
            !ifn_put(q->attended, 4096))
            return IFN_IO;
    }
    if (!ifn_put(t->update, 3072))
        return IFN_IO;
    const ifn_nano_feed *w = t->feed;
    if (w) {
        if (!ifn_put(w->feed, 3072) || !ifn_put(w->hidden, t->block->w1.rows) ||
            !ifn_put(w->shared, 3072))
            return IFN_IO;
        if (t->block->ffn == 'E') {
            uint32_t ids[10];
            for (size_t i = 0; i < 10; i++)
                ids[i] = (uint32_t)w->experts.chosen[i];
            if (!ifn_put(w->shortcut, 3072) || !ifn_put(w->logits, 512) || !ifn_put(ids, 10) ||
                !ifn_put(w->experts.weights, 10) || !ifn_put(w->latent, 768) ||
                !ifn_put(w->experts.individual, 7680) || !ifn_put(w->experts.sum, 768) ||
                !ifn_put(w->normalized, 768) || !ifn_put(w->routed, 3072))
                return IFN_IO;
        }
    }
    return ifn_put(t->streams->x, 9216) ? IFN_OK : IFN_IO;
}

int main(int argc, char **argv) {
    const uint32_t *tokens;
    size_t count = ifn_trace_input(argc, argv, 2, &tokens);
    if (!count)
        return 1;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_lane *lane = NULL;
    float *out = malloc(262144 * sizeof(float));
    if (!out)
        return 1;
    ifn_status status = ifn_nano_open(argv[1], count, NULL, &owner);
    if (!status)
        status = ifn_nano_lane_create(&owner, NULL, &lane);
    for (size_t t = 0; !status && t < count; t++) {
        status = ifn_nano_step(lane, tokens[t], out, 262144, NULL, NULL, ifn_capture, &t);
        if (!status && !ifn_put(out, 262144))
            status = IFN_IO;
    }
    ifn_nano_lane_destroy(lane);
    ifn_nano_close(&owner);
    free(out);
    return status || fflush(stdout);
}
