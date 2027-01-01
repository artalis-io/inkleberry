/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_REPLAY_H
#define IFN_ORDERED_REPLAY_H
#include <stdint.h>
#ifdef IFN_FIXED_REPLAY_CONTROL
#include "core/ordered/sparse_types.h"
typedef ifn_step_control ifn_replay_inputs;
#else
typedef float ifn_replay_inputs;
#endif

/* Original graph owns the node references. Release the executable first.
 * Exclusive owner, stable device spans, drained streams before disposal. */
typedef struct {
    void *graph, *exec;
    void *index[8], *select[8], *attention[8];
    unsigned launches;
} ifn_ordered_replay;

#ifdef __cplusplus
extern "C" {
#endif
int ifn_checked_capture_begin(void *stream);
int ifn_checked_capture_end(ifn_ordered_replay *, void *stream, int discard);
int ifn_checked_capture_embed(const uint16_t *table, const float *params, float *rows,
                              void *stream);
int ifn_checked_replay(ifn_ordered_replay *, ifn_replay_inputs *params, unsigned token,
                       unsigned position, void *stream);
int ifn_checked_release_exec(void *);
int ifn_checked_release_graph(void *);
#ifdef __cplusplus
}
#endif

static inline int ifn_ordered_replay_close(ifn_ordered_replay *p) {
    if (p->exec && ifn_checked_release_exec(p->exec))
        return 1;
    p->exec = 0;
    if (p->graph && ifn_checked_release_graph(p->graph))
        return 1;
    p->graph = 0;
    return 0;
}
#endif
