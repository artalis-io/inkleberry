/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 tensorfish; Copyright (c) 2026 Artalis */
#ifndef IFN_MINI_SCHEDULE_H
#define IFN_MINI_SCHEDULE_H
#include "mini_geometry.h"
#include <stdbool.h>
#include <stdint.h>

#define IFN_MINI_LOOP_SPAN (IFN_INKLING_LOOP_END - IFN_INKLING_LOOP_START)
#define IFN_MINI_TAIL_VISIT (IFN_INKLING_LOOP_START + IFN_INKLING_LOOP_PASSES * IFN_MINI_LOOP_SPAN)
#if IFN_MINI_TAIL_VISIT + IFN_INKLING_LAYERS - IFN_INKLING_LOOP_END != IFN_INKLING_VISITS
#error "Mini visit count does not match the repeated block"
#endif

typedef struct {
    uint32_t layer, pass;
    bool loop, global;
} ifn_mini_visit;

/* The host-only amalgamation contains neither decoder. */
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
/* A physical weight layer can be visited repeatedly. History is indexed
 * by visit, never by the returned layer. Caller bounds visit by VISITS. */
static inline ifn_mini_visit ifn_mini_visit_at(unsigned visit) {
    ifn_mini_visit v = {visit, 0, false, false};
    if (visit >= IFN_MINI_TAIL_VISIT) {
        v.layer = IFN_INKLING_LOOP_END + visit - IFN_MINI_TAIL_VISIT;
    } else if (visit >= IFN_INKLING_LOOP_START) {
        unsigned offset = visit - IFN_INKLING_LOOP_START;
        v.loop = true;
        v.pass = offset / IFN_MINI_LOOP_SPAN;
        v.layer = IFN_INKLING_LOOP_START + offset % IFN_MINI_LOOP_SPAN;
    }
    v.global = IFN_MINI_GLOBAL_LAYER(v.layer);
    return v;
}
#endif
#endif
