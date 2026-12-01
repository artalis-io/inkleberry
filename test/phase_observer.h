/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_PHASE_OBSERVER_H
#define IFN_PHASE_OBSERVER_H
#include <stdint.h>

typedef struct {
    uint64_t expected, processed, start, end, observed;
    unsigned seen, invalid;
} ifn_phase_observer;

static inline void ifn_phase_observe(ifn_phase_observer *o, uint64_t count, uint64_t now) {
    if (!now || count > o->expected || (o->seen && count < o->processed) ||
        (!o->seen && count != 0) || (o->seen && now < o->observed) || o->end) {
        o->invalid = 1;
        return;
    }
    if (!o->seen) {
        o->start = now;
        o->seen = 1;
    }
    o->observed = now;
    o->processed = count;
    if (count == o->expected)
        o->end = now;
}

static inline int ifn_phase_valid(const ifn_phase_observer *o, uint64_t begin, uint64_t first,
                                  uint64_t end) {
    return !o->invalid && o->seen && o->expected && o->processed == o->expected &&
           begin <= o->start && o->start < o->end && o->end <= first && first <= end;
}
#endif
