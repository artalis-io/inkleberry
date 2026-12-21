/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Host-side geometry for the optional contiguous local attention experiment. */
#ifndef IFN_SMALL_LOCAL_KV_H
#define IFN_SMALL_LOCAL_KV_H

enum { IFN_SMALL_LOCAL_WINDOW = 1024, IFN_SMALL_LOCAL_ROWS = 2 * IFN_SMALL_LOCAL_WINDOW + 512 };

static inline int ifn_small_local_slots(int capacity, int global) {
    return global || capacity < IFN_SMALL_LOCAL_ROWS ? capacity : IFN_SMALL_LOCAL_ROWS;
}

/* Return a new absolute origin. At overflow at least two windows are present,
 * so the last complete window can move to slot zero without aliasing. */
static inline int ifn_small_local_origin(int origin, int position, int count) {
    return position - origin + count > IFN_SMALL_LOCAL_ROWS ? position - IFN_SMALL_LOCAL_WINDOW : origin;
}

#endif
