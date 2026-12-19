/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_COHORT_H
#define IFN_SMALL_COHORT_H
#include "ifn_core.h"
#include <stdbool.h>

/* Internal, synchronous B=2 owner. Callers serialize all operations, including
 * cancellation, at completed GPU boundaries. Tickets are scoped to this owner.
 * Output is valid until the next mutation. No borrowed request pointers survive. */
typedef struct {
    uint64_t generation;
    unsigned slot;
} ifn_small_ticket;

typedef struct {
    uint64_t generation;
    size_t remaining;
    int token;
    bool attached;
} ifn_small_member;

typedef struct {
    void *owner;
    size_t prompt_limit, output_limit, capacity;
    int vocabulary;
    ifn_status (*prompt)(void *, unsigned, const int *, size_t, int *);
    ifn_status (*advance)(void *, unsigned, const int *, int *);
    ifn_status (*reset)(void *, unsigned);
    ifn_small_member lanes[2];
    bool poisoned, draining;
} ifn_small_cohort;

static bool ifn_small_current(const ifn_small_cohort *c, ifn_small_ticket t) {
    return !c->poisoned && t.slot < 2 && c->lanes[t.slot].attached &&
           c->lanes[t.slot].generation == t.generation;
}

static ifn_status ifn_small_can_admit(const ifn_small_cohort *c, unsigned slot, const int *ids,
                                      size_t n, size_t count, const ifn_small_ticket *ticket) {
    if (c->poisoned)
        return IFN_GPU_ERROR;
    if (c->draining)
        return IFN_BUSY;
    if (slot >= 2 || !ids || !n || !count || !ticket)
        return IFN_INVALID_ARGUMENT;
    const ifn_small_member *m = &c->lanes[slot];
    if (m->attached)
        return IFN_BUSY;
    if (m->generation == UINT64_MAX || n > c->prompt_limit || count > c->output_limit ||
        n > c->capacity || count > c->capacity - n)
        return IFN_LIMIT;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= c->vocabulary)
            return IFN_INVALID_ARGUMENT;
    return IFN_OK;
}

static ifn_status ifn_small_admit(ifn_small_cohort *c, unsigned slot, const int *ids, size_t n,
                                  size_t count, ifn_small_ticket *ticket) {
    ifn_status st = ifn_small_can_admit(c, slot, ids, n, count, ticket);
    if (st)
        return st;
    ifn_small_member *m = &c->lanes[slot];
    int token = -1;
    st = c->prompt(c->owner, slot, ids, n, &token);
    /* CANCELLED requires a fenced, reset destination. Never publish a native
     * ticket for it. Any failed reset must be reported as a device error. */
    if (st == IFN_CANCELLED)
        return st;
    if (st || token < 0 || token >= c->vocabulary) {
        c->poisoned = true;
        return IFN_GPU_ERROR;
    }
    *m = (ifn_small_member){m->generation + 1, count - 1, token, true};
    *ticket = (ifn_small_ticket){m->generation, slot};
    return IFN_OK;
}

/* Publish neither lane until both outputs are validated. Finished lanes
 * remain attached until explicit retirement, even as the peer advances. */
static ifn_status ifn_small_tick_ready(ifn_small_cohort *c, unsigned ready) {
    if (c->poisoned)
        return IFN_GPU_ERROR;
    if (ready & ~3u)
        return IFN_INVALID_ARGUMENT;
    int ids[2] = {0}, next[2] = {-1, -1};
    unsigned mask = 0;
    for (unsigned i = 0; i < 2; ++i)
        if (c->lanes[i].attached && c->lanes[i].remaining) {
            ids[i] = c->lanes[i].token;
            mask |= 1u << i;
        }
    if (!mask)
        return IFN_INVALID_ARGUMENT;
    mask &= ready;
    if (!mask)
        return IFN_BUSY;
    if (c->advance(c->owner, mask, ids, next))
        c->poisoned = true;
    for (unsigned i = 0; i < 2; ++i)
        if ((mask & (1u << i)) && (next[i] < 0 || next[i] >= c->vocabulary))
            c->poisoned = true;
    if (c->poisoned)
        return IFN_GPU_ERROR;
    for (unsigned i = 0; i < 2; ++i)
        if (mask & (1u << i)) {
            c->lanes[i].token = next[i];
            --c->lanes[i].remaining;
        }
    return IFN_OK;
}

static ifn_status ifn_small_tick(ifn_small_cohort *c) {
    return ifn_small_tick_ready(c, 3);
}

static ifn_status ifn_small_detach(ifn_small_cohort *c, ifn_small_ticket t, bool cancel) {
    if (c->poisoned)
        return IFN_GPU_ERROR;
    if (!ifn_small_current(c, t))
        return IFN_INVALID_ARGUMENT;
    ifn_small_member *m = &c->lanes[t.slot];
    if (m->remaining && !cancel)
        return IFN_BUSY;
    if (c->reset(c->owner, t.slot)) {
        c->poisoned = true;
        return IFN_GPU_ERROR;
    }
    *m = (ifn_small_member){.generation = t.generation};
    return IFN_OK;
}
#endif
