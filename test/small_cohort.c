/* SPDX-License-Identifier: Apache-2.0 */
#include "small/cohort.h"
#include <stdio.h>
#define IFN_CHECK(ok)                                                                              \
    do {                                                                                           \
        if (!(ok)) {                                                                               \
            fprintf(stderr, "cohort line %d\n", __LINE__);                                         \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct {
    unsigned mask, resets, prompts, fault;
} ifn_fake;

static ifn_status ifn_prompt(void *ctx, unsigned slot, const int *ids, size_t n, int *out) {
    ifn_fake *f = ctx;
    f->prompts++;
    if (f->fault == 5)
        return IFN_CANCELLED;
    *out = ids[n - 1] + (int)slot;
    return f->fault == 1 ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_advance(void *ctx, unsigned mask, const int *ids, int *next) {
    ifn_fake *f = ctx;
    f->mask = mask;
    next[0] = ids[0] + 1;
    if (f->fault == 2)
        return IFN_GPU_ERROR;
    if (f->fault != 3)
        next[1] = ids[1] + 1;
    return IFN_OK;
}

static ifn_status ifn_reset(void *ctx, unsigned slot) {
    ifn_fake *f = ctx;
    f->resets |= 1u << slot;
    return f->fault == 4 ? IFN_GPU_ERROR : IFN_OK;
}

/* A peer may retire at a completed layer while the incoming ticket is
 * unpublished. Keep admission serialized across the reset result. */
typedef struct {
    ifn_fake fake;
    ifn_small_cohort *cohort;
    ifn_small_ticket peer;
} ifn_turn;

static ifn_status ifn_prefill_turn(void *ctx, unsigned slot, const int *ids, size_t n, int *out) {
    ifn_turn *turn = ctx;
    ifn_small_cohort *c = turn->cohort;
    if (c->lanes[slot].attached || !ifn_small_current(c, turn->peer))
        return IFN_GPU_ERROR;
    *out = ids[n - 1];
    return ifn_small_detach(c, turn->peer, c->lanes[turn->peer.slot].remaining != 0);
}

static int ifn_turnover_check(void) {
    int ids[] = {2, 3};
    for (unsigned slot = 0; slot < 2; ++slot) {
        for (unsigned trial = 0; trial < 4; ++trial) {
            ifn_turn turn = {0};
            ifn_small_cohort c = {&turn,       8,         6,     9,     16,   ifn_prompt,
                                  ifn_advance, ifn_reset, {{0}}, false, false};
            turn.cohort = &c;
            ifn_small_ticket incoming = {0}, replacement = {0};
            IFN_CHECK(!ifn_small_admit(&c, slot, ids, 2, 2 + (trial & 1), &turn.peer));
            IFN_CHECK(!ifn_small_tick(&c));
            c.prompt = ifn_prefill_turn;
            if (trial >= 2)
                turn.fake.fault = 4;
            ifn_status st = ifn_small_admit(&c, 1 - slot, ids, 2, 3, &incoming);
            IFN_CHECK(turn.fake.resets == (1u << slot));
            if (trial >= 2) {
                IFN_CHECK(st == IFN_GPU_ERROR && c.poisoned && !incoming.generation);
                IFN_CHECK(!c.lanes[1 - slot].attached && !ifn_small_current(&c, turn.peer));
                IFN_CHECK(ifn_small_tick(&c) == IFN_GPU_ERROR);
                IFN_CHECK(ifn_small_admit(&c, slot, ids, 2, 2, &replacement) == IFN_GPU_ERROR);
                continue;
            }
            IFN_CHECK(!st && ifn_small_current(&c, incoming) && !c.lanes[slot].attached);
            c.prompt = ifn_prompt;
            IFN_CHECK(!ifn_small_admit(&c, slot, ids, 2, 2, &replacement));
            IFN_CHECK(replacement.generation == turn.peer.generation + 1);
            IFN_CHECK(ifn_small_detach(&c, turn.peer, true) == IFN_INVALID_ARGUMENT);
            IFN_CHECK(!ifn_small_tick(&c) && turn.fake.mask == 3);
            IFN_CHECK(!ifn_small_detach(&c, replacement, false));
            IFN_CHECK(!ifn_small_tick(&c) && !ifn_small_detach(&c, incoming, false));
        }
    }
    return 0;
}

static int ifn_pressure_check(void) {
    for (unsigned s = 0; s < 2; ++s) {
        ifn_fake f = {0};
        ifn_small_cohort c = {&f,          8,         6,     9,     16,   ifn_prompt,
                              ifn_advance, ifn_reset, {{0}}, false, false};
        ifn_small_ticket tickets[2] = {0};
        int ids[] = {2, 3};
        IFN_CHECK(!ifn_small_admit(&c, s, ids, 2, 3, tickets + s));
        f.fault = 5;
        IFN_CHECK(ifn_small_admit(&c, 1 - s, ids, 2, 3, tickets + 1 - s) == IFN_CANCELLED);
        IFN_CHECK(ifn_small_current(&c, tickets[s]) && !tickets[1 - s].generation &&
                  !c.lanes[1 - s].attached && !c.lanes[1 - s].generation);
        f.fault = 0;
        IFN_CHECK(!ifn_small_admit(&c, 1 - s, ids, 2, 3, tickets + 1 - s));
        c.draining = true;
        IFN_CHECK(ifn_small_tick_ready(&c, 4) == IFN_INVALID_ARGUMENT);
        IFN_CHECK(ifn_small_tick_ready(&c, 0) == IFN_BUSY && !f.mask);
        unsigned ready = 1u << (1 - s);
        for (unsigned i = 0; i < 2; ++i) {
            IFN_CHECK(!ifn_small_tick_ready(&c, ready) && f.mask == ready);
            IFN_CHECK(c.lanes[s].remaining == 2 && c.lanes[s].token == 3 + (int)s);
        }
        IFN_CHECK(ifn_small_tick_ready(&c, ready) == IFN_BUSY);
        IFN_CHECK(!ifn_small_detach(&c, tickets[1 - s], false));
        IFN_CHECK(ifn_small_admit(&c, 1 - s, ids, 2, 3, tickets + 1 - s) == IFN_BUSY);
        IFN_CHECK(!ifn_small_tick(&c) && f.mask == (1u << s));
        IFN_CHECK(!ifn_small_tick(&c) && c.lanes[s].token == 5 + (int)s);
        IFN_CHECK(!ifn_small_detach(&c, tickets[s], false) && f.resets == 3);
    }
    return 0;
}

int main(void) {
    IFN_CHECK(!ifn_pressure_check());
    IFN_CHECK(!ifn_turnover_check());
    int ids[] = {2, 3, -1};
    for (unsigned fault = 0; fault <= 4; ++fault) {
        ifn_fake f = {0};
        ifn_small_cohort c = {&f,          8,         6,     9,     16,   ifn_prompt,
                              ifn_advance, ifn_reset, {{0}}, false, false};
        ifn_small_ticket left = {0}, right = {0}, newer = {0};
        IFN_CHECK(ifn_small_admit(&c, 0, ids, 3, 2, &left) == IFN_INVALID_ARGUMENT);
        IFN_CHECK(ifn_small_admit(&c, 0, ids, 8, 2, &left) == IFN_LIMIT && !f.prompts);
        IFN_CHECK(!ifn_small_admit(&c, 0, ids, 2, 4, &left));
        IFN_CHECK(ifn_small_admit(&c, 0, ids, 2, 4, &newer) == IFN_BUSY && !newer.generation);
        IFN_CHECK(ifn_small_detach(&c, left, false) == IFN_BUSY && !f.resets);
        IFN_CHECK(!ifn_small_tick(&c) && f.mask == 1 && c.lanes[0].token == 4);
        f.fault = fault;
        if (fault == 1) {
            IFN_CHECK(ifn_small_admit(&c, 1, ids, 1, 3, &right) == IFN_GPU_ERROR);
        } else {
            IFN_CHECK(!ifn_small_admit(&c, 1, ids, 1, 3, &right));
            if (fault == 2 || fault == 3) {
                IFN_CHECK(ifn_small_tick(&c) == IFN_GPU_ERROR && c.lanes[0].token == 4);
            } else if (fault == 4) {
                IFN_CHECK(ifn_small_detach(&c, left, true) == IFN_GPU_ERROR);
            } else {
                IFN_CHECK(!ifn_small_tick(&c) && f.mask == 3);
                IFN_CHECK(!ifn_small_detach(&c, left, true) && f.resets == 1);
                IFN_CHECK(!ifn_small_admit(&c, 0, ids, 1, 1, &newer));
                IFN_CHECK(!ifn_small_current(&c, left) && ifn_small_current(&c, newer));
                IFN_CHECK(ifn_small_detach(&c, left, true) == IFN_INVALID_ARGUMENT);
                c.draining = true;
                IFN_CHECK(!ifn_small_tick(&c) && f.mask == 2 && c.lanes[0].token == 2);
                IFN_CHECK(!ifn_small_detach(&c, newer, false));
                IFN_CHECK(!ifn_small_detach(&c, right, false));
                IFN_CHECK(ifn_small_admit(&c, 0, ids, 1, 1, &left) == IFN_BUSY);
                c.draining = false; /* Independent exhaustion fixture. */
                c.lanes[1].generation = UINT64_MAX;
                IFN_CHECK(ifn_small_admit(&c, 1, ids, 1, 1, &right) == IFN_LIMIT);
                IFN_CHECK(ifn_small_tick(&c) == IFN_INVALID_ARGUMENT);
                continue;
            }
        }
        IFN_CHECK(c.poisoned && !ifn_small_current(&c, left));
        IFN_CHECK(ifn_small_tick(&c) == IFN_GPU_ERROR);
        IFN_CHECK(ifn_small_detach(&c, left, true) == IFN_GPU_ERROR);
        IFN_CHECK(ifn_small_admit(&c, 1, ids, 1, 1, &right) == IFN_GPU_ERROR);
    }
    puts("Small cohort admission, partial failures, cancellation, stale tickets and exhaustion "
         "passed");
    return 0;
}
