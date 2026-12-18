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

int main(void) {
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
