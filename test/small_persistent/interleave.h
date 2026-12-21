/* SPDX-License-Identifier: Apache-2.0 */
#include "borrow.h"

/* Lab schedule. The outer prompt retains exclusive ownership throughout.
 * Never re-enter the scheduler or clear its failure latch in a borrowed step. */
typedef struct {
    ifn_small_cohort *cohort;
    ifn_small_ticket peer;
    ifn_case *oracle;
    double previous;
    int completed, offset;
} ifn_interleave;

static int ifn_between_layers(void *ctx, size_t layer) {
    ifn_interleave *run = ctx;
    ifn_small_cohort *c = run->cohort;
    ifn_pair *p = c->owner;
    if (layer != (size_t)run->completed + 1 || ifn_borrow_decode(c, run->peer))
        return 1;
    int step = run->offset + (int)layer;
    if (step >= run->oracle->count || ifn_compare(run->oracle, step, p->scores, false))
        return 1;
    ++run->completed;
    double now = ifn_now();
    printf("yield=%zu interval_ms=%.3f\n", layer, (now - run->previous) * 1000);
    run->previous = now;
    return 0;
}

static int ifn_mixed(ifn_small_cohort *c, ifn_case *a, ifn_case *b) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_small_ticket fresh;
    ifn_interleave run = {.cohort = c, .oracle = b};
    if (ifn_small_admit(c, 1, b->ids, b->length, 50, &run.peer) ||
        ifn_compare(b, 0, w->logits, false))
        return 1;
    w->boundary = ifn_between_layers;
    w->schedule = &run;
    double start = run.previous = ifn_now();
    ifn_status st = ifn_small_admit(c, 0, a->ids, a->length, 3, &fresh);
    w->boundary = NULL;
    w->schedule = NULL;
    if (st || run.completed != 47 || ifn_compare(a, 0, w->logits, false))
        return 1;
    printf("mixed_prompt_ms=%.3f\n", (ifn_now() - start) * 1000);
    for (int i = 1; i <= 2; ++i) {
        if (ifn_small_tick(c) || ifn_compare(a, i, p->scores, false) ||
            ifn_compare(b, 47 + i, p->scores + IFN_SMALL_VOCAB, false))
            return 1;
        if (i == 1)
            printf("resume_ms=%.3f\n", (ifn_now() - run.previous) * 1000);
    }
    return ifn_small_detach(c, fresh, false) || ifn_small_detach(c, run.peer, false);
}
