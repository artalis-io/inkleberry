/* SPDX-License-Identifier: Apache-2.0 */
/* A bounded FIFO driven by one owner. A cancellation is injected after
 * delivering a specified token, never from a competing CUDA caller. */
typedef struct {
    ifn_small_ticket ticket;
    ifn_case *oracle;
    int request, delivered, cancel_at;
    double previous;
} ifn_live;

typedef struct {
    ifn_interleave run;
    ifn_live *live;
} ifn_refill_run;

static int ifn_delivered(ifn_small_cohort *c, ifn_live *live, bool borrowed) {
    ifn_pair *p = c->owner;
    unsigned slot = live->ticket.slot;
    ifn_small_member *m = c->lanes + slot;
    double now = ifn_now();
    if (!ifn_small_current(c, live->ticket) || live->delivered >= live->oracle->count ||
        m->token != live->oracle->tokens[live->delivered] ||
        m->remaining != (size_t)(live->oracle->count - live->delivered - 1))
        return 1;
    ++live->delivered;
    printf("request=%d token=%d borrowed=%d gap_ms=%.6f\n", live->request, live->delivered,
           borrowed, 1000 * (now - live->previous));
    live->previous = now;
    bool cancel = live->delivered == live->cancel_at;
    if (!cancel && m->remaining)
        return 0;
    if (cancel && (!m->remaining || ifn_small_detach(c, live->ticket, false) != IFN_BUSY))
        return 1;
    if (borrowed)
        p->retiring_mask = 1u << slot;
    ifn_status status = ifn_small_detach(c, live->ticket, cancel);
    p->retiring_mask = 0;
    if (status || ifn_small_current(c, live->ticket))
        return 1;
    printf("retired=%d cancelled=%d reset_ms=%.6f\n", live->request, cancel,
           1000 * (ifn_now() - now));
    live->oracle = NULL;
    return 0;
}

static int ifn_turn_boundary(void *ctx, size_t layer) {
    ifn_refill_run *r = ctx;
    if (!r->live->oracle)
        return 0;
    ifn_small_cohort *c = r->run.cohort;
    int bad = ifn_between_layers(&r->run, layer);
    return bad || ifn_delivered(c, r->live, true);
}

static int ifn_insert(ifn_small_cohort *c, ifn_live lanes[2], unsigned slot, int id,
                      ifn_case *oracle, int cancel_at) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_live *next = lanes + slot, *peer = lanes + (1 - slot);
    ifn_small_ticket stale = next->ticket;
    ifn_refill_run refill = {.live = peer,
                             .run = {.cohort = c,
                                     .peer = peer->ticket,
                                     .oracle = peer->oracle,
                                     .offset = peer->delivered - 1}};
    if (next->oracle || w->boundary || w->schedule)
        return 1;
    if (peer->oracle) {
        w->boundary = ifn_turn_boundary;
        w->schedule = &refill;
    }
    printf("admit=%d slot=%u prompt=%d budget=%d\n", id, slot, oracle->length, oracle->count);
    *next =
        (ifn_live){.oracle = oracle, .request = id, .cancel_at = cancel_at, .previous = ifn_now()};
    refill.run.previous = next->previous;
    ifn_status status =
        ifn_small_admit(c, slot, oracle->ids, oracle->length, oracle->count, &next->ticket);
    w->boundary = NULL;
    w->schedule = NULL;
    if (status || next->ticket.generation != stale.generation + 1 ||
        (stale.generation && ifn_small_detach(c, stale, true) != IFN_INVALID_ARGUMENT) ||
        ifn_compare(oracle, 0, w->logits, false))
        return 1;
    return ifn_delivered(c, next, false);
}

static int ifn_turn_schedule(ifn_small_cohort *c, ifn_case *cases, unsigned first,
                             bool dynamic, bool queue) {
    static const int order[] = {0, 1, 2, 3, 4, 5, 0, 1};
    const int count = queue ? 6 : dynamic ? 3 : (int)(sizeof order / sizeof *order);
    ifn_live lanes[2] = {0};
    for (unsigned i = 0; i < 2; ++i)
        lanes[i].ticket = (ifn_small_ticket){c->lanes[i].generation, i};
    ifn_pair *p = c->owner;
    int next = 0, paired = 0, ages = 0;
    uint64_t moved = 0;
    double seconds = 0;
    printf("first=%u\n", first);
    while (next < count || lanes[0].oracle || lanes[1].oracle) {
        if (next < count && (!lanes[0].oracle || !lanes[1].oracle)) {
            unsigned slot = lanes[first].oracle ? 1 - first : first;
            int cancel = next == 2 ? 5 : next == 4 ? 11 : 0;
            int index = order[next];
            if (queue) {
                /* Reuse oracle rows only after their previous ticket retired. */
                static const int rows[] = {0, 1, 2, 1, 2, 0};
                static const int budgets[] = {512, 130, 131, 41, 384, 256};
                index = rows[next];
                if (first && index)
                    index = 3 - index;
                cancel = next == 1 + (int)first ? budgets[next] : 0;
                if (lanes[1 - slot].oracle == cases + index)
                    return 1;
                cases[index].count = cancel ? 512 : budgets[next];
                paired = 0;
            } else if (dynamic) {
                if (first && next)
                    index = 3 - next;
                cancel = first && next == 1 ? 177 : 0;
                cases[index].count = !next || cancel ? 512 : next == 1 ? 177 : 256;
                paired = 0;
            }
            if (ifn_insert(c, lanes, slot, next, cases + index, cancel))
                return 1;
            ++next;
            continue;
        }
        bool both = lanes[0].oracle && lanes[1].oracle;
        ifn_stripe *s = p->owner.stripe;
        uint64_t before = s[0].bytes + s[1].bytes;
        double start = dynamic ? ifn_now() : 0;
        if (dynamic && both && ifn_age_pair(&p->owner, paired))
            ++ages;
        if (ifn_small_tick(c))
            return 1;
        if (dynamic && both) {
            double elapsed = ifn_now() - start;
            seconds += elapsed;
            moved += s[0].bytes + s[1].bytes - before;
            printf("pair=%d ms=%.6f aged=%d\n", paired + 1, elapsed * 1000, ages);
            ++paired;
        }
        for (int i = 0; i < 2; ++i) {
            ifn_live *live = lanes + i;
            if (!live->oracle)
                continue;
            const float *scores = both ? p->scores + i * IFN_SMALL_VOCAB : p->owner.logits;
            if (ifn_compare(live->oracle, live->delivered, scores, false) ||
                ifn_delivered(c, live, false))
                return 1;
        }
    }
    if (dynamic)
        printf("paired_seconds=%.6f paired_bytes=%llu\n", seconds, (unsigned long long)moved);
    return c->poisoned || c->lanes[0].attached || c->lanes[1].attached ||
           ifn_small_tick(c) != IFN_INVALID_ARGUMENT;
}

static int ifn_turnover(ifn_small_cohort *c, ifn_case *cases) {
    static const int lengths[] = {8192, 31, 1023, 1025, 47, 8192};
    static const int budgets[] = {173, 9, 97, 65, 21, 512};
    ifn_pair *p = c->owner;
    for (int i = 0; i < 6; ++i) {
        cases[i].length = lengths[i];
        cases[i].count = budgets[i];
        if (ifn_panel(c, cases + i, NULL))
            return 1;
    }
    p->retain = p->scan = true;
    if (ifn_turn_schedule(c, cases, 0, false, false) || ifn_turn_schedule(c, cases, 1, false, false))
        return 1;
    puts("turnover passed");
    return 0;
}

/* Each independent history is checked at full length before shortening
 * the departing peer and its replacement. The survivor always gets 512. */
static int ifn_dynamic(ifn_small_cohort *c, ifn_case *cases, int rotation) {
    ifn_pair *p = c->owner;
    p->scan = true;
    for (int i = 0; i < 3; ++i) {
        cases[i].length = IFN_P1_PROMPT;
        cases[i].count = 512;
        if (ifn_panel(c, cases + i, NULL))
            return 1;
    }
    for (int arm = 0; arm < 3; ++arm) {
        p->retain = arm == (rotation < 0 ? 1 : rotation);
        for (int g = 0; g < 2; ++g)
            p->owner.stripe[g].average = p->retain;
        puts(p->retain ? "aging" : "control");
        for (unsigned first = 0; first < 2; ++first) {
            ifn_stripe *s = p->owner.stripe;
            uint64_t before = s[0].bytes + s[1].bytes;
            double start = ifn_now();
            if (ifn_turn_schedule(c, cases, first, true, rotation >= 0))
                return 1;
            printf("total_seconds=%.6f total_bytes=%llu\n", ifn_now() - start,
                   (unsigned long long)(s[0].bytes + s[1].bytes - before));
        }
    }
    puts(rotation >= 0 ? "queue passed" : "dynamic passed");
    return 0;
}
