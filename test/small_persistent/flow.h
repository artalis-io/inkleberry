/* SPDX-License-Identifier: Apache-2.0 */
/* Lab only. One owner, one queued replacement. Both long prompts have the
 * same frame stride. No external thread touches the cohort or the device. */
#include <pthread.h>

typedef struct {
    ifn_refill_run refill;
    ifn_case *queued;
    pthread_t sender;
    ifn_small_ticket posted;
    double sent, retired, started;
    bool early, pending;
} ifn_flow_run;

static void *ifn_post_cancel(void *ctx) {
    ifn_flow_run *r = ctx;
    r->posted = r->refill.run.peer;
    r->sent = ifn_now();
    return NULL;
}

static void ifn_join_cancel(ifn_flow_run *r) {
    if (r->pending && pthread_join(r->sender, NULL))
        abort();
    r->pending = false;
}

/* Once layer 24 has completed its handoff, the outer prompt no longer
 * reads GPU 0's frames. Run exactly layer zero into that bank. */
static int ifn_stage_first(ifn_flow_run *r) {
    ifn_small_cohort *c = r->refill.run.cohort;
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_case *q = r->queued;
    ifn_small_text_lane *lane = p->other.lane;
    if (!w->poisoned || w->interrupt || !w->sequence.lane->resident || lane->failed ||
        lane->position || lane->resident || lane->stages[0].first ||
        lane->stages[0].end != IFN_SMALL_HALF || q->length != IFN_P1_PROMPT ||
        ifn_small_can_admit(c, r->posted.slot, q->ids, q->length, q->count, &r->posted))
        return 1;
    r->started = ifn_now();
    ifn_small_frame *frames = w->scratch + IFN_P1_PROMPT;
    for (int i = 0; i < q->length; ++i) {
        const uint8_t *row = w->model->embed + 2ull * IFN_SMALL_WIDTH * q->ids[i];
        float *h = frames[i].hidden;
        for (size_t j = 0; j < IFN_SMALL_WIDTH; ++j)
            if (ifn_cpu_decode_bf16(row + 2 * j, h + j))
                return 1;
        if (ifn_cpu_rmsnorm(h, w->model->norm, IFN_SMALL_WIDTH, h))
            return 1;
    }
    const ifn_small_projection_ops ops = {.attention_rows = ifn_attend_rows};
    ifn_small_stage first = lane->stages[0];
    first.end = 1;
    ifn_swap_history(p);
    lane->resident = w->sequence.frames;
    lane->prompt_post = ifn_prompt_post;
    ifn_status st = ifn_small_stage_forward(lane, &first, frames, q->length, ifn_load_layer,
                                            ifn_unused_expert, &ops, NULL, w, NULL);
    lane->resident = NULL;
    lane->prompt_post = NULL;
    ifn_swap_history(p);
    return st != IFN_OK;
}

static int ifn_flow_boundary(void *ctx, size_t layer) {
    ifn_flow_run *r = ctx;
    ifn_small_cohort *c = r->refill.run.cohort;
    ifn_pair *p = c->owner;
    if (layer <= 10) {
        if (ifn_turn_boundary(&r->refill, layer))
            return 1;
        if (layer == 10) {
            if (pthread_create(&r->sender, NULL, ifn_post_cancel, r))
                return 1;
            r->pending = true;
        }
    } else if (layer == 11) {
        ifn_join_cancel(r);
        if (!ifn_small_current(c, r->posted))
            return 1;
        p->retiring_mask = 1u << r->posted.slot;
        ifn_status st = ifn_small_detach(c, r->posted, true);
        p->retiring_mask = 0;
        if (st)
            return 1;
        r->refill.live->oracle = NULL;
        r->retired = ifn_now();
    } else if (layer == IFN_SMALL_HALF + 1 && r->early)
        return ifn_stage_first(r);
    return 0;
}

static int ifn_flow_trial(ifn_small_cohort *c, ifn_case *cases, unsigned s, bool early) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    unsigned peer = 1 - s;
    ifn_live lanes[2] = {0};
    for (unsigned i = 0; i < 2; ++i)
        lanes[i].ticket = (ifn_small_ticket){c->lanes[i].generation, i};
    ifn_live *a = lanes + s, *b = lanes + peer;
    printf("slot=%u early=%d\n", s, early);
    if (ifn_insert(c, lanes, s, 4, cases + 4, 0))
        return 1;
    ifn_flow_run r = {.refill = {.live = a,
                                 .run = {.cohort = c,
                                         .oracle = a->oracle,
                                         .peer = a->ticket,
                                         .previous = a->previous}},
                      .queued = cases,
                      .early = early};
    *b = (ifn_live){.oracle = cases + 5, .request = 5, .previous = ifn_now()};
    w->boundary = ifn_flow_boundary;
    w->schedule = &r;
    ifn_status st =
        ifn_small_admit(c, peer, b->oracle->ids, b->oracle->length, b->oracle->count, &b->ticket);
    w->boundary = NULL;
    w->schedule = NULL;
    ifn_join_cancel(&r);
    double outer = ifn_now();
    if (st || !r.retired || !!r.started != early || a->delivered != 11 ||
        ifn_compare(b->oracle, 0, w->logits, false) || ifn_delivered(c, b, false))
        return 1;
    ifn_small_text_lane *target = s ? p->other.lane : w->sequence.lane;
    if (target->stages[0].first)
        return 1;
    if (early)
        target->stages[0].first = 1;
    else
        r.started = ifn_now();
    int bad = ifn_insert(c, lanes, s, 6, cases, 0);
    target->stages[0].first = 0;
    if (bad || b->delivered != 48) {
        c->poisoned = true;
        return 1;
    }
    printf("cancel_ms=%.6f idle_ms=%.6f outer_ms=%.6f queued_ms=%.6f\n",
           1000 * (r.retired - r.sent), 1000 * (r.started - r.retired), 1000 * (outer - r.retired),
           1000 * (a->previous - r.retired));
    int fifo[2] = {c->lanes[s].token, -1};
    if (ifn_small_tick(c))
        return 1;
    fifo[1] = c->lanes[s].token;
    for (unsigned i = 0; i < 2; ++i)
        if (ifn_compare(lanes[i].oracle, lanes[i].delivered, p->scores + i * IFN_SMALL_VOCAB,
                        false))
            return 1;
    if (ifn_delivered(c, b, false))
        return 1;
    c->draining = true;
    if (ifn_small_tick_ready(c, 0) != IFN_BUSY)
        return 1;
    for (int i = 0; i < 3; ++i)
        if (ifn_small_tick_ready(c, 1u << peer) ||
            ifn_compare(b->oracle, b->delivered, w->logits, false) || ifn_delivered(c, b, false) ||
            c->lanes[s].token != fifo[1] || c->lanes[s].remaining != (size_t)cases->count - 2)
            return 1;
    if (fifo[0] != cases->tokens[0] || fifo[1] != cases->tokens[1] || ifn_delivered(c, a, false))
        return 1;
    while (a->oracle || b->oracle) {
        bool both = a->oracle && b->oracle;
        if (ifn_small_tick(c))
            return 1;
        for (int i = 0; i < 2; ++i) {
            ifn_live *l = lanes + i;
            if (l->oracle &&
                (ifn_compare(l->oracle, l->delivered,
                             both ? p->scores + i * IFN_SMALL_VOCAB : w->logits, false) ||
                 ifn_delivered(c, l, false)))
                return 1;
        }
    }
    if (ifn_small_tick(c) != IFN_INVALID_ARGUMENT ||
        ifn_small_admit(c, s, cases->ids, 1, 1, &a->ticket) != IFN_BUSY)
        return 1;
    c->draining = false;
    return 0;
}

static int ifn_flow(ifn_small_cohort *c, ifn_case *cases) {
    ifn_pair *p = c->owner;
    cases[4].length = 47;
    cases[0].length = cases[5].length = IFN_P1_PROMPT;
    cases[4].count = cases[0].count = 12;
    cases[5].count = 60;
    if (ifn_panel(c, cases + 4, NULL) || ifn_panel(c, cases + 5, NULL) || ifn_panel(c, cases, NULL))
        return 1;
    p->retain = p->scan = true;
    for (unsigned s = 0; s < 2; ++s)
        for (int i = 0; i < 3; ++i)
            if (ifn_flow_trial(c, cases, s, i == 1))
                return 1;
    puts("flow passed");
    return 0;
}
