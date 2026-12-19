/* SPDX-License-Identifier: Apache-2.0 */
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
    ifn_executor *w = &p->owner;
    if (!w->poisoned || w->interrupt || !ifn_small_current(c, run->peer) ||
        layer != (size_t)run->completed + 1 || p->other.lane->resident)
        return 1;
    ifn_small_member *m = &c->lanes[run->peer.slot];
    if (!m->remaining || m->token < 0 || m->token >= IFN_SMALL_VOCAB)
        return 1;
    const ifn_small_mapped *model = w->model;
    const ifn_small_text_weights text = {model->embed + 2ull * IFN_SMALL_WIDTH * m->token,
                                         model->norm, model->query, model->final, model->head};
    const ifn_small_projection_ops ops = {.attention = ifn_attend,
                                          .convolution = ifn_unused_conv,
                                          .head = ifn_head,
                                          .attention_rows = ifn_attend_rows};
    /* Resident prefill keeps the handoff on device. Its second host frame
     * bank is idle and final normalization has not started yet. */
    ifn_small_frame *frames = w->scratch + IFN_P1_PROMPT;
    /* The borrowed decode is a full pass, outside the suspended prompt scan. */
    for (int g = 0; g < 2; ++g)
        w->stripe[g].scan_ahead = false;
    ifn_swap_history(p);
    ifn_small_text_lane *lane = w->sequence.lane;
    lane->decode_post = ifn_decode_post;
    ifn_status st =
        ifn_small_text_forward(lane, &text, ifn_load_layer, ifn_unused_expert, &ops, NULL, w, NULL,
                               w->final, p->scores, 1, frames, frames + 1, NULL, NULL);
    lane->decode_post = NULL;
    ifn_swap_history(p);
    for (int g = 0; g < 2; ++g)
        w->stripe[g].scan_ahead = p->scan;
    int step = run->offset + (int)layer;
    if (st || step >= run->oracle->count || ifn_compare(run->oracle, step, p->scores, false))
        return 1;
    m->token = ifn_small_text_greedy(p->scores);
    --m->remaining;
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
