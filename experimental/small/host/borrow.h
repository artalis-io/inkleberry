/* SPDX-License-Identifier: Apache-2.0 */
/* Called only at a joined layer boundary of a resident prompt.
 * The suspended prompt owns the failure latch and stays in the primary
 * history, even when it was admitted into logical slot one. */
static int ifn_borrow_decode(ifn_small_cohort *c, ifn_small_ticket peer) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    if (!w->poisoned || w->interrupt || !ifn_small_current(c, peer) || p->other.lane->resident)
        return 1;
    ifn_small_member *m = &c->lanes[peer.slot];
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
    if (st)
        return 1;
    int token = ifn_small_text_greedy(p->scores);
    if (token < 0 || token >= c->vocabulary)
        return 1;
    m->token = token;
    --m->remaining;
    return 0;
}
