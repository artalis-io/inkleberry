/* SPDX-License-Identifier: Apache-2.0 */
/* Experimental paired admission. Keep the resident frame matrix contiguous.
 * Only attention, convolution and the two terminal heads need lane boundaries. */
int ifn_small_frames_endpoint(struct ifn_small_frames *, int, ifn_small_frame *);

typedef struct {
    ifn_pair *pair;
    int split, total;
    unsigned layers;
} ifn_prompt_pair;

static ifn_status ifn_split_attention(void *ctx, const uint8_t *const *a, const float *const *b,
                                      size_t l, size_t pos, float *out, size_t rows) {
    ifn_executor *w = ctx;
    ifn_prompt_pair *x = w->schedule;
    size_t split = x->split;
    if (pos < split && rows > split - pos)
        return IFN_FORMAT;
    ifn_sequence *seq = pos < split ? &w->sequence : &x->pair->other;
    return ifn_small_cuda_attention_device_rows(seq->state[l >= 24], a, b, l,
                                                pos < split ? pos : pos - split, out, rows)
               ? IFN_FORMAT
               : IFN_OK;
}

static int ifn_split_conv(void *ctx, int gpu, int layer, int pos, const uint8_t *taps, int count,
                          const float *source, float *out, void *stream) {
    ifn_prompt_pair *x = ctx;
    if (pos || count != x->total || gpu != (layer >= 24))
        return cudaErrorInvalidValue;
    int st = ifn_small_cuda_mlp_post(x->pair->owner.sequence.state[gpu], gpu, layer, 0, taps,
                                     x->split, source, out, stream);
    if (st)
        return st;
    size_t offset = (size_t)x->split * IFN_SMALL_WIDTH;
    return ifn_small_cuda_mlp_post(x->pair->other.state[gpu], gpu, layer, 0, taps, count - x->split,
                                   source + offset, out + offset, stream);
}

static ifn_status ifn_split_post(void *ctx, size_t l, const uint8_t *weights, const uint8_t *bias,
                                 float *rows, size_t count, const uint8_t *taps, size_t pos) {
    (void)weights;
    ifn_executor *w = ctx;
    ifn_prompt_pair *x = w->schedule;
    if (pos || count != (size_t)x->total || l != x->layers)
        return IFN_FORMAT;
    ++x->layers;
    return ifn_prompt_apply(w, l, bias, rows, count, taps, pos, ifn_split_conv, x);
}

/* Mirror the scalar final mix and head. Keep singleton GEMV arithmetic. */
static ifn_status ifn_first_endpoint(ifn_executor *w, int index, float *scores) {
    ifn_small_frame *f = w->scratch + index;
    if (ifn_small_frames_endpoint(w->sequence.frames, index, f))
        return IFN_GPU_ERROR;
    const float *states[IFN_SMALL_BLOCKS + 1];
    for (int i = 0; i < IFN_SMALL_BLOCKS; ++i)
        states[i] = f->normalized_blocks[i];
    states[IFN_SMALL_BLOCKS] = f->hidden;
    if (ifn_small_depth(w->model->query, states, IFN_SMALL_BLOCKS + 1, w->final) ||
        ifn_cpu_rmsnorm(w->final, w->model->final, IFN_SMALL_WIDTH, w->final) ||
        ifn_head(w, w->model->head, IFN_SMALL_VOCAB, w->final, scores))
        return IFN_GPU_ERROR;
    for (int i = 0; i < IFN_SMALL_VOCAB; ++i)
        scores[i] = 30.f * tanhf(scores[i] / 30.f);
    return IFN_OK;
}

static int ifn_pack_admit(ifn_small_cohort *c, ifn_case **row, ifn_small_ticket *tickets) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_small_text_lane *a = w->sequence.lane, *b = p->other.lane;
    for (unsigned i = 0; i < 2; ++i)
        if (ifn_small_can_admit(c, i, row[i]->ids, row[i]->length, row[i]->count, tickets + i))
            return 1;
    int split = row[0]->length;
    if (split % IFN_SMALL_ATTENTION_ROWS || row[1]->length < 2 ||
        split > IFN_P1_PROMPT - row[1]->length || !w->ready || w->poisoned || w->interrupt ||
        w->schedule || w->boundary || a->position || b->position || a->failed || b->failed)
        return 1;
    int total = split + row[1]->length;
    const ifn_small_mapped *m = w->model;
    for (int i = 0; i < total; ++i) {
        int id = i < split ? row[0]->ids[i] : row[1]->ids[i - split];
        w->text[i] = (ifn_small_text_weights){m->embed + 2ull * IFN_SMALL_WIDTH * id, m->norm,
                                              m->query, m->final, m->head};
    }
    const ifn_small_projection_ops ops = {.attention = ifn_attend,
                                          .convolution = ifn_unused_conv,
                                          .head = ifn_head,
                                          .attention_rows = ifn_split_attention};
    ifn_prompt_pair pair = {p, split, total, 0};
    c->poisoned = w->poisoned = true;
    if (ifn_small_frames_length(w->sequence.frames, total))
        return 1;
    for (int g = 0; g < 2; ++g) {
        w->stripe[g].scan_ahead = p->scan;
        w->stripe[g].retain_peer = false;
    }
    w->schedule = &pair;
    a->resident = w->sequence.frames;
    a->prompt_post = ifn_split_post;
    ifn_status st = ifn_small_text_forward(a, w->text, ifn_load_layer, ifn_unused_expert, &ops,
                                           NULL, w, NULL, w->final, p->scores + IFN_SMALL_VOCAB,
                                           total, w->scratch, w->scratch + total, NULL, NULL);
    a->resident = NULL;
    a->prompt_post = NULL;
    w->schedule = NULL;
    for (int g = 0; g < 2; ++g)
        w->stripe[g].scan_ahead = false;
    if (st || pair.layers != IFN_SMALL_LAYERS || ifn_first_endpoint(w, split - 1, p->scores))
        return 1;
    int tokens[2] = {ifn_small_text_greedy(p->scores),
                     ifn_small_text_greedy(p->scores + IFN_SMALL_VOCAB)};
    if (tokens[0] < 0 || tokens[1] < 0)
        return 1;
    a->position = split;
    b->position = total - split;
    for (unsigned i = 0; i < 2; ++i) {
        uint64_t gen = c->lanes[i].generation + 1;
        c->lanes[i] = (ifn_small_member){gen, row[i]->count - 1, tokens[i], true};
        tickets[i] = (ifn_small_ticket){gen, i};
    }
    c->poisoned = w->poisoned = false;
    return 0;
}

static int ifn_pack_trial(ifn_small_cohort *c, ifn_case **row, bool packed) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_small_ticket tickets[2];
    uint64_t before = w->stripe[0].bytes + w->stripe[1].bytes;
    double start = ifn_now(), first;
    if (packed) {
        if (ifn_pack_admit(c, row, tickets))
            return 1;
        first = ifn_now();
    } else {
        if (ifn_small_admit(c, 0, row[0]->ids, row[0]->length, row[0]->count, tickets))
            return 1;
        first = ifn_now();
        memcpy(p->scores, w->logits, sizeof w->logits);
        if (ifn_small_admit(c, 1, row[1]->ids, row[1]->length, row[1]->count, tickets + 1))
            return 1;
        memcpy(p->scores + IFN_SMALL_VOCAB, w->logits, sizeof w->logits);
    }
    double end = ifn_now();
    printf("packed=%d first_ms=%.6f both_ms=%.6f bytes=%llu\n", packed, 1000 * (first - start),
           1000 * (end - start),
           (unsigned long long)(w->stripe[0].bytes + w->stripe[1].bytes - before));
    int checks = 0;
    for (int step = 0; step < row[0]->count || step < row[1]->count; ++step) {
        if (step && ifn_small_tick(c))
            return 1;
        bool both = step < row[0]->count && step < row[1]->count;
        for (int i = 0; i < 2; ++i) {
            if (step >= row[i]->count)
                continue;
            if (!ifn_small_current(c, tickets[i]) ||
                ifn_compare(row[i], step, both ? p->scores + i * IFN_SMALL_VOCAB : w->logits,
                            false) ||
                c->lanes[i].token != row[i]->tokens[step])
                return 1;
            ++checks;
            if (step + 1 == row[i]->count && ifn_small_detach(c, tickets[i], false))
                return 1;
        }
    }
    printf("checked=%d\n", checks);
    return 0;
}

static int ifn_packed(ifn_small_cohort *c, ifn_case *cases) {
    static const int lengths[] = {4096, 4096, 2048, 3584, 3584, 2048};
    ifn_pair *p = c->owner;
    p->scan = true;
    for (int i = 0; i < 6; ++i) {
        cases[i].length = lengths[i];
        cases[i].count = i % 2 ? 17 : 13;
        if (ifn_panel(c, cases + i, NULL))
            return 1;
    }
    for (int i = 0; i < 6; ++i) {
        printf("left=%d\n", i);
        ifn_case *row[] = {cases + i, cases + (i ^ 1)};
        for (int arm = 0; arm < 3; ++arm)
            if (ifn_pack_trial(c, row, arm == 1))
                return 1;
    }
    puts("packed passed");
    return 0;
}
