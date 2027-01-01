/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private GPU trace with the same field order as nano_capture.c.
 * Only run under the reserved-device guard. Never publish trace files. */
#include "engine/nemochonk/device_lane.h"
#include "engine/device_cuda.h"
#include "cuda_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include "nano_trace_input.h"

typedef struct {
    FILE *file;
    float buffer[24 * 64 * 128];
    size_t blocks;
#ifdef IFN_TEST_RESIDUAL_CROSS
    unsigned mask, crossed;
#endif
#ifdef IFN_TEST_SUM_INTERVENTION
    ifn_nano_device_history *history;
    unsigned replacements;
#endif
} ifn_capture_target;

static bool ifn_put(ifn_capture_target *t, const ifn_nano_device_history *h, const void *src,
                    size_t count) {
    return count <= sizeof t->buffer / 4 &&
           !h->memory.copy(h->memory.context, t->buffer, src, 4 * count, IFN_COPY_D2H, h->stream) &&
           !h->memory.sync(h->memory.context, h->stream) &&
           fwrite(t->buffer, 4, count, t->file) == count;
}

#ifdef IFN_TEST_SUM_INTERVENTION
#include "engine/ordered/checked.h"
#include "engine/ordered/residual.h"

/* A single teacher-forced counterfactual, independently derived by
 * nano_sum_intervention.py. Keep mixed, shared and mixer history intact.
 * Repeat only the operations downstream of the changed expert sum. */
static ifn_status ifn_replace_sum(void *ctx, const ifn_nano_device_lane *l, const ifn_nano_block *b,
                                  size_t mixer) {
    (void)mixer;
    ifn_capture_target *t = ctx;
    ifn_nano_device_history *h = t->history;
    if (h != &l->history)
        return IFN_INVALID_ARGUMENT;
    if (h->position || b->layer != 7)
        return IFN_OK;
    if (b->ffn != 'E' || !b->router.norm || !b->router.up || t->replacements)
        return IFN_FORMAT;
    const ifn_device_backend *mem = &h->memory;
    void *s = h->stream;
    ifn_nano_device_work *d = l->work;
    float *value = &d->experts.sum[214];
    if (mem->copy(mem->context, t->buffer, value, sizeof(float), IFN_COPY_D2H, s) ||
        mem->sync(mem->context, s))
        return IFN_GPU_ERROR;
    if (t->buffer[0] != -156.0f / 16384.0f)
        return IFN_FORMAT;
    t->buffer[0] = -155.0f / 16384.0f;
    size_t bytes = 3072u * 768 * sizeof(uint16_t);
    if (mem->copy(mem->context, value, t->buffer, sizeof(float), IFN_COPY_H2D, s) ||
        mem->copy(mem->context, d->residual.row, b->router.norm, 768 * sizeof(uint16_t),
                  IFN_COPY_H2D, s) ||
        ifn_checked_rms(d->experts.sum, d->residual.row, 768, 1e-5f, d->normalized, s) ||
        mem->copy(mem->context, d->scaled.source, b->router.up, bytes, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_project(d->scaled.source, bytes, d->normalized, 768, d->routed, 3072, s) ||
        ifn_nano_device_write(h, &b->feed, &d->residual, &d->mixed, d->dense.shared, d->routed,
                              &d->rows) ||
        ifn_checked_finite(d->rows.data, 3 * 3072, &d->invalid, s) || mem->sync(mem->context, s))
        return IFN_GPU_ERROR;
    t->replacements++;
    return IFN_OK;
}
#endif

static ifn_status ifn_capture(void *ctx, const ifn_nano_device_lane *l, const ifn_nano_block *b,
                              size_t mixer) {
    ifn_capture_target *t = ctx;
    const ifn_nano_device_history *h = &l->history;
    const ifn_nano_device_work *d = l->work;
#ifdef IFN_TEST_SUM_INTERVENTION
    ifn_status status = ifn_replace_sum(ctx, l, b, mixer);
    if (status)
        return status;
#endif
    if (!ifn_put(t, h, d->input, 3072))
        return IFN_IO;
    if (b->mixer == 'M') {
        const void *old;
        void *next;
        if (ifn_nano_history_gdp(h, mixer, sizeof(ifn_gdp_state), &old, &next))
            return IFN_FORMAT;
        const ifn_gdp_state *state = next;
        if (!ifn_put(t, h, d->projected.projected, 16896) ||
            !ifn_put(t, h, d->recurrent.conv, 16896) ||
            !ifn_put(t, h, state->state, 24 * 64 * 128) ||
            !ifn_put(t, h, d->recurrent.output, 1536) || !ifn_put(t, h, d->update, 3072))
            return IFN_IO;
    } else {
        const ifn_nano_attention_scratch *a = &d->attention;
        if (!ifn_put(t, h, a->q, 4096) || !ifn_put(t, h, a->iq, 512) ||
            !ifn_put(t, h, a->coeff, 4) || !ifn_put(t, h, a->index, 128) ||
            !ifn_put(t, h, a->key, 256) || !ifn_put(t, h, a->value, 256) ||
            !ifn_put(t, h, a->work.ids, h->position + 1) || !ifn_put(t, h, a->attended, 4096) ||
            !ifn_put(t, h, a->output, 3072))
            return IFN_IO;
    }
    if (b->ffn) {
        if (!ifn_put(t, h, d->feed, 3072) || !ifn_put(t, h, d->dense.hidden, b->w1.rows) ||
            !ifn_put(t, h, d->dense.shared, 3072))
            return IFN_IO;
        if (b->ffn == 'E') {
            const ifn_nano_route_scratch *r = &d->experts;
            if (!ifn_put(t, h, d->shortcut, 3072) || !ifn_put(t, h, r->logits, 512) ||
                !ifn_put(t, h, r->work.ids, 10) || !ifn_put(t, h, r->work.weights, 10) ||
                !ifn_put(t, h, r->latent, 768) || !ifn_put(t, h, r->rows, 7680) ||
                !ifn_put(t, h, r->sum, 768) || !ifn_put(t, h, d->normalized, 768) ||
                !ifn_put(t, h, d->routed, 3072))
                return IFN_IO;
        }
    }
    t->blocks++;
    return ifn_put(t, h, d->rows.data, 9216) ? IFN_OK : IFN_IO;
}

#ifdef IFN_DEVICE_GREEDY_CONTROL
typedef struct {
    unsigned calls, stop;
} ifn_poll_count;

#ifdef IFN_STATUS_PICK_CONTROL
typedef struct {
    ifn_nano_device_lane *lane;
    bool injected;
} ifn_bad_pick;

/* Inject a layer failure on the main stream before selection, leaving
 * the scores finite so an ordinary argmax would incorrectly succeed. */
static bool ifn_inject_status(void *ctx) {
    ifn_bad_pick *p = ctx;
    ifn_nano_device_history *h = &p->lane->history;
    if (!p->injected && h->staged_rows == 255u) {
        if (h->fill(&p->lane->work->invalid, 1, sizeof(unsigned), h->stream))
            return true;
        p->injected = true;
    }
    return false;
}
#endif

static bool ifn_cancel_at_poll(void *ctx) {
    ifn_poll_count *poll = ctx;
    return ++poll->calls == poll->stop;
}
#endif

static bool ifn_cancel(void *ctx) {
    return ++*(unsigned *)ctx == 9;
}

/* Count completed blocks through the observer. With no readout, the
 * next cancellation poll after block 40 precedes history publication. */
static ifn_status ifn_track_progress(void *ctx, const ifn_nano_device_lane *lane,
                                     const ifn_nano_block *block, size_t mixer) {
    (void)block;
    (void)mixer;
    unsigned *completed = ctx;
    ++*completed;
    if (*completed == 40 && lane->history.staged_rows != 255u)
        return IFN_FORMAT;
    return IFN_OK;
}

static bool ifn_cancel_before_commit(void *ctx) {
    return *(const unsigned *)ctx == 40;
}

#ifdef IFN_MX4_INDEXED_CONTROL
/* Simulate an indexed projection rejecting the first routed block.
 * Later successful routes must not clear the token's failure word. */
static ifn_status ifn_mark_bad_route(void *ctx, const ifn_nano_device_lane *lane,
                                     const ifn_nano_block *block, size_t mixer) {
    (void)mixer;
    unsigned *routes = ctx;
    if (block->ffn != 'E' || (*routes)++)
        return IFN_OK;
    const ifn_nano_device_history *h = &lane->history;
    return h->fill(&lane->work->invalid, 1, sizeof lane->work->invalid, h->stream) ? IFN_GPU_ERROR
                                                                                   : IFN_OK;
}
#endif

#ifdef IFN_GDP_CARRY_CONTROL
#include <math.h>

static ifn_status ifn_corrupt_carry(void *ctx, const ifn_nano_device_lane *l,
                                    const ifn_nano_block *b, size_t mixer) {
    if (b->mixer != 'M' || mixer != 31)
        return IFN_OK;
    const ifn_nano_device_history *h = &l->history;
    const void *old;
    void *next;
    if (ifn_nano_history_gdp(h, mixer, sizeof(ifn_gdp_state), &old, &next))
        return IFN_FORMAT;
    ifn_gdp_state *state = next;
    return h->memory.copy(h->memory.context, &state->carry[23][63][127], ctx, sizeof(double),
                          IFN_COPY_H2D, h->stream)
               ? IFN_GPU_ERROR
               : IFN_OK;
}
#endif

/* Save logits at settings end, assistant EOS and the retried token.
 * The second pass skips readout elsewhere until the final token. */
static float *ifn_checkpoint_logits(float *repeat, size_t position) {
    switch (position) {
    case 15:
        return repeat + 262144;
    case 22:
        return repeat + 2 * 262144;
    case 23:
        return repeat + 3 * 262144;
    default:
        return NULL;
    }
}

static int ifn_trial(ifn_nano_device_lane *l, ifn_capture_target *t, const uint32_t *tokens,
                     float *logits, float *repeat) {
    size_t count = l->history.plan.capacity;
#ifdef IFN_TEST_RESIDUAL_CROSS
    if (count != 5)
        return 1;
#endif
#ifdef IFN_DEVICE_GREEDY_CONTROL
    unsigned expected[sizeof ifn_trace_turns / sizeof *ifn_trace_turns];
    if (count > sizeof expected / sizeof *expected)
        return 1;
#endif
#ifdef IFN_ROUTE_FORK_CONTROL
    /* Step entry, each block through the first MoE, route entry, then
     * the first cancellation check after gate and latent submission. */
    unsigned first = 0;
    while (first < 40 && l->text->blocks[first].ffn != 'E')
        ++first;
    ifn_poll_count partial = {0, first + 4};
    unsigned finished = 0;
    if (first == 40 ||
        ifn_nano_device_step(l, tokens[0], NULL, 0, ifn_cancel_at_poll, &partial,
                             ifn_track_progress, &finished) != IFN_CANCELLED ||
        finished != first || partial.calls != partial.stop || l->history.position ||
        l->history.staged_rows || !l->history.ready)
        return 1;
    puts("cancelled partial shortcut before join");
#endif
    unsigned calls = 0;
    ifn_nano_device_observer replay = NULL;
    void *opaque = NULL;
#ifdef IFN_TEST_SUM_INTERVENTION
    t->history = &l->history;
    replay = ifn_replace_sum;
    opaque = t;
#endif
    if (ifn_nano_device_step(l, 262144, NULL, 0, NULL, NULL, NULL, NULL) != IFN_INVALID_ARGUMENT ||
        ifn_nano_device_step(l, 1, logits, 1, NULL, NULL, NULL, NULL) != IFN_INVALID_ARGUMENT ||
        ifn_nano_device_step(l, 1, NULL, 0, ifn_cancel, &calls, NULL, NULL) != IFN_CANCELLED ||
        l->history.position || l->history.staged_rows)
        return 1;
#ifdef IFN_MX4_INDEXED_CONTROL
    unsigned routes = 0;
    for (size_t i = 0; i < 262144; ++i)
        logits[i] = -1;
    if (ifn_nano_device_step(l, tokens[0], logits, 262144, NULL, NULL, ifn_mark_bad_route,
                             &routes) != IFN_FORMAT ||
        routes != IFN_NANO_ROUTE_SLOTS || l->history.position || l->history.staged_rows ||
        !l->history.ready)
        return 1;
    for (size_t i = 0; i < 262144; ++i)
        if (logits[i] != -1)
            return 1;
    puts("invalid route rejected before logits and history publication");
#endif
#ifdef IFN_GDP_CARRY_CONTROL
    double bad = INFINITY;
    if (ifn_nano_device_step(l, 1, NULL, 0, NULL, NULL, ifn_corrupt_carry, &bad) != IFN_FORMAT ||
        l->history.position || l->history.staged_rows)
        return 1;
    puts("nonfinite carry rejected before commit");
#endif
    for (unsigned pos = 0; pos < count; pos++) {
        if (pos == 23) {
            /* Preserve a live prefix across a cancellation after assistant EOS. */
            unsigned completed = 0;
            if (ifn_nano_device_step(l, tokens[pos], NULL, 0, ifn_cancel_before_commit, &completed,
                                     ifn_track_progress, &completed) != IFN_CANCELLED ||
                completed != 40 || l->history.position != pos || l->history.staged_rows)
                return 1;
        }
        ifn_status status =
            ifn_nano_device_step(l, tokens[pos], logits, 262144, NULL, NULL, ifn_capture, t);
        if (status || l->history.position != pos + 1 ||
            fwrite(logits, 4, 262144, t->file) != 262144) {
            fprintf(stderr, "GPU step %u status %u at block %zu\n", pos, (unsigned)status,
                    t->blocks);
            return 1;
        }
        size_t best = 0;
        for (size_t i = 1; i < 262144; i++)
            if (logits[i] > logits[best])
                best = i;
#ifdef IFN_DEVICE_GREEDY_CONTROL
        expected[pos] = (unsigned)best;
#endif
        float *saved = ifn_checkpoint_logits(repeat, pos);
        if (saved)
            memcpy(saved, logits, 262144 * sizeof(float));
        printf("position %u greedy %zu blocks %zu\n", pos, best, t->blocks);
    }
    if (fflush(t->file) || t->blocks != 40 * count ||
        ifn_nano_device_step(l, 42, NULL, 0, NULL, NULL, NULL, NULL) != IFN_LIMIT ||
        ifn_nano_history_reset(&l->history))
        return 1;
#ifdef IFN_TEST_SUM_INTERVENTION
    if (t->replacements != 1)
        return 1;
    t->replacements = 0;
#endif
    for (size_t i = 0; i + 1 < count; ++i) {
        float *saved = ifn_checkpoint_logits(repeat, i);
        if (ifn_nano_device_step(l, tokens[i], saved ? repeat : NULL, saved ? 262144 : 0, NULL,
                                 NULL, replay, opaque))
            return 1;
        if (saved && memcmp(repeat, saved, 262144 * sizeof(float)))
            return 1;
    }
    if (ifn_nano_device_step(l, tokens[count - 1], repeat, 262144, NULL, NULL, NULL, NULL) ||
        memcmp(logits, repeat, 262144 * sizeof(float)))
        return 1;
#ifdef IFN_TEST_SUM_INTERVENTION
    if (t->replacements != 1)
        return 1;
    puts("one sum intervention on each pass");
#endif
#ifdef IFN_DEVICE_GREEDY_CONTROL
    if (ifn_nano_history_reset(&l->history))
        return 1;
    unsigned pick = 262144;
#ifdef IFN_STATUS_PICK_CONTROL
    ifn_bad_pick fault = {l, false};
    pick = 262145;
    if (ifn_nano_device_greedy(l, tokens[0], &pick, ifn_inject_status, &fault) != IFN_FORMAT ||
        !fault.injected || pick != 262145 || l->history.position || l->history.staged_rows ||
        !l->history.ready || l->status.invalid != 262144)
        return 1;
    puts("invalid greedy status rejected without publication");
#endif
#ifdef IFN_PARITY_CONTROL
    l->decode = true;
    /* Poison the committed bank, then reset and reuse the same graph. */
    ifn_nano_device_history *h = &l->history;
    if (h->fill((unsigned char *)h->base + h->plan.bank[0].offset, 255, h->plan.stride,
                h->stream) ||
        ifn_nano_device_greedy(l, tokens[0], &pick, NULL, NULL) != IFN_FORMAT || pick != 262145 ||
        h->position || h->staged_rows || !h->ready || l->status.invalid != 262144 ||
        ifn_nano_history_reset(h))
        return 1;
#endif
    ifn_poll_count poll = {0};
    if (ifn_nano_device_greedy(l, tokens[0], &pick, ifn_cancel_at_poll, &poll) ||
        pick != expected[0] || !poll.calls || ifn_nano_history_reset(&l->history))
        return 1;
    /* Cancel at the final poll after reduction and transfer. */
    poll.stop = poll.calls;
    poll.calls = 0;
    pick = 262144;
    if (ifn_nano_device_greedy(l, tokens[0], &pick, ifn_cancel_at_poll, &poll) != IFN_CANCELLED ||
        pick != 262144 || l->history.position || l->history.staged_rows)
        return 1;
    for (size_t pos = 0; pos < count; ++pos) {
        pick = 262144;
        if (ifn_nano_device_greedy(l, tokens[pos], &pick, NULL, NULL) || pick != expected[pos] ||
            l->history.position != pos + 1)
            return 1;
    }
#ifdef IFN_PARITY_CONTROL
    if (l->parity[0].launches != (count + 1) / 2 + 3 || l->parity[1].launches != count / 2)
        return 1;
    puts("parity replay fault, reset, cancellation and retry passed");
#endif
    puts("device greedy matched all full-row selections");
#endif
    puts("cancel, retry, context bound, reset and prefill/decode exact");
    return 0;
}

#ifdef IFN_TEST_RESIDUAL_CROSS
/* Cross the two first-position outputs isolated by nano_projection_origin.py.
 * Recurrent history and all other streams stay on the vector schedule. */
static ifn_status ifn_cross_capture(void *ctx, const ifn_nano_device_lane *l,
                                    const ifn_nano_block *b, size_t mixer) {
    ifn_capture_target *t = ctx;
    const ifn_nano_device_history *h = &l->history;
    if (!h->position && !b->layer) {
        const ifn_device_backend *mem = &h->memory;
        const unsigned columns[] = {2044, 2 * 3072 + 580};
        const float initial[] = {95.0f / 65536, 205.0f / 128};
        const float donor[] = {94.0f / 65536, 206.0f / 128};
        if (t->blocks || t->crossed)
            return IFN_FORMAT;
        for (unsigned j = 0; j < 2; ++j) {
            float *v = l->work->rows.data + columns[j];
            if (mem->copy(mem->context, t->buffer, v, sizeof(float), IFN_COPY_D2H, h->stream) ||
                mem->sync(mem->context, h->stream))
                return IFN_GPU_ERROR;
            if (t->buffer[0] != initial[j])
                return IFN_FORMAT;
            if (t->mask & (1u << j)) {
                t->buffer[0] = donor[j];
                if (mem->copy(mem->context, v, t->buffer, sizeof(float), IFN_COPY_H2D, h->stream) ||
                    mem->sync(mem->context, h->stream))
                    return IFN_GPU_ERROR;
                t->crossed |= 1u << j;
            }
        }
    }
    return ifn_capture(ctx, l, b, mixer);
}

static int ifn_cross_trial(ifn_nano_device_lane *lane, ifn_capture_target *t, float *logits,
                           char **paths) {
    for (unsigned mask = 1; mask <= 3; ++mask) {
        int failed = fclose(t->file);
        t->file = NULL;
        if (failed || ifn_nano_history_reset(&lane->history) ||
            !(t->file = fopen(paths[mask - 1], "wbx")))
            return 1;
        t->mask = mask;
        t->crossed = 0;
        t->blocks = 0;
        for (unsigned i = 0; i < 5; ++i)
            if (ifn_nano_device_step(lane, ifn_trace_tokens[i], logits, 262144, NULL, NULL,
                                     ifn_cross_capture, t) ||
                fwrite(logits, 4, 262144, t->file) != 262144)
                return 1;
        if (t->crossed != mask || t->blocks != 200 || fflush(t->file))
            return 1;
    }
    return 0;
}
#endif

int main(int argc, char **argv) {
#ifdef IFN_TEST_RESIDUAL_CROSS
    if (argc != 7 || strcmp(argv[3], "--five"))
        return 1;
    argc = 4;
#endif
    const uint32_t *tokens;
    size_t count = ifn_trace_input(argc, argv, 3, &tokens);
#ifdef IFN_TEST_SUM_INTERVENTION
    if (!(count == 5 && tokens == ifn_trace_tokens) && tokens != ifn_trace_turns)
        return 1;
#endif
    if (!count)
        return 1;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_text text = {0};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *s = NULL;
    ifn_nano_device_lane lane = {0};
    ifn_capture_target *t = calloc(1, sizeof *t);
    float *output = malloc((count > 5 ? 5u : 2u) * 262144 * sizeof(float));
#ifdef IFN_NANO_RESIDENT_ROUTE
    const size_t budget = (size_t)54 << 30;
#elif defined(IFN_NANO_RESIDENT_FEED)
    const size_t budget = (size_t)7 << 30;
#elif defined(IFN_NANO_RESIDENT_GDP)
    const size_t budget = (size_t)6 << 30;
#elif defined(IFN_NANO_RESIDENT_OUTPUT)
    const size_t budget = (size_t)2 << 30;
#else
    const size_t budget = 512u << 20;
#endif
    int failed = !t || !output || !(t->file = fopen(argv[2], "wbx")) ||
                 ifn_nano_open(argv[1], count, NULL, &owner) || ifn_nano_bind_text(&owner, &text) ||
                 b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 ifn_nano_device_prepare(&lane, &text, &b, s, ifn_nano_work_bytes(),
                                         ifn_cuda_memset_async) != IFN_LIMIT ||
                 lane.history.base || lane.work ||
                 ifn_nano_device_prepare(&lane, &text, &b, s, budget, ifn_cuda_memset_async);
    if (!failed) {
        printf("workspace %zu history %zu\n", ifn_nano_work_bytes(), lane.history.plan.bytes);
        failed = ifn_trial(&lane, t, tokens, output, output + 262144);
#ifdef IFN_TEST_RESIDUAL_CROSS
        if (!failed)
            failed = ifn_cross_trial(&lane, t, output, argv + 4);
#endif
    }
#ifdef IFN_PARITY_CONTROL
    if (ifn_nano_device_close(&lane) || lane.parity[0].exec || lane.parity[1].exec ||
        lane.parity[0].graph || lane.parity[1].graph)
        return 1;
#endif
    if (ifn_nano_device_close(&lane) || ifn_nano_device_close(&lane))
        return 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    ifn_nano_close(&owner);
    if (t && t->file && fclose(t->file))
        failed = 1;
    free(t);
    free(output);
    return failed;
}
