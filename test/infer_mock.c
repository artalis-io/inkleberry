/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Fake execution checks facade ownership/concurrency, never GPU numerics. */
#include "infer_internal.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>

struct ifn_gpu_weights {
    ifn_options allocator;
};

struct ifn_session {
    ifn_options allocator;
    bool batch_busy;
};

atomic_int ifn_infer_mock_pause, ifn_infer_mock_arrived, ifn_infer_mock_resume;
atomic_uint ifn_infer_mock_uploads;
atomic_uint ifn_infer_mock_resets, ifn_infer_mock_calls, ifn_infer_mock_enables;
atomic_uint ifn_infer_mock_fail, ifn_infer_mock_close_fail, ifn_infer_mock_upload_fail;
atomic_uint ifn_infer_mock_prefix_fail, ifn_infer_mock_disables, ifn_infer_mock_create_fail;
const char *ifn_infer_mock_tokenizer;

ifn_status ifn_gpu_weights_create(const ifn_weight_config *c, const ifn_options *a,
                                  ifn_gpu_weights **out) {
    (void)c;
    *out = ifn_infer_alloc(a, sizeof **out);
    if (!*out)
        return IFN_OUT_OF_MEMORY;
    (*out)->allocator = *a;
    return IFN_OK;
}

ifn_status ifn_gpu_weights_load(ifn_gpu_weights *w, const ifn_inkling_checkpoint *cp) {
    (void)w;
    (void)cp;
    atomic_fetch_add(&ifn_infer_mock_uploads, 1);
    return atomic_load(&ifn_infer_mock_upload_fail) ? IFN_GPU_ERROR : IFN_OK;
}

ifn_status ifn_gpu_weights_destroy(ifn_gpu_weights **w) {
    if (*w) {
        if (atomic_load(&ifn_infer_mock_close_fail))
            return IFN_GPU_ERROR;
        ifn_infer_free(&(*w)->allocator, *w);
    }
    *w = NULL;
    return IFN_OK;
}

ifn_status ifn_session_create(ifn_gpu_weights *w, const ifn_session_config *c, const ifn_options *a,
                              ifn_session **out) {
    (void)w;
    (void)c;
    unsigned fault = atomic_load(&ifn_infer_mock_create_fail);
    if (fault == 1)
        return IFN_BUSY;
    if (fault == 2)
        return IFN_GPU_ERROR;
    *out = ifn_infer_alloc(a, sizeof **out);
    if (!*out)
        return IFN_OUT_OF_MEMORY;
    (*out)->allocator = *a;
    (*out)->batch_busy = false;
    return fault == 3 ? IFN_GPU_ERROR : IFN_OK;
}

ifn_status ifn_session_destroy(ifn_session **s) {
    if (*s) {
        if ((*s)->batch_busy)
            return IFN_BUSY;
        if (atomic_load(&ifn_infer_mock_close_fail))
            return IFN_GPU_ERROR;
        ifn_infer_free(&(*s)->allocator, *s);
    }
    *s = NULL;
    return IFN_OK;
}

ifn_status ifn_session_owned_plan(ifn_gpu_weights *w, const ifn_session_config *c,
                                  const ifn_options *a, uint64_t *out) {
    (void)w;
    (void)c;
    (void)a;
    *out = 1024;
    return IFN_OK;
}

ifn_status ifn_session_prefix_cache(ifn_session *s, uint32_t enabled) {
    if (s && s->batch_busy)
        return IFN_BUSY;
    if (enabled)
        atomic_fetch_add(&ifn_infer_mock_enables, 1);
    else
        atomic_fetch_add(&ifn_infer_mock_disables, 1);
    return atomic_load(&ifn_infer_mock_prefix_fail) == (enabled ? 2u : 1u) ? IFN_GPU_ERROR : IFN_OK;
}

ifn_status ifn_session_prefix_info(ifn_session *s, ifn_prefix_info *out) {
    (void)s;
    out->reused_tokens = 0;
    return IFN_OK;
}

ifn_status ifn_session_reset(ifn_session *s) {
    if (s && s->batch_busy)
        return IFN_BUSY;
    atomic_fetch_add(&ifn_infer_mock_resets, 1);
    return atomic_load(&ifn_infer_mock_fail) == 2
               ? ifn_native_error(IFN_GPU_ERROR, 700, "mock reset failure")
               : ifn_error(IFN_OK, "");
}

ifn_status ifn_session_generate_controlled(ifn_session *s, const int32_t *tokens, size_t n,
                                           size_t limit, const ifn_decode_options *options,
                                           ifn_token_callback cb, void *ctx,
                                           ifn_decode_stats *stats,
                                           const ifn_run_control *control) {
    if (s && s->batch_busy)
        return IFN_BUSY;
    (void)tokens;
    (void)options;
    atomic_fetch_add(&ifn_infer_mock_calls, 1);
    if (atomic_load(&ifn_infer_mock_pause) == 1) {
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
    if (atomic_load(&ifn_infer_mock_pause) == 3) {
        if (control->prefilled)
            control->prefilled(control->context, n / 2);
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
    if (control->prefilled && !control->cancelled(control->context))
        control->prefilled(control->context, n);
    stats->generation.prompt_tokens = (uint32_t)n;
    if (control->cancelled(control->context))
        return IFN_CANCELLED;
    if (atomic_load(&ifn_infer_mock_fail) == 1)
        return ifn_native_error(IFN_GPU_ERROR, 719, "mock native operation");
    for (size_t i = 0; i < limit; i++) {
        if (control->cancelled(control->context))
            return IFN_CANCELLED;
        /* Fixture token IDs 65/66 are ordinary UTF-8 text, no draft tokens. */
        int32_t token = i % 2 ? 66 : 65;
        stats->generation.generated_tokens++;
        if (!cb(ctx, token)) {
            stats->generation.finish_reason = IFN_FINISH_CALLBACK;
            break;
        }
    }
    if (atomic_load(&ifn_infer_mock_pause) == 2) {
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
    return IFN_OK;
}

/* CPU double for the optional native batch owner, never numerical evidence. */
struct ifn_batch_executor {
    ifn_session *session;
    uint32_t profile;
    bool prepared;
    ifn_batch_input inputs[2];
    ifn_batch_result results[2];
    bool active[2], occupied[2], pending[2];
    size_t processed[2];
    uint64_t generation[2];
};

atomic_uint ifn_infer_mock_batch_prepares, ifn_infer_mock_batch_runs;
atomic_uint ifn_infer_mock_batch_retire_fail, ifn_infer_mock_batch_result_fail;
atomic_uint ifn_infer_mock_batch_admit_fail, ifn_infer_mock_batch_admits;
atomic_uint ifn_infer_mock_batch_prepare_fail, ifn_infer_mock_batch_run_fail,
    ifn_infer_mock_batch_close_fail;

ifn_status ifn_batch_executor_describe(ifn_session *s, ifn_batch_plan *out) {
    if (s && s->batch_busy)
        return IFN_BUSY;
    memset(out, 0, sizeof *out);
    out->host_bytes = sizeof(ifn_batch_executor);
    out->additional_device_bytes = 4096;
    out->parent_device_bytes = 1024;
    out->combined_device_bytes = 5120;
    return IFN_OK;
}

ifn_status ifn_batch_executor_describe_profile(ifn_session *s, uint32_t profile,
                                               ifn_batch_plan *out) {
    if (profile != IFN_BATCH_PROFILE_MMA_V1 && profile != IFN_BATCH_PROFILE_MMA_MTP1_V1)
        return IFN_UNSUPPORTED;
    return ifn_batch_executor_describe(s, out);
}

ifn_status ifn_batch_executor_create(ifn_session *s, const ifn_batch_config *c,
                                     ifn_batch_executor **out) {
    *out = NULL;
    if (s && s->batch_busy)
        return IFN_BUSY;
    ifn_batch_executor *b = ifn_infer_alloc(&s->allocator, sizeof *b);
    if (!b)
        return IFN_OUT_OF_MEMORY;
    memset(b, 0, sizeof *b);
    b->session = s;
    b->profile = c->profile;
    b->prepared = false;
    s->batch_busy = true;
    *out = b;
    return IFN_OK;
}

ifn_status ifn_batch_executor_prepare(ifn_batch_executor *b) {
    atomic_fetch_add(&ifn_infer_mock_batch_prepares, 1);
    if (atomic_load(&ifn_infer_mock_batch_prepare_fail))
        return IFN_GPU_ERROR;
    b->prepared = true;
    return IFN_OK;
}

ifn_status ifn_batch_executor_run(ifn_batch_executor *b, const ifn_batch_input *in, size_t count,
                                  ifn_batch_result *out) {
    if (!b->prepared)
        return IFN_INFER_NOT_READY;
    atomic_fetch_add(&ifn_infer_mock_batch_runs, 1);
    memset(out, 0, count * sizeof *out);
    bool active[2] = {false, false};
    if (atomic_load(&ifn_infer_mock_pause) == 1) {
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
    for (size_t i = 0; i < count; i++) {
        out[i].profile = b->profile;
        out[i].generation.prompt_tokens = (uint32_t)in[i].token_count;
        active[i] = true;
        if (in[i].control->prefilled && !in[i].control->cancelled(in[i].control->context))
            in[i].control->prefilled(in[i].control->context, in[i].token_count);
    }
    if (atomic_load(&ifn_infer_mock_batch_run_fail))
        return IFN_GPU_ERROR;
    for (;;) {
        bool work = false;
        for (size_t i = 0; i < count; i++) {
            if (!active[i])
                continue;
            ifn_generate_stats *g = &out[i].generation;
            if (in[i].control->cancelled(in[i].control->context)) {
                active[i] = false;
                out[i].status = IFN_CANCELLED;
                g->finish_reason = IFN_FINISH_CANCELLED;
                continue;
            }
            int32_t token = g->generated_tokens % 2 ? 66 : 65;
            g->generated_tokens++;
            g->last_token = token;
            if (!in[i].emit(in[i].context, token)) {
                active[i] = false;
                g->finish_reason = IFN_FINISH_CALLBACK;
            } else if (g->generated_tokens >= in[i].max_new)
                active[i] = false;
            work |= active[i];
        }
        if (!work)
            break;
    }
    if (atomic_load(&ifn_infer_mock_pause) == 2) {
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
    return IFN_OK;
}

static void ifn_infer_mock_batch_pause_at(int stage) {
    if (atomic_load(&ifn_infer_mock_pause) == stage) {
        atomic_store(&ifn_infer_mock_arrived, 1);
        while (!atomic_load(&ifn_infer_mock_resume))
            ifn_test_yield();
    }
}

static void ifn_infer_mock_batch_tick_lane(ifn_batch_executor *b, unsigned i) {
    if (!b->active[i])
        return;
    ifn_batch_input *in = &b->inputs[i];
    ifn_batch_result *out = &b->results[i];
    ifn_generate_stats *g = &out->generation;
    if (in->control->cancelled(in->control->context)) {
        b->active[i] = false;
        out->status = IFN_CANCELLED;
        g->finish_reason = IFN_FINISH_CANCELLED;
        return;
    }
    int32_t token = g->generated_tokens % 2 ? 66 : 65;
    g->generated_tokens++;
    g->last_token = token;
    if (!in->emit(in->context, token)) {
        b->active[i] = false;
        g->finish_reason = IFN_FINISH_CALLBACK;
    } else if (g->generated_tokens >= in->max_new)
        b->active[i] = false;
}

static ifn_status ifn_infer_mock_batch_tick(ifn_batch_executor *b) {
    if (atomic_load(&ifn_infer_mock_batch_run_fail))
        return IFN_GPU_ERROR;
    for (unsigned i = 0; i < 2; i++)
        ifn_infer_mock_batch_tick_lane(b, i);
    return IFN_OK;
}

ifn_status ifn_batch_executor_admit(ifn_batch_executor *b, const ifn_batch_input *input,
                                    ifn_batch_ticket *ticket) {
    ifn_infer_mock_batch_pause_at(3);
    atomic_fetch_add(&ifn_infer_mock_batch_admits, 1);
    if (atomic_load(&ifn_infer_mock_batch_admit_fail) == 1)
        return IFN_BUSY; /* unexpected native rejection after provider acceptance */
    unsigned slot = input->slot;
    if (slot >= 2 || b->occupied[slot] || b->generation[slot] == UINT64_MAX)
        return IFN_INVALID_ARGUMENT;
    b->generation[slot]++;
    b->inputs[slot] = *input;
    b->active[slot] = b->occupied[slot] = true;
    memset(&b->results[slot], 0, sizeof b->results[slot]);
    b->results[slot].profile = b->profile;
    b->results[slot].generation.prompt_tokens = (uint32_t)input->token_count;
    *ticket = (ifn_batch_ticket){b->generation[slot], slot};
    if (atomic_load(&ifn_infer_mock_batch_admit_fail) == 2)
        return IFN_GPU_ERROR;
    if (input->control->prefilled && !input->control->cancelled(input->control->context))
        input->control->prefilled(input->control->context, input->token_count);
    ifn_infer_mock_batch_tick_lane(b, slot);
    return IFN_OK;
}

ifn_status ifn_batch_executor_begin(ifn_batch_executor *b, const ifn_batch_input *inputs,
                                    size_t count, ifn_batch_ticket *tickets) {
    if (!b->prepared)
        return IFN_BUSY;
    ifn_infer_mock_batch_pause_at(1);
    for (size_t i = 0; i < count; i++) {
        unsigned slot = inputs[i].slot;
        b->inputs[slot] = inputs[i];
        b->occupied[slot] = b->active[slot] = true;
        b->results[slot].profile = b->profile;
        b->results[slot].generation.prompt_tokens = (uint32_t)inputs[i].token_count;
        b->generation[slot]++;
        tickets[i] = (ifn_batch_ticket){b->generation[slot], slot};
        if (inputs[i].control->prefilled &&
            !inputs[i].control->cancelled(inputs[i].control->context))
            inputs[i].control->prefilled(inputs[i].control->context, inputs[i].token_count);
    }
    return ifn_infer_mock_batch_tick(b);
}

ifn_status ifn_batch_executor_enqueue(ifn_batch_executor *b, const ifn_batch_input *in,
                                      ifn_batch_ticket *ticket) {
    if (atomic_load(&ifn_infer_mock_batch_admit_fail))
        return IFN_GPU_ERROR;
    unsigned slot = in->slot;
    if (slot >= 2 || b->occupied[slot] || b->generation[slot] == UINT64_MAX)
        return IFN_BUSY;
    b->generation[slot]++;
    b->inputs[slot] = *in;
    b->occupied[slot] = b->pending[slot] = true;
    b->active[slot] = false;
    b->processed[slot] = 0;
    memset(&b->results[slot], 0, sizeof b->results[slot]);
    b->results[slot].profile = b->profile;
    b->results[slot].generation.prompt_tokens = (uint32_t)in->token_count;
    *ticket = (ifn_batch_ticket){b->generation[slot], slot};
    return IFN_OK;
}

ifn_status ifn_batch_executor_begin_deferred(ifn_batch_executor *b, const ifn_batch_input *inputs,
                                             size_t count, ifn_batch_ticket *tickets) {
    if (!b->prepared)
        return IFN_BUSY;
    for (size_t i = 0; i < count; i++) {
        ifn_status rc = ifn_batch_executor_enqueue(b, &inputs[i], &tickets[i]);
        if (rc)
            return rc;
    }
    return IFN_OK;
}

ifn_status ifn_batch_executor_prefill_advance(ifn_batch_executor *b, ifn_batch_ticket ticket,
                                              bool *done) {
    *done = false;
    unsigned slot = ticket.slot;
    if (slot >= 2 || !b->occupied[slot] || !b->pending[slot] ||
        b->generation[slot] != ticket.generation)
        return IFN_INVALID_ARGUMENT;
    if (atomic_load(&ifn_infer_mock_batch_run_fail))
        return IFN_GPU_ERROR;
    ifn_batch_input *in = &b->inputs[slot];
    if (!in->control->cancelled(in->control->context)) {
        b->processed[slot]++;
        in->control->prefilled(in->control->context, b->processed[slot]);
        if (b->processed[slot] < in->token_count)
            return IFN_OK;
    }
    b->pending[slot] = false;
    b->active[slot] = true;
    ifn_infer_mock_batch_tick_lane(b, slot);
    *done = true;
    return IFN_OK;
}

ifn_status ifn_batch_executor_step(ifn_batch_executor *b) {
    ifn_infer_mock_batch_pause_at(2);
    return ifn_infer_mock_batch_tick(b);
}

ifn_status ifn_batch_executor_result(ifn_batch_executor *b, ifn_batch_ticket ticket,
                                     ifn_batch_result *out) {
    if (ticket.slot >= 2 || ticket.generation != b->generation[ticket.slot] ||
        !b->occupied[ticket.slot])
        return IFN_INVALID_ARGUMENT;
    if (atomic_load(&ifn_infer_mock_batch_result_fail))
        return IFN_GPU_ERROR;
    if (b->active[ticket.slot] || b->pending[ticket.slot])
        return IFN_BUSY;
    *out = b->results[ticket.slot];
    return IFN_OK;
}

ifn_status ifn_batch_executor_retire(ifn_batch_executor *b, ifn_batch_ticket ticket) {
    if (ticket.slot >= 2 || ticket.generation != b->generation[ticket.slot] ||
        !b->occupied[ticket.slot])
        return IFN_INVALID_ARGUMENT;
    if (b->active[ticket.slot] || b->pending[ticket.slot])
        return IFN_BUSY;
    if (atomic_load(&ifn_infer_mock_batch_retire_fail))
        return IFN_GPU_ERROR;
    memset(&b->inputs[ticket.slot], 0, sizeof b->inputs[ticket.slot]);
    b->occupied[ticket.slot] = false;
    return IFN_OK;
}

ifn_status ifn_batch_executor_close(ifn_batch_executor **ptr) {
    if (!ptr)
        return IFN_INVALID_ARGUMENT;
    ifn_batch_executor *b = *ptr;
    if (!b)
        return IFN_OK;
    if (atomic_load(&ifn_infer_mock_batch_close_fail))
        return IFN_GPU_ERROR;
    ifn_session *s = b->session;
    s->batch_busy = false;
    ifn_infer_free(&s->allocator, b);
    *ptr = NULL;
    return IFN_OK;
}

/* Fake vision owner/execution for facade ownership tests only. Native GPU
 * qualification uses the actual encoder and does not link this translation unit. */
struct ifn_vision_patch_owner {
    ifn_options allocator;
};

atomic_uint ifn_infer_mock_images;
float ifn_infer_mock_first_pixel;

ifn_status ifn_vision_session_encoder_create(const ifn_inkling_checkpoint *cp, size_t n, int device,
                                             const ifn_options *a,
                                             struct ifn_vision_patch_owner **out) {
    (void)cp;
    (void)n;
    (void)device;
    *out = ifn_infer_alloc(a, sizeof **out);
    if (!*out)
        return IFN_OUT_OF_MEMORY;
    (*out)->allocator = *a;
    return IFN_OK;
}

ifn_status ifn_vision_session_encoder_destroy(struct ifn_vision_patch_owner **p) {
    if (*p) {
        if (atomic_load(&ifn_infer_mock_close_fail))
            return IFN_GPU_ERROR;
        ifn_infer_free(&(*p)->allocator, *p);
    }
    *p = NULL;
    return IFN_OK;
}

ifn_status ifn_session_generate_image(ifn_session *s, const int32_t *tokens, size_t n, size_t limit,
                                      const ifn_decode_options *options,
                                      const ifn_vision_request *v, int32_t *out, size_t capacity,
                                      ifn_token_callback cb, void *ctx, ifn_decode_stats *stats,
                                      const ifn_run_control *control) {
    (void)out;
    (void)capacity;
    if (!v || !v->encoder || !v->image_count || !v->images[0].pixels || !v->images[0].count)
        return IFN_INVALID_ARGUMENT;
    ifn_infer_mock_first_pixel = v->images[0].pixels[0];
    atomic_fetch_add(&ifn_infer_mock_images, 1);
    return ifn_session_generate_controlled(s, tokens, n, limit, options, cb, ctx, stats, control);
}
