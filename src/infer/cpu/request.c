/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "provider.h"

static bool ifn_cpu_abi_request_profile(ifn_infer_array ext, const char *profile) {
    if (ifn_cpu_abi_empty(ext))
        return true;
    if (ext.count != 1 || ext.stride < sizeof(ifn_infer_extension_v1) || !ext.data || ext.reserved)
        return false;
    ifn_infer_extension_v1 item;
    memcpy(&item, ext.data, sizeof item);
    if (!ifn_cpu_abi_input(&item.hdr, sizeof item) || item.hdr.struct_size > ext.stride ||
        item.id != IFN_INFER_EXT_BATCH_REQUEST || item.version != 1 ||
        item.payload_bytes < sizeof(ifn_infer_batch_request_v1) || !item.payload)
        return false;
    ifn_infer_batch_request_v1 request;
    memcpy(&request, item.payload, sizeof request);
    return ifn_cpu_abi_input(&request.hdr, sizeof request) &&
           request.hdr.struct_size <= item.payload_bytes &&
           ifn_cpu_abi_equal(request.execution_profile, profile);
}

ifn_status ifn_cpu_abi_request_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                      const ifn_infer_request_config_v1 *cfg,
                                      ifn_infer_request **out, ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    *out = NULL;
    if (!s || !input || !cfg || !ifn_cpu_abi_input(&input->hdr, sizeof *input) ||
        !ifn_cpu_abi_input(&cfg->hdr, sizeof *cfg) || input->reserved || cfg->reserved)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (input->kind != IFN_INPUT_TOKENS || cfg->temperature != 0.0f ||
        !(cfg->top_p > 0.0f && cfg->top_p <= 1.0f) || cfg->top_k < 0 ||
        (cfg->output_kind != IFN_OUTPUT_RAW_TOKENS && cfg->output_kind != IFN_OUTPUT_DISCARD) ||
        cfg->output_flags || (cfg->required_features & ~IFN_CPU_FEATURES) || cfg->history_policy ||
        cfg->cache_scope.bytes || !ifn_cpu_abi_empty(cfg->stops) ||
        !ifn_cpu_abi_request_profile(cfg->extensions, s->profile->name))
        return ifn_cpu_abi_status(err, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE);
    if (!input->token_count || !input->tokens || !cfg->max_output_tokens || input->text.bytes ||
        !ifn_cpu_abi_empty(input->messages))
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (input->token_count > s->context || cfg->max_output_tokens > s->context - input->token_count)
        return ifn_cpu_abi_status(err, IFN_INFER_CONTEXT_LIMIT, IFN_STAGE_VALIDATE);
    size_t count = (size_t)input->token_count;
    size_t bytes = sizeof(ifn_infer_request) + count * sizeof(uint32_t);
    size_t charge = bytes + sizeof(ifn_cpu_abi_charge);
    for (size_t i = 0; i < count; ++i)
        if (input->tokens[i] < 0 || input->tokens[i] >= IFN_INKLING_VOCAB)
            return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_status status = !s->lane ? IFN_INFER_NOT_READY : IFN_OK;
    if (!status && charge > s->host_limit - s->plan - s->request_bytes)
        status = IFN_LIMIT;
    if (!status) {
        ifn_infer_request *r = ifn_cpu_abi_alloc(s->model, bytes);
        if (!r)
            status = IFN_OUT_OF_MEMORY;
        else {
            *r = (ifn_infer_request){
                .parent = s, .count = count, .limit = (size_t)cfg->max_output_tokens};
            r->tokens = (uint32_t *)(r + 1);
            r->discard = cfg->output_kind == IFN_OUTPUT_DISCARD;
            r->batch_profile = cfg->extensions.count != 0;
            r->charge = charge;
            s->request_bytes += charge;
            atomic_init(&r->phase, IFN_REQUEST_PREPARED);
            atomic_init(&r->flags, 0);
            atomic_init(&r->prefilled, 0);
            atomic_init(&r->generated, 0);
            for (size_t i = 0; i < count; ++i)
                r->tokens[i] = (uint32_t)input->tokens[i];
            ++s->requests;
            *out = r;
        }
    }
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

bool ifn_cpu_abi_cancelled(void *context) {
    ifn_infer_request *r = context;
    return (atomic_load_explicit(&r->flags, memory_order_acquire) & IFN_CPU_CANCEL) != 0;
}

static void ifn_cpu_abi_finish(ifn_infer_request *r, ifn_status status, uint32_t reason) {
    unsigned flags = atomic_fetch_or_explicit(&r->flags, IFN_CPU_SEAL, memory_order_acq_rel);
    if (!status && (flags & IFN_CPU_CANCEL)) {
        status = IFN_CANCELLED;
        reason = IFN_FINISH_CANCELLED_V1;
    }
    r->result.resolved_execution_profile = ifn_cpu_abi_text(r->parent->profile->name);
    r->result.status = status;
    r->result.finish_reason = reason;
    r->result.cancel_requested = (flags & IFN_CPU_CANCEL) != 0;
    r->result.input_tokens = r->count;
    r->result.generated_tokens = atomic_load_explicit(&r->generated, memory_order_relaxed);
    atomic_store_explicit(&r->phase,
                          status == IFN_CANCELLED ? IFN_REQUEST_CANCELLED
                          : status                ? IFN_REQUEST_FAILED
                                                  : IFN_REQUEST_COMPLETED,
                          memory_order_release);
}

ifn_status ifn_cpu_abi_prefill(ifn_infer_request *r, ifn_cpu_lane *lane, float *logits) {
    ifn_cpu_lane_reset(lane);
    atomic_store_explicit(&r->phase, IFN_REQUEST_RUNNING, memory_order_release);
    for (size_t i = 0; i < r->count; ++i) {
        if (ifn_cpu_abi_cancelled(r))
            return IFN_CANCELLED;
        ifn_status status = ifn_cpu_lane_advance_controlled(
            lane, r->tokens[i], i + 1 == r->count ? logits : NULL, ifn_cpu_abi_cancelled, r);
        if (status)
            return status;
        atomic_store_explicit(&r->prefilled, i + 1, memory_order_release);
    }
    return IFN_OK;
}

uint32_t ifn_cpu_abi_emit(ifn_infer_request *r, const float *logits, ifn_infer_emit_fn emit,
                          void *context, uint32_t *chosen) {
    if (ifn_cpu_abi_cancelled(r))
        return IFN_FINISH_CANCELLED_V1;
    uint32_t best = 0;
    for (uint32_t i = 1; i < IFN_INKLING_VOCAB; ++i)
        if (logits[i] > logits[best])
            best = i;
    *chosen = best;
    uint64_t index = atomic_fetch_add_explicit(&r->generated, 1, memory_order_acq_rel);
    int32_t token = (int32_t)best;
    if (emit && !r->discard) {
        ifn_infer_event_v1 event = {.hdr = {sizeof event, sizeof event},
                                    .kind = IFN_EVENT_TOKENS,
                                    .sequence = index,
                                    .generated_tokens_so_far = index + 1,
                                    .tokens = &token,
                                    .token_count = 1};
        uint32_t action = emit(context, &event);
        if (action == IFN_CALLBACK_CANCEL) {
            atomic_fetch_or_explicit(&r->flags, IFN_CPU_CANCEL, memory_order_release);
            return IFN_FINISH_CANCELLED_V1;
        }
        if (action == IFN_CALLBACK_STOP)
            return IFN_FINISH_CALLBACK_V1;
        if (action != IFN_CALLBACK_CONTINUE)
            return IFN_FINISH_ERROR_V1;
    }
    return best == IFN_CPU_EOS     ? IFN_FINISH_EOS_V1
           : index + 1 == r->limit ? IFN_FINISH_OUTPUT_LIMIT_V1
                                   : 0;
}

ifn_status ifn_cpu_abi_complete(ifn_infer_request *r, ifn_status status, uint32_t reason) {
    if (reason == IFN_FINISH_CANCELLED_V1 || status == IFN_CANCELLED) {
        status = IFN_CANCELLED;
        reason = IFN_FINISH_CANCELLED_V1;
    } else if (status)
        reason = IFN_FINISH_ERROR_V1;
    else if (reason == IFN_FINISH_ERROR_V1)
        status = IFN_INVALID_ARGUMENT;
    ifn_cpu_abi_finish(r, status, reason);
    return r->result.status;
}

ifn_status ifn_cpu_abi_request_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                   ifn_infer_error_v1 *err) {
    if (!r || (!r->discard && !emit))
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_session *s = r->parent;
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    if (s->batch || atomic_load_explicit(&r->phase, memory_order_acquire) != IFN_REQUEST_PREPARED) {
        ifn_status status = s->batch ? IFN_BUSY : IFN_INFER_INVALID_STATE;
        ifn_cpu_abi_unlock(&s->lock);
        return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
    }
    ifn_status status = ifn_cpu_abi_prefill(r, s->lane, s->logits);
    uint32_t reason = 0;
    uint32_t stage = status ? IFN_STAGE_PREFILL : IFN_STAGE_DECODE;
    while (!status && !reason) {
        uint32_t token;
        reason = ifn_cpu_abi_emit(r, s->logits, emit, context, &token);
        if (!reason && ifn_cpu_abi_cancelled(r))
            reason = IFN_FINISH_CANCELLED_V1;
        if (!reason)
            status = ifn_cpu_lane_advance_controlled(s->lane, token, s->logits,
                                                     ifn_cpu_abi_cancelled, r);
    }
    status = ifn_cpu_abi_complete(r, status, reason);
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, stage);
}

ifn_status ifn_cpu_abi_request_cancel(ifn_infer_request *r, uint32_t *disposition,
                                      ifn_infer_error_v1 *err) {
    if (!r || !disposition)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    unsigned flags = atomic_load_explicit(&r->flags, memory_order_acquire);
    while (!(flags & (IFN_CPU_CANCEL | IFN_CPU_SEAL)) &&
           !atomic_compare_exchange_weak_explicit(&r->flags, &flags, flags | IFN_CPU_CANCEL,
                                                  memory_order_acq_rel, memory_order_acquire)) {
    }
    *disposition = (flags & IFN_CPU_SEAL)     ? IFN_CANCEL_TOO_LATE
                   : (flags & IFN_CPU_CANCEL) ? IFN_CANCEL_ALREADY_REQUESTED
                                              : IFN_CANCEL_ACCEPTED;
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

ifn_status ifn_cpu_abi_request_progress(const ifn_infer_request *r, ifn_infer_progress_v1 *out,
                                        ifn_infer_error_v1 *err) {
    if (!r)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_progress_v1 value = {0};
    value.state = atomic_load_explicit(&r->phase, memory_order_acquire);
    value.cancel_requested =
        (atomic_load_explicit(&r->flags, memory_order_acquire) & IFN_CPU_CANCEL) != 0;
    value.prompt_tokens_processed = atomic_load_explicit(&r->prefilled, memory_order_acquire);
    value.generated_tokens = atomic_load_explicit(&r->generated, memory_order_acquire);
    return ifn_cpu_abi_status(err,
                              ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value),
                              IFN_STAGE_VALIDATE);
}

ifn_status ifn_cpu_abi_request_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                      ifn_infer_error_v1 *err) {
    if (!r)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (atomic_load_explicit(&r->phase, memory_order_acquire) < IFN_REQUEST_COMPLETED)
        return ifn_cpu_abi_status(err, IFN_INFER_NOT_READY, IFN_STAGE_VALIDATE);
    ifn_infer_result_v1 value = r->result;
    return ifn_cpu_abi_status(err,
                              ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value),
                              IFN_STAGE_VALIDATE);
}

ifn_status ifn_cpu_abi_request_close(ifn_infer_request **handle, ifn_infer_error_v1 *err) {
    if (!handle)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE);
    ifn_infer_request *r = *handle;
    if (r) {
        ifn_infer_session *s = r->parent;
        if (!ifn_cpu_abi_lock(&s->lock))
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        if (r->batch) {
            ifn_cpu_abi_unlock(&s->lock);
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        }
        s->request_bytes -= r->charge;
        ifn_cpu_abi_free(s->model, r);
        --s->requests;
        ifn_cpu_abi_unlock(&s->lock);
        *handle = NULL;
    }
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}
