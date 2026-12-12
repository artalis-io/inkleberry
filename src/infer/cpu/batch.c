/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "provider.h"

static ifn_status ifn_cpu_abi_batch_capabilities(ifn_infer_session *s,
                                                 ifn_infer_batch_capabilities_v1 *out,
                                                 ifn_infer_error_v1 *err) {
    if (!s)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_batch_capabilities_v1 value = {.min_members = 1,
                                             .max_members = 2,
                                             .physical_width = 2,
                                             .max_active_runs = 1,
                                             .context_tokens = s->context,
                                             .execution_profile =
                                                 ifn_cpu_abi_text(s->profile->name)};
    return ifn_cpu_abi_status(err,
                              ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value),
                              IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_batch_defaults(ifn_infer_batch_config_v1 *out,
                                             ifn_infer_error_v1 *err) {
    if (!out || out->hdr.struct_size < sizeof *out ||
        out->hdr.struct_size > IFN_INFER_RECORD_MAX_BYTES)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    uint32_t size = out->hdr.struct_size;
    *out = (ifn_infer_batch_config_v1){.hdr = {size, 0},
                                       .max_additional_owned_host_bytes = UINT64_MAX};
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

static ifn_status ifn_cpu_abi_batch_create(ifn_infer_session *s,
                                           const ifn_infer_batch_config_v1 *cfg,
                                           ifn_infer_array members, ifn_infer_batch **out,
                                           ifn_infer_error_v1 *err) {
    if (!out)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    *out = NULL;
    if (!s || !cfg || !ifn_cpu_abi_input(&cfg->hdr, sizeof *cfg) || !members.data ||
        !members.count || members.count > 2 || members.stride < sizeof(ifn_infer_batch_member_v1) ||
        members.stride > IFN_INFER_RECORD_MAX_BYTES || members.reserved ||
        cfg->free_device_headroom)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_batch_member_v1 records[2];
    for (size_t i = 0; i < members.count; ++i) {
        memcpy(&records[i], (const uint8_t *)members.data + i * members.stride, sizeof records[i]);
        if (!ifn_cpu_abi_input(&records[i].hdr, sizeof records[i]) ||
            records[i].hdr.struct_size > members.stride || records[i].reserved ||
            !records[i].request || records[i].request->parent != s ||
            !records[i].request->batch_profile ||
            (!records[i].request->discard && !records[i].emit) ||
            (i && records[0].request == records[1].request))
            return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    }
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_status status = s->batch ? IFN_BUSY : !s->lane ? IFN_INFER_NOT_READY : IFN_OK;
    for (size_t i = 0; !status && i < members.count; ++i)
        if (atomic_load_explicit(&records[i].request->phase, memory_order_acquire) !=
            IFN_REQUEST_PREPARED)
            status = IFN_INFER_INVALID_STATE;
    if (!status &&
        cfg->max_additional_owned_host_bytes < sizeof(ifn_infer_batch) + sizeof(ifn_cpu_abi_charge))
        status = IFN_LIMIT;
    if (!status) {
        ifn_infer_batch *batch = ifn_cpu_abi_alloc(s->model, sizeof *batch);
        if (!batch)
            status = IFN_OUT_OF_MEMORY;
        else {
            *batch = (ifn_infer_batch){.parent = s,
                                       .state = IFN_BATCH_CREATED,
                                       .host_limit = cfg->max_additional_owned_host_bytes,
                                       .count = (size_t)members.count};
            for (size_t i = 0; i < batch->count; ++i) {
                batch->members[i] = records[i];
                records[i].request->batch = batch;
            }
            s->batch = batch;
            *out = batch;
        }
    }
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_batch_bytes(const ifn_infer_batch *batch, size_t *out) {
    size_t base = sizeof *batch + sizeof(ifn_cpu_abi_charge);
    if (batch->count == 1) {
        *out = base;
        return IFN_OK;
    }
    size_t lane_bytes;
    ifn_status status = ifn_cpu_lane_bytes(batch->parent->context, &lane_bytes);
    if (!status &&
        !ifn_size_add(lane_bytes,
                      base + IFN_INKLING_VOCAB * sizeof(float) + 2 * sizeof(ifn_cpu_abi_charge),
                      out))
        status = IFN_LIMIT;
    return status;
}

static ifn_status ifn_cpu_abi_batch_plan(ifn_infer_batch *batch,
                                         ifn_infer_batch_memory_plan_v1 *out,
                                         ifn_infer_error_v1 *err) {
    if (!batch)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    size_t bytes = 0;
    ifn_status status = ifn_cpu_abi_batch_bytes(batch, &bytes);
    if (!status) {
        ifn_infer_batch_memory_plan_v1 value = {.additional_owned_host_bytes = bytes,
                                                .combined_owned_host_bytes =
                                                    (uint64_t)batch->parent->plan + bytes};
        status = ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value);
    }
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_batch_info(ifn_infer_batch *batch, ifn_infer_batch_info_v1 *out,
                                         ifn_infer_error_v1 *err) {
    if (!batch)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    if (!ifn_cpu_abi_lock(&batch->parent->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    ifn_infer_batch_info_v1 value = {.state = batch->state,
                                     .member_count = (uint32_t)batch->count,
                                     .physical_width = 2,
                                     .execution_profile =
                                         ifn_cpu_abi_text(batch->parent->profile->name)};
    ifn_status status = ifn_cpu_abi_copy(out ? &out->hdr : NULL, &value.hdr, sizeof value);
    ifn_cpu_abi_unlock(&batch->parent->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_VALIDATE);
}

static ifn_status ifn_cpu_abi_batch_prepare(ifn_infer_batch *batch, ifn_infer_error_v1 *err) {
    if (!batch)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_session *s = batch->parent;
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_PREPARE);
    size_t bytes = 0;
    ifn_status status = batch->state == IFN_BATCH_CREATED ? ifn_cpu_abi_batch_bytes(batch, &bytes)
                                                          : IFN_INFER_INVALID_STATE;
    if (!status && bytes > batch->host_limit)
        status = IFN_LIMIT;
    if (!status && batch->count == 2) {
        batch->logits = ifn_cpu_abi_alloc(s->model, IFN_INKLING_VOCAB * sizeof(float));
        status = batch->logits ? ifn_cpu_lane_create(&s->model->weights, s->context,
                                                     &s->model->alloc, s->profile, &batch->second)
                               : IFN_OUT_OF_MEMORY;
        if (status) {
            ifn_cpu_abi_free(s->model, batch->logits);
            batch->logits = NULL;
        }
    }
    if (batch->state == IFN_BATCH_CREATED)
        batch->state = status ? IFN_BATCH_FAILED : IFN_BATCH_READY;
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, status, IFN_STAGE_PREPARE);
}

static ifn_status ifn_cpu_abi_batch_run(ifn_infer_batch *batch, ifn_infer_error_v1 *err) {
    if (!batch)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_VALIDATE);
    ifn_infer_session *s = batch->parent;
    if (!ifn_cpu_abi_lock(&s->lock))
        return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_VALIDATE);
    if (batch->state != IFN_BATCH_READY) {
        ifn_cpu_abi_unlock(&s->lock);
        return ifn_cpu_abi_status(err, IFN_INFER_INVALID_STATE, IFN_STAGE_VALIDATE);
    }
    batch->state = IFN_BATCH_RUNNING;
    ifn_cpu_lane *lanes[] = {s->lane, batch->second};
    float *logits[] = {s->logits, batch->logits};
    ifn_status failure = IFN_OK;
    for (size_t i = 0; i < batch->count; ++i) {
        ifn_infer_request *r = batch->members[i].request;
        ifn_status status = ifn_cpu_abi_prefill(r, lanes[i], logits[i]);
        if (status) {
            lanes[i] = NULL;
            (void)ifn_cpu_abi_complete(r, status, 0);
            if (status != IFN_CANCELLED && !failure)
                failure = status;
        }
    }
    while (lanes[0] || lanes[1]) {
        uint32_t tokens[2] = {0};
        for (size_t i = 0; i < batch->count; ++i) {
            if (!lanes[i])
                continue;
            const ifn_infer_batch_member_v1 *member = &batch->members[i];
            uint32_t reason = ifn_cpu_abi_emit(member->request, logits[i], member->emit,
                                               member->context, &tokens[i]);
            if (!reason && ifn_cpu_abi_cancelled(member->request))
                reason = IFN_FINISH_CANCELLED_V1;
            if (reason) {
                ifn_status result = ifn_cpu_abi_complete(member->request, IFN_OK, reason);
                if (result && result != IFN_CANCELLED && !failure)
                    failure = result;
                lanes[i] = NULL;
            }
        }
        for (size_t i = 0; i < batch->count; ++i) {
            if (!lanes[i])
                continue;
            ifn_infer_request *r = batch->members[i].request;
            ifn_status result = ifn_cpu_lane_advance_controlled(lanes[i], tokens[i], logits[i],
                                                                ifn_cpu_abi_cancelled, r);
            if (result) {
                (void)ifn_cpu_abi_complete(r, result, 0);
                if (result != IFN_CANCELLED && !failure)
                    failure = result;
                lanes[i] = NULL;
            }
        }
    }
    batch->state = failure ? IFN_BATCH_FAILED : IFN_BATCH_TERMINAL;
    ifn_cpu_abi_unlock(&s->lock);
    return ifn_cpu_abi_status(err, failure, IFN_STAGE_DECODE);
}

static ifn_status ifn_cpu_abi_batch_close(ifn_infer_batch **handle, ifn_infer_error_v1 *err) {
    if (!handle)
        return ifn_cpu_abi_status(err, IFN_INVALID_ARGUMENT, IFN_STAGE_CLOSE);
    ifn_infer_batch *batch = *handle;
    if (batch) {
        ifn_infer_session *s = batch->parent;
        if (!ifn_cpu_abi_lock(&s->lock))
            return ifn_cpu_abi_status(err, IFN_BUSY, IFN_STAGE_CLOSE);
        ifn_cpu_lane_destroy(batch->second);
        ifn_cpu_abi_free(s->model, batch->logits);
        for (size_t i = 0; i < batch->count; ++i)
            batch->members[i].request->batch = NULL;
        s->batch = NULL;
        ifn_cpu_abi_free(s->model, batch);
        ifn_cpu_abi_unlock(&s->lock);
        *handle = NULL;
    }
    return ifn_cpu_abi_status(err, IFN_OK, 0);
}

const ifn_infer_batch_api_v1 ifn_cpu_abi_batch_table = {sizeof(ifn_infer_batch_api_v1),
                                                        1,
                                                        {0, 0},
                                                        ifn_cpu_abi_batch_capabilities,
                                                        ifn_cpu_abi_batch_defaults,
                                                        ifn_cpu_abi_batch_create,
                                                        ifn_cpu_abi_batch_plan,
                                                        ifn_cpu_abi_batch_info,
                                                        ifn_cpu_abi_batch_prepare,
                                                        ifn_cpu_abi_batch_run,
                                                        ifn_cpu_abi_batch_close};
