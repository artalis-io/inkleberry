/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "history.h"
#ifdef IFN_GDP_CARRY_CONTROL
#include "core/ordered/gdp_types.h"
#endif
#include "model/nemochonk/checkpoint.h"

ifn_status ifn_nano_plan_history(size_t context, size_t limit, ifn_nano_history_plan *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_config config;
    ifn_status status = ifn_nano_configure(context, 1, &config);
    if (status)
        return status;
    ifn_state_layout cursor = {256, limit, 0, 0};
    ifn_nano_history_plan plan = {0};
    size_t bank;
    if (!ifn_size_add(config.gdp_bytes, config.conv_bytes, &bank) || bank % 32)
        return IFN_LIMIT;
    plan.capacity = context;
    plan.stride = bank / 32;
#ifdef IFN_GDP_CARRY_CONTROL
    if (plan.stride != offsetof(ifn_gdp_state, carry))
        return IFN_FORMAT;
    plan.stride = sizeof(ifn_gdp_state);
#endif
    for (size_t i = 0; i < 2; i++)
        if (!ifn_state_append(&cursor, 32, plan.stride, plan.bank + i))
            return IFN_LIMIT;
    for (size_t i = 0; i < 8; i++) {
        ifn_nano_cache_layout *cache = plan.cache + i;
        if (!ifn_state_append(&cursor, context, 256 * sizeof(float), &cache->keys) ||
            !ifn_state_append(&cursor, context, 256 * sizeof(float), &cache->values) ||
            !ifn_state_append(&cursor, context, 128 * sizeof(float), &cache->index))
            return IFN_LIMIT;
    }
    plan.bytes = cursor.bytes;
    *out = plan;
    return IFN_OK;
}

static ifn_status ifn_nano_history_clear(ifn_nano_device_history *h) {
    h->ready = false;
    int code = h->fill(h->base, 0, h->plan.bank[0].bytes, h->stream);
    if (code || h->memory.sync(h->memory.context, h->stream))
        return IFN_GPU_ERROR;
    h->position = 0;
    h->staged_rows = 0;
    h->ready = true;
    return IFN_OK;
}

ifn_status ifn_nano_history_reset(ifn_nano_device_history *h) {
    if (!h || !h->ready)
        return IFN_INVALID_ARGUMENT;
    return ifn_nano_history_clear(h);
}

ifn_status ifn_nano_history_prepare(ifn_nano_device_history *h, size_t context, size_t limit,
                                    const ifn_device_backend *memory, void *stream,
                                    int32_t (*fill)(void *, int32_t, size_t, void *)) {
    if (!h || h->base || !memory || !memory->available || !memory->allocate || !memory->release ||
        !memory->sync || !stream || !fill)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_history_plan plan;
    ifn_status status = ifn_nano_plan_history(context, limit, &plan);
    if (status)
        return status;
    size_t available = 0;
    if (memory->available(memory->context, &available))
        return IFN_GPU_ERROR;
    if (plan.bytes > available)
        return IFN_OUT_OF_MEMORY;
    h->plan = plan;
    h->memory = *memory;
    h->stream = stream;
    h->fill = fill;
    if (memory->allocate(memory->context, &h->base, plan.bytes) || !h->base)
        return IFN_GPU_ERROR;
    return ifn_nano_history_clear(h);
}

ifn_status ifn_nano_history_gdp(const ifn_nano_device_history *h, size_t mixer, size_t bytes,
                                const void **current, void **next) {
    if (!h || !h->ready || !current || !next || mixer >= 32 || bytes != h->plan.stride)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    /* The plan has checked both complete banks, including the last mixer. */
    unsigned char *slot = (unsigned char *)h->base + mixer * bytes;
    size_t read = h->position % 2;
    *current = slot + h->plan.bank[read].offset;
    *next = slot + h->plan.bank[1 - read].offset;
    return IFN_OK;
}

ifn_status ifn_nano_history_publish_synced(ifn_nano_device_history *h, bool (*cancel)(void *),
                                           void *context) {
    if (!h || !h->ready)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    h->staged_rows = 0;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    h->position++;
    return IFN_OK;
}

ifn_status ifn_nano_history_finish(ifn_nano_device_history *h, bool (*cancel)(void *),
                                   void *context) {
    if (!h || !h->ready)
        return IFN_INVALID_ARGUMENT;
    if (h->memory.sync(h->memory.context, h->stream)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return ifn_nano_history_publish_synced(h, cancel, context);
}

ifn_status ifn_nano_history_close(ifn_nano_device_history *h) {
    if (!h)
        return IFN_INVALID_ARGUMENT;
    h->ready = false;
    if (h->base && (h->memory.sync(h->memory.context, h->stream) ||
                    h->memory.release(h->memory.context, h->base)))
        return IFN_GPU_ERROR;
    *h = (ifn_nano_device_history){0};
    return IFN_OK;
}
