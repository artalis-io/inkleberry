/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "lane.h"
#include "internal.h"
#include <string.h>

struct ifn_nano_lane {
    ifn_options allocator;
    ifn_nano_text text;
    size_t position;
    ifn_nano_history history[2][32];
    ifn_nano_cache cache[8];
    ifn_nano_streams streams;
    float input[3072];
    ifn_nano_workspace gdp;
    ifn_nano_query query;
    ifn_nano_feed feed;
};

void ifn_nano_lane_reset(ifn_nano_lane *lane) {
    if (!lane)
        return;
    lane->position = 0;
    memset(lane->history[0], 0, sizeof lane->history[0]);
}

size_t ifn_nano_lane_position(const ifn_nano_lane *lane) {
    return lane ? lane->position : 0;
}

void ifn_nano_lane_destroy(ifn_nano_lane *lane) {
    if (lane)
        lane->allocator.release(lane->allocator.context, lane);
}

ifn_status ifn_nano_lane_create(const ifn_nano_checkpoint *owner, const ifn_options *options,
                                ifn_nano_lane **out) {
    return ifn_nano_lane_create_sized(owner, owner ? owner->config.context : 0, options, out);
}

ifn_status ifn_nano_lane_create_sized(const ifn_nano_checkpoint *owner, size_t capacity,
                                      const ifn_options *options, ifn_nano_lane **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!owner)
        return IFN_INVALID_ARGUMENT;
    if (!capacity || capacity > owner->config.context)
        return IFN_LIMIT;
    ifn_nano_text text;
    ifn_status status = ifn_nano_bind_text(owner, &text);
    if (status)
        return status;
    ifn_options allocator;
    status = ifn_options_resolve(options, &allocator);
    if (status)
        return status;
    size_t bytes;
    if (!ifn_size_mul(capacity, 8 * 640 * sizeof(float), &bytes) ||
        !ifn_size_add(sizeof(ifn_nano_lane), bytes, &bytes))
        return IFN_LIMIT;
    ifn_nano_lane *lane = allocator.allocate(allocator.context, bytes);
    if (!lane)
        return IFN_OUT_OF_MEMORY;
    lane->allocator = allocator;
    lane->text = text;
    float *base = (float *)(lane + 1);
    for (size_t i = 0; i < 8; i++) {
        lane->cache[i] =
            (ifn_nano_cache){capacity, base, base + 128 * capacity, base + 384 * capacity};
        base += 640 * capacity;
    }
    ifn_nano_lane_reset(lane);
    *out = lane;
    return IFN_OK;
}

static ifn_status ifn_nano_layer(ifn_nano_lane *lane, const ifn_nano_block *b, size_t *g, size_t *s,
                                 ifn_nano_observe_fn observe, void *opaque) {
    ifn_status status = ifn_nano_read(&b->attention, &lane->streams, lane->input);
    if (status)
        return status;
    size_t pos = lane->position;
    const float *update;
    if (b->mixer == 'M' && *g < 32) {
        ifn_nano_history *current = lane->history[pos % 2] + *g,
                         *next = lane->history[1 - pos % 2] + *g;
        if (current->position != pos)
            return IFN_FORMAT;
        status = ifn_nano_mixer(&b->gdp, ifn_cpu_bf16_dot, lane->input, current, next, &lane->gdp,
                                false);
        update = lane->gdp.output;
        (*g)++;
    } else if (b->mixer == '*' && *s < 8) {
        status = ifn_nano_attend(&b->sparse, lane->input, pos, &lane->cache[*s], &lane->query);
        update = lane->query.output;
        (*s)++;
    } else
        return IFN_FORMAT;
    if (!status)
        status = ifn_nano_finish(lane->text.owner, b, &lane->streams, update, &lane->feed,
                                 &lane->streams, false);
    if (!status && observe) {
        ifn_nano_trace trace = {b,
                                lane->input,
                                update,
                                b->mixer == 'M' ? &lane->gdp : NULL,
                                b->mixer == '*' ? &lane->query : NULL,
                                b->mixer == 'M' ? lane->history[1 - pos % 2] + (*g - 1) : NULL,
                                b->mixer == '*' ? lane->cache + (*s - 1) : NULL,
                                b->ffn ? &lane->feed : NULL,
                                &lane->streams};
        status = observe(opaque, &trace);
    }
    return status;
}

ifn_status ifn_nano_step(ifn_nano_lane *lane, uint32_t token, float *logits, size_t count,
                         bool (*cancelled)(void *), void *context, ifn_nano_observe_fn observe,
                         void *opaque) {
    if (!lane || count != (logits ? 262144u : 0u))
        return IFN_INVALID_ARGUMENT;
    if (lane->position >= lane->cache[0].capacity)
        return IFN_LIMIT;
    if (cancelled && cancelled(context))
        return IFN_CANCELLED;
    ifn_status status = ifn_nano_embed(&lane->text, token, &lane->streams);
    size_t g = 0, s = 0;
    for (size_t i = 0; !status && i < 40; i++) {
        if (cancelled && cancelled(context))
            return IFN_CANCELLED;
        status = ifn_nano_layer(lane, lane->text.blocks + i, &g, &s, observe, opaque);
    }
    if (status)
        return status;
    if (g != 32 || s != 8)
        return IFN_FORMAT;
    if (logits) {
        status = ifn_nano_read(&lane->text.readout, &lane->streams, lane->input);
        if (status)
            return status;
        for (size_t row = 0; row < count; row += 1024) {
            if (cancelled && cancelled(context))
                return IFN_CANCELLED;
            status = ifn_cpu_linear(ifn_cpu_bf16_dot, lane->text.output + row * 6144, 1024,
                                    lane->input, 3072, logits + row);
            if (status)
                return status;
        }
    }
    if (cancelled && cancelled(context))
        return IFN_CANCELLED;
    lane->position++;
    return IFN_OK;
}
