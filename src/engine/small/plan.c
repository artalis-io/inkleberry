/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "plan.h"
#include "internal.h"
#include "../../model/small/quant.h"

/* Match the long-prompt build of inkling2_small_cuda_attention.cu. Compact
 * local rings are a different layout and must not lower this reservation. */
enum {
    IFN_SMALL_STAGE_LAYERS = IFN_SMALL_MODEL_LAYERS / 2,
    IFN_SMALL_EXPERTS_PER_LAYER = IFN_SMALL_MODEL_EXPERTS,
    IFN_SMALL_TOP_K = IFN_SMALL_MODEL_TOP,
    IFN_SMALL_CONTEXT_LIMIT = 32768,
    IFN_SMALL_CHANNELS = IFN_SMALL_MODEL_HIDDEN,
    IFN_SMALL_KV_CHANNELS = IFN_SMALL_MODEL_KV,
    IFN_SMALL_COMPONENTS = IFN_SMALL_CHANNELS * (3 * IFN_SMALL_MODEL_INTERMEDIATE),
    IFN_SMALL_NV_BYTES = IFN_SMALL_COMPONENTS / IFN_NVFP4_VALUES_PER_BYTE +
                         IFN_SMALL_COMPONENTS / IFN_NVFP4_BLOCK_VALUES,
    IFN_SMALL_MX_BYTES = IFN_SMALL_COMPONENTS + IFN_SMALL_COMPONENTS / IFN_MXFP8_BLOCK_VALUES
};

_Static_assert(IFN_SMALL_MX_LAYERS % 2 == 0 && IFN_SMALL_MX_LAYERS <= IFN_SMALL_STAGE_LAYERS &&
                   IFN_SMALL_MODEL_INTERMEDIATE % IFN_MXFP8_BLOCK_VALUES == 0 &&
                   IFN_SMALL_MODEL_HIDDEN % IFN_NVFP4_BLOCK_VALUES == 0,
               "expert block layout or stripe split changed");
_Static_assert(IFN_SMALL_MODEL_LAYERS % 2 == 0 &&
                   IFN_SMALL_STAGE_LAYERS % IFN_SMALL_MODEL_BLOCK == 0 &&
                   IFN_SMALL_EXPERTS_PER_LAYER % 2 == 0,
               "two GPU stripes require whole experts and complete blocks");

static bool ifn_small_add(size_t *sum, size_t count, size_t bytes) {
    size_t value;
    return ifn_size_mul(count, bytes, &value) && ifn_size_add(*sum, value, sum);
}

static ifn_status ifn_small_plan_layout(bool striped, const ifn_small_requirements *r,
                                        const ifn_small_limits *limits, ifn_small_plan *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_small_plan){0};
    if (!r || !limits || !r->context || !r->host_fixed || !r->pinned_staging)
        return IFN_INVALID_ARGUMENT;
    if (r->context > IFN_SMALL_CONTEXT_LIMIT)
        return IFN_LIMIT;
    ifn_small_plan p = {0};
    const size_t layers = IFN_SMALL_STAGE_LAYERS;
    const size_t row =
        2 * IFN_SMALL_CHANNELS +
        IFN_SMALL_MODEL_HEADS * (3 * IFN_SMALL_MODEL_HEAD + IFN_SMALL_MODEL_REL + 1) +
        IFN_SMALL_KV_CHANNELS + 32;
    /* Six history slots include the three possible rejected target inputs. */
    p.convolution = 2 * 6 * layers * (IFN_SMALL_KV_CHANNELS + IFN_SMALL_CHANNELS) * sizeof(float);
    if (!ifn_small_add(&p.kv, r->context, 2 * layers * IFN_SMALL_KV_CHANNELS * sizeof(float)) ||
        !ifn_small_add(&p.attention_scratch, 512, row * sizeof(float)) ||
        !ifn_small_add(&p.attention_scratch, r->context,
                       IFN_SMALL_MODEL_HEAD * IFN_SMALL_MODEL_HEADS * sizeof(float)) ||
        !ifn_small_add(&p.full_host_cache, IFN_SMALL_NV_LAYERS * IFN_SMALL_EXPERTS_PER_LAYER,
                       IFN_SMALL_NV_BYTES + 2 * sizeof(float)) ||
        !ifn_small_add(&p.full_host_cache, IFN_SMALL_MX_LAYERS * IFN_SMALL_EXPERTS_PER_LAYER,
                       IFN_SMALL_MX_BYTES))
        return IFN_LIMIT;
    /* Host cache includes the two per-expert NVFP4 amax scalars. Staging
     * is distinct owned storage, charged once to host and under a sublimit. */
    p.peak.pinned = r->pinned_staging;
    if (r->host_cache > p.full_host_cache || p.peak.pinned > limits->pinned ||
        !ifn_size_add(r->host_fixed, r->host_cache, &p.peak.host) ||
        !ifn_size_add(p.peak.host, p.peak.pinned, &p.peak.host) || p.peak.host > limits->host)
        return IFN_LIMIT;
    for (unsigned i = 0; i < 2; i++) {
        const ifn_small_device_requirements *d = &r->device[i];
        /* Two expert stripes own 192 IDs in each layer. Attention stays 24/24. */
        const size_t mx_layers = striped ? IFN_SMALL_MX_LAYERS / 2 : (i ? IFN_SMALL_MX_LAYERS : 0);
        const size_t minimum = striped ? IFN_SMALL_EXPERTS_PER_LAYER / 2 : IFN_SMALL_TOP_K;
        if (!d->fixed || !d->workspace || !d->vendor_reserve)
            return IFN_INVALID_ARGUMENT;
        /* Keep one complete route resident for each precision on this stage. */
        if (d->nvfp4_slots < minimum || (mx_layers && d->mxfp8_slots < minimum) ||
            d->nvfp4_slots > (layers - mx_layers) * IFN_SMALL_EXPERTS_PER_LAYER ||
            d->mxfp8_slots > mx_layers * IFN_SMALL_EXPERTS_PER_LAYER ||
            !ifn_small_add(&p.expert_bytes[i], d->nvfp4_slots, IFN_SMALL_NV_BYTES) ||
            !ifn_small_add(&p.expert_bytes[i], d->mxfp8_slots, IFN_SMALL_MX_BYTES))
            return IFN_LIMIT;
        size_t peak = d->fixed;
        if (!ifn_size_add(peak, p.expert_bytes[i], &peak) || !ifn_size_add(peak, p.kv, &peak) ||
            !ifn_size_add(peak, p.convolution, &peak) ||
            !ifn_size_add(peak, p.attention_scratch, &peak) ||
            !ifn_size_add(peak, d->workspace, &peak) ||
            !ifn_size_add(peak, d->vendor_reserve, &peak) || peak > limits->device[i])
            return IFN_LIMIT;
        p.peak.device[i] = peak;
    }
    *out = p;
    return IFN_OK;
}

void ifn_small_unreserve(ifn_small_reservation *r) {
    if (!r)
        return;
    while (r->held) {
        unsigned i = --r->held;
        r->budget.release(r->budget.context, i, r->charge[i]);
    }
    *r = (ifn_small_reservation){0};
}

ifn_status ifn_small_reserve(const ifn_small_plan *p, const ifn_small_budget *b,
                             ifn_small_reservation *r) {
    if (!p || !b || !b->claim || !b->release || !r || !p->peak.host || !p->peak.pinned ||
        !p->peak.device[0] || !p->peak.device[1])
        return IFN_INVALID_ARGUMENT;
    if (r->held)
        return IFN_BUSY;
    ifn_small_reservation next = {
        *b, {p->peak.host, p->peak.pinned, p->peak.device[0], p->peak.device[1]}, 0};
    for (unsigned i = 0; i < IFN_SMALL_RESOURCES; ++i) {
        ifn_status status = b->claim(b->context, i, next.charge[i]);
        if (status != IFN_OK) {
            ifn_small_unreserve(&next);
            return status;
        }
        next.held++;
    }
    *r = next;
    return IFN_OK;
}

ifn_status ifn_small_plan_build(const ifn_small_requirements *r, const ifn_small_limits *limits,
                                ifn_small_plan *p) {
    return ifn_small_plan_layout(false, r, limits, p);
}

ifn_status ifn_small_plan_striped(const ifn_small_requirements *r, const ifn_small_limits *limits,
                                  ifn_small_plan *p) {
    return ifn_small_plan_layout(true, r, limits, p);
}
