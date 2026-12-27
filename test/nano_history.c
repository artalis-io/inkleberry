/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine/nemochonk/history.h"
#include <string.h>

typedef struct {
    size_t available, allocated, cleared;
    unsigned releases, syncs;
    bool fail_sync, fail_release, fail_fill, fail_allocate;
} ifn_fake_history;

static int ifn_available(void *ctx, size_t *out) {
    *out = ((ifn_fake_history *)ctx)->available;
    return 0;
}

static int ifn_allocate(void *ctx, void **out, size_t bytes) {
    ifn_fake_history *f = ctx;
    if (f->fail_allocate)
        return 1;
    f->allocated = bytes;
    *out = f;
    return 0;
}

static int ifn_release(void *ctx, void *ptr) {
    ifn_fake_history *f = ctx;
    f->releases++;
    return f->fail_release || ptr != ctx;
}

static int ifn_sync(void *ctx, void *stream) {
    ifn_fake_history *f = ctx;
    f->syncs++;
    return f->fail_sync || stream != ctx;
}

static int32_t ifn_fill(void *ptr, int32_t value, size_t bytes, void *stream) {
    ifn_fake_history *f = stream;
    f->cleared = bytes;
    return f->fail_fill || value != 0 || ptr != stream;
}

static bool ifn_cancel(void *ctx) {
    return ctx != NULL;
}

int main(void) {
    ifn_nano_history_plan p = {0};
    size_t bank = 32u * (24 * 64 * 128 + 3 * 16896) * 4;
    size_t full = 2 * bank + 8u * 8192 * 640 * 4;
    if (ifn_nano_plan_history(8192, full, &p) || p.bytes != full || p.bank[0].offset ||
        p.bank[1].offset != bank || p.stride * 32 != bank)
        return 1;
    size_t cursor = 2 * bank;
    for (size_t i = 0; i < 8; i++) {
        const ifn_nano_cache_layout *c = p.cache + i;
        if (c->keys.offset != cursor || c->values.offset != cursor + 8192 * 256 * 4 ||
            c->index.offset != cursor + 8192 * 512 * 4)
            return 1;
        cursor += 8192 * 640 * 4;
    }
    if (cursor != full || ifn_nano_plan_history(8192, full - 1, &p) != IFN_LIMIT ||
        ifn_nano_plan_history(SIZE_MAX, SIZE_MAX, &p) != IFN_LIMIT ||
        ifn_nano_plan_history(0, SIZE_MAX, &p) != IFN_LIMIT || p.bytes != full)
        return 1;
    ifn_fake_history f = {0};
    ifn_device_backend b = {0};
    b.context = &f;
    b.available = ifn_available;
    b.allocate = ifn_allocate;
    b.release = ifn_release;
    b.sync = ifn_sync;
    ifn_nano_device_history h = {0};
    if (ifn_nano_history_prepare(&h, 2, full, &b, &f, ifn_fill) != IFN_OUT_OF_MEMORY || f.allocated)
        return 1;
    f.available = full;
    f.fail_allocate = true;
    if (ifn_nano_history_prepare(&h, 2, full, &b, &f, ifn_fill) != IFN_GPU_ERROR || h.base)
        return 1;
    f.fail_allocate = false;
    f.fail_fill = true;
    if (ifn_nano_history_prepare(&h, 2, full, &b, &f, ifn_fill) != IFN_GPU_ERROR || !h.base ||
        h.ready || ifn_nano_history_close(&h) || f.releases != 1)
        return 1;
    f.fail_fill = false;
    if (ifn_nano_history_prepare(&h, 2, full, &b, &f, ifn_fill) ||
        f.allocated != 2 * bank + 8 * 2 * 640 * 4 || f.cleared != bank || h.position || !h.ready)
        return 1;
    const void *current = NULL;
    void *next = NULL;
    if (ifn_nano_history_gdp(&h, 32, p.stride, &current, &next) != IFN_INVALID_ARGUMENT ||
        ifn_nano_history_gdp(&h, 0, p.stride - 1, &current, &next) != IFN_INVALID_ARGUMENT ||
        current || next)
        return 1;
    if (ifn_nano_history_finish(&h, NULL, NULL) || h.position != 1 ||
        ifn_nano_history_finish(&h, ifn_cancel, &f) != IFN_CANCELLED || h.position != 1 ||
        ifn_nano_history_finish(&h, NULL, NULL) || h.position != 2 ||
        ifn_nano_history_gdp(&h, 0, p.stride, &current, &next) != IFN_LIMIT ||
        ifn_nano_history_finish(&h, NULL, NULL) != IFN_LIMIT || ifn_nano_history_reset(&h) ||
        h.position)
        return 1;
    f.fail_sync = true;
    if (ifn_nano_history_finish(&h, NULL, NULL) != IFN_GPU_ERROR || h.ready || h.position ||
        ifn_nano_history_close(&h) != IFN_GPU_ERROR || f.releases != 1 || !h.base)
        return 1;
    f.fail_sync = false;
    f.fail_release = true;
    if (ifn_nano_history_close(&h) != IFN_GPU_ERROR || !h.base || h.ready)
        return 1;
    f.fail_release = false;
    return ifn_nano_history_close(&h) || h.base || f.releases != 3 || ifn_nano_history_close(&h);
}
