/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine/ordered/branch.h"

typedef struct {
    unsigned step, fail, live, drains;
    int bad;
} ifn_branch_probe;

typedef struct {
    ifn_branch_probe *probe;
    unsigned slot;
} ifn_branch_handle;

typedef struct {
    ifn_branch_probe probe;
    ifn_branch_handle handles[4];
} ifn_branch_fixture;

static int ifn_probe_call(ifn_branch_probe *p) {
    return ++p->step == p->fail;
}

static int ifn_probe_create(void *ctx, void **out) {
    ifn_branch_fixture *f = ctx;
    ifn_branch_probe *p = &f->probe;
    if (*out || p->live >= 3 || ifn_probe_call(p))
        return 1;
    *out = &f->handles[++p->live];
    return 0;
}

static int ifn_probe_destroy(void *ctx, void *owner) {
    ifn_branch_fixture *f = ctx;
    ifn_branch_probe *p = &f->probe;
    if (!p->live || owner != &f->handles[p->live] || (p->drains & 3u) != 3u)
        p->bad = 1;
    if (ifn_probe_call(p))
        return 1;
    --p->live;
    return 0;
}

static int ifn_probe_sync(void *ctx, void *stream) {
    ifn_branch_fixture *f = ctx;
    ifn_branch_handle *s = stream;
    if (s->probe != &f->probe || s->slot > 1)
        return 1;
    f->probe.drains |= 1u << s->slot;
    return ifn_probe_call(&f->probe);
}

static int ifn_probe_record(void *ctx, void *event, void *stream) {
    ifn_branch_fixture *f = ctx;
    unsigned i = f->probe.step == 3 ? 0u : 1u;
    if (event != &f->handles[i + 2] || stream != &f->handles[i])
        f->probe.bad = 1;
    return ifn_probe_call(&f->probe);
}

ifn_completion_backend ifn_checked_completion(void) {
    return (ifn_completion_backend){.event_create = ifn_probe_create,
                                    .event_destroy = ifn_probe_destroy,
                                    .event_record = ifn_probe_record};
}

int ifn_checked_stream_wait(void *stream, void *event) {
    ifn_branch_handle *s = stream, *e = event;
    if (s->probe != e->probe || e->slot != (s->slot ? 2u : 3u))
        s->probe->bad = 1;
    return ifn_probe_call(s->probe);
}

static int ifn_probe_failure(unsigned fail) {
    ifn_branch_fixture f = {0};
    f.probe.fail = fail;
    for (unsigned i = 0; i < 4; ++i)
        f.handles[i] = (ifn_branch_handle){&f.probe, i};
    ifn_device_backend b = {.context = &f,
                            .stream_create = ifn_probe_create,
                            .stream_destroy = ifn_probe_destroy,
                            .sync = ifn_probe_sync};
    void *primary = &f.handles[0];
    ifn_ordered_branch p = {0};
    int failed = ifn_ordered_branch_open(&p, &b) || ifn_ordered_branch_fork(&p, &b, primary) ||
                 ifn_ordered_branch_join(&p, &b, primary) ||
                 ifn_ordered_branch_close(&p, &b, primary);
    if (failed != (fail != 0) || f.probe.step != (fail ? fail : 12u) + (fail == 8 ? 1u : 0u))
        return 1;
    if ((fail == 8 || fail == 9) && (f.probe.drains != 3 || f.probe.live != 3))
        return 1;
    return ifn_ordered_branch_close(&p, &b, primary) || f.probe.live || f.probe.bad || p.stream ||
           p.done || p.start;
}

int main(void) {
    for (unsigned i = 0; i <= 12; ++i)
        if (ifn_probe_failure(i))
            return 1;
    return 0;
}
