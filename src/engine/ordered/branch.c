/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "branch.h"

int ifn_ordered_branch_open(ifn_ordered_branch *p, const ifn_device_backend *b) {
    ifn_completion_backend c = ifn_checked_completion();
    if (!p || p->stream || p->start || p->done || !b || !b->stream_create || !b->stream_destroy ||
        !b->sync || !c.event_create || !c.event_destroy || !c.event_record)
        return 1;
    return b->stream_create(b->context, &p->stream) || !p->stream ||
           c.event_create(b->context, &p->start) || !p->start ||
           c.event_create(b->context, &p->done) || !p->done;
}

static int ifn_ordered_edge(const ifn_device_backend *b, void *from, void *to, void *event) {
    if (!b || !from || !to || from == to || !event)
        return 1;
    ifn_completion_backend c = ifn_checked_completion();
    return !c.event_record || c.event_record(b->context, event, from) ||
           ifn_checked_stream_wait(to, event);
}

int ifn_ordered_branch_fork(const ifn_ordered_branch *p, const ifn_device_backend *b,
                            void *primary) {
    return !p || !p->done || ifn_ordered_edge(b, primary, p->stream, p->start);
}

int ifn_ordered_branch_join(const ifn_ordered_branch *p, const ifn_device_backend *b,
                            void *primary) {
    return !p || !p->start || ifn_ordered_edge(b, p->stream, primary, p->done);
}

int ifn_ordered_branch_drain(const ifn_ordered_branch *p, const ifn_device_backend *b,
                             void *primary) {
    if (!p || !b || !b->sync || !primary)
        return 1;
    int failed = b->sync(b->context, primary);
    if (p->stream && b->sync(b->context, p->stream))
        failed = 1;
    return failed;
}

int ifn_ordered_branch_close(ifn_ordered_branch *p, const ifn_device_backend *b, void *primary) {
    if (!p)
        return 1;
    if (!p->stream && !p->start && !p->done)
        return 0;
    if (ifn_ordered_branch_drain(p, b, primary))
        return 1;
    ifn_completion_backend c = ifn_checked_completion();
    if (p->done && c.event_destroy(b->context, p->done))
        return 1;
    p->done = NULL;
    if (p->start && c.event_destroy(b->context, p->start))
        return 1;
    p->start = NULL;
    if (p->stream && b->stream_destroy(b->context, p->stream))
        return 1;
    p->stream = NULL;
    return 0;
}
