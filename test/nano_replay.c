/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine/ordered/replay.h"

typedef struct {
    int fail, released;
} ifn_fake_handle;

int ifn_checked_release_exec(void *p) {
    ifn_fake_handle *h = p;
    if (h->fail)
        return 1;
    return h->released++;
}

int ifn_checked_release_graph(void *p) {
    return ifn_checked_release_exec(p);
}

int main(void) {
    ifn_fake_handle exec = {1, 0}, graph = {1, 0};
    ifn_ordered_replay p = {.graph = &graph, .exec = &exec};
    if (!ifn_ordered_replay_close(&p) || !p.exec || !p.graph || graph.released)
        return 1;
    exec.fail = 0;
    if (!ifn_ordered_replay_close(&p) || p.exec || !p.graph || exec.released != 1)
        return 1;
    graph.fail = 0;
    return ifn_ordered_replay_close(&p) || ifn_ordered_replay_close(&p) || p.graph || p.exec ||
           exec.released != 1 || graph.released != 1;
}
