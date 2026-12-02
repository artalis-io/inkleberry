/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private-state decision export; public poll/result entry points, unchanged core.
 * Synthetic states exhaust the independent guard domain, not provider execution. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static unsigned ifn_formal_rings, ifn_formal_owners;

static void ifn_formal_ring_free(void *context, void *pointer) {
    (void)context;
    (void)pointer;
    ifn_formal_rings++;
}

static void ifn_formal_owner_free(void *context, void *pointer) {
    assert(context == pointer);
    ifn_formal_owners++;
}

static uint64_t ifn_formal_now(void *context) {
    (void)context;
    return 1;
}

int main(void) {
    printf("{\"retirement_domain\":[0,1,2,3,4,5,6,7],"
           "\"lookup_domain\":[0,1,2,3],\"retirement\":[");
    for (unsigned state = 0; state < 8; state++) {
        ifn_serving s = {0};
        ifn_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        s.config.now_ns = ifn_formal_now;
        s.config.allocator.release = ifn_formal_ring_free;
        s.retained = (state & 1) != 0;
        atomic_init(&s.healthy, true);
        atomic_init(&s.draining, false);
        j.used = (state & 1) != 0;
        j.detached = (state & 2) != 0;
        j.phase = IFN_SERVING_TERMINAL;
        j.envelope.deadline_ns = UINT64_MAX;
        j.envelope.owner = &j;
        j.envelope.release = ifn_formal_owner_free;
        atomic_init(&j.done, (state & 4) != 0);
        atomic_init(&j.terminal, true);
        atomic_init(&j.read, 0);
        atomic_init(&j.written, 0);
        ifn_formal_rings = ifn_formal_owners = 0;
        ifn_serving_poll(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, ifn_formal_rings, ifn_formal_owners);
    }
    printf("],\"lookup\":[");
    for (unsigned state = 0; state < 4; state++) {
        ifn_serving s = {0};
        ifn_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        j.used = (state & 1) != 0;
        j.generation = 2;
        atomic_init(&j.terminal, true);
        atomic_init(&j.done, true);
        ifn_serving_result result;
        ifn_serving_status status =
            ifn_serving_result_get(&s, (ifn_serving_id){0, (state & 2) ? 2 : 1}, &result);
        printf("%s[%u,%u]", state ? "," : "", state, status == IFN_SERVING_OK);
    }
    puts("]}");
    return 0;
}
