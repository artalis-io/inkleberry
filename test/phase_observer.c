/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "phase_observer.h"
#include <assert.h>

int main(void) {
    ifn_phase_observer o = {.expected = 4096};
    ifn_phase_observe(&o, 0, 20);
    ifn_phase_observe(&o, 2048, 40);
    assert(!ifn_phase_valid(&o, 10, 50, 80));
    ifn_phase_observe(&o, 4096, 60);
    assert(ifn_phase_valid(&o, 10, 70, 100));
    assert((o.start - 10) + (o.end - o.start) + (100 - o.end) == 90);
    assert(!ifn_phase_valid(&o, 10, 50, 100));
    assert(!ifn_phase_valid(&o, 30, 70, 100));
    ifn_phase_observe(&o, 4096, 80);
    assert(!ifn_phase_valid(&o, 10, 90, 100));
    o = (ifn_phase_observer){.expected = 4096};
    ifn_phase_observe(&o, 2048, 20);
    assert(o.invalid); /* Restored cache is not uncached prefill. */
    o = (ifn_phase_observer){.expected = 4096};
    ifn_phase_observe(&o, 0, 20);
    ifn_phase_observe(&o, 2048, 30);
    ifn_phase_observe(&o, 1024, 40);
    assert(o.invalid);
    o = (ifn_phase_observer){.expected = 4096};
    ifn_phase_observe(&o, 0, 20);
    ifn_phase_observe(&o, 2048, 40);
    ifn_phase_observe(&o, 4096, 30);
    assert(o.invalid);
    return 0;
}
