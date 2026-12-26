/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_WORKER_H
#define IFN_SMALL_WORKER_H
#include <stdbool.h>
#include "small/mapped.h"
#include "small/plan.h"

enum {
    IFN_SMALL_INPUT_LIMIT = IFN_SMALL_PILOT_PROMPT_LIMIT,
    IFN_SMALL_OUTPUT_LIMIT = IFN_SMALL_DECODE_LIMIT,
    IFN_SMALL_DEVICE_NAMES = 84
};
typedef struct ifn_small_worker ifn_small_worker;
ifn_status ifn_small_worker_devices(char names[IFN_SMALL_DEVICE_NAMES]);
ifn_status ifn_small_worker_plan(ifn_small_plan *);
ifn_status ifn_small_worker_open(ifn_small_worker **, const ifn_small_mapped *,
                                 const ifn_small_plan *, const ifn_options *);
ifn_status ifn_small_worker_step(ifn_small_worker *, const int32_t *, size_t, int32_t *,
                                 bool (*)(void *), void *);
ifn_status ifn_small_worker_retire(ifn_small_worker *);
ifn_status ifn_small_worker_close(ifn_small_worker **);
#ifdef IFN_SMALL_VISION
#ifdef IFN_SMALL_PAIR_ROWS
#error "Vision requires a singleton Small worker"
#endif
#include "vision_input.h"
ifn_status ifn_small_worker_enable_vision(ifn_small_worker *, size_t);
ifn_status ifn_small_worker_image(ifn_small_worker *, const int32_t *, size_t,
                                  const ifn_vision_request_image *, const ifn_options *, int32_t *,
                                  bool (*)(void *), void *);
#endif
#ifdef IFN_SMALL_PAIR_ROWS
/* Borrowed only for one synchronous admission. */
typedef struct {
    void *context;
    bool (*ready)(void *);
    void (*emit)(void *, int32_t);
} ifn_small_peer_sink;

ifn_status ifn_small_worker_admit(ifn_small_worker *, unsigned, const int32_t *, size_t, size_t,
                                  int32_t *, const ifn_small_peer_sink *, bool (*)(void *), void *);
ifn_status ifn_small_worker_tick(ifn_small_worker *, unsigned, int32_t[2]);
ifn_status ifn_small_worker_drop(ifn_small_worker *, unsigned);
#endif
#endif
