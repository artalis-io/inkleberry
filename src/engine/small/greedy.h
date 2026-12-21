/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_GREEDY_H
#define IFN_SMALL_GREEDY_H
#include "ifn_core.h"
#include <stdbool.h>

/* Private synchronous owner. No queue, callback or cross-thread cancellation.
 * The caller supplies distinct input and output buffers for one complete run. */
typedef struct {
    void *owner;
    size_t max_prompt, max_output, capacity;
    int vocabulary;
    ifn_status (*evaluate)(void *, const int *, size_t, int *);
    ifn_status (*retire)(void *);
    bool busy, poisoned;
} ifn_small_greedy;

typedef struct {
    const int *prompt;
    size_t length;
    int *output;
    size_t count;
} ifn_small_request;

ifn_status ifn_small_generate(ifn_small_greedy *, const ifn_small_request *);
#endif
