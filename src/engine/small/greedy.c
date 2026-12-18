/* SPDX-License-Identifier: Apache-2.0 */
#include "greedy.h"

ifn_status ifn_small_generate(ifn_small_greedy *w, const ifn_small_request *r) {
    if (!w || !w->owner || !w->evaluate || !w->retire || !r || !r->prompt || !r->length ||
        !r->output || !r->count)
        return IFN_INVALID_ARGUMENT;
    if (w->poisoned)
        return IFN_GPU_ERROR;
    if (w->busy)
        return IFN_BUSY;
    if (r->length > w->max_prompt || r->count > w->max_output || r->length > w->capacity ||
        r->count > w->capacity - r->length)
        return IFN_LIMIT;
    for (size_t i = 0; i < r->length; i++)
        if (r->prompt[i] < 0 || r->prompt[i] >= w->vocabulary)
            return IFN_INVALID_ARGUMENT;
    /* Input rejection is recoverable. Once work begins, only a successful
     * retirement on both devices can make the owner reusable. */
    w->busy = true;
    ifn_status st = IFN_OK;
    for (size_t i = 0; i < r->count; i++) {
        int id = -1;
        st = w->evaluate(w->owner, i ? r->output + i - 1 : r->prompt, i ? 1 : r->length, &id);
        if (!st && (id < 0 || id >= w->vocabulary))
            st = IFN_FORMAT;
        if (st)
            break;
        r->output[i] = id;
    }
    if (!st)
        st = w->retire(w->owner);
    if (st) {
        w->poisoned = true;
        for (size_t i = 0; i < r->count; i++)
            r->output[i] = -1;
    }
    w->busy = false;
    return st;
}
