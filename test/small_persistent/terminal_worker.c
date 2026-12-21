/* SPDX-License-Identifier: Apache-2.0 */
/* Dedicated process fixture. Never include in a serving provider. */
#define ifn_small_worker_tick ifn_small_real_tick
#include "worker.c"
#undef ifn_small_worker_tick

/* Fail after a real state advance and before either new token is visible.
 * One executor and one owner per qualification process. */
ifn_status ifn_small_worker_tick(ifn_small_worker *w, unsigned mask, int32_t ids[2]) {
    static unsigned steps;
    ifn_status rc = ifn_small_real_tick(w, mask, ids);
    if (!rc && ++steps == 16) {
        fputs("injected post-advance device failure\n", stderr);
        return IFN_GPU_ERROR;
    }
    return rc;
}
