/* SPDX-License-Identifier: Apache-2.0 */
/* Test-only interception at the C/CUDA boundary. The actual calls below
 * run on the reserved pair. Only their return status is injected. */
#include "device.h"
#include <stdio.h>
#include <stdlib.h>

enum { IFN_COPY, IFN_STAGE, IFN_HEAD, IFN_RESET };

static int operation, device, after, injected;
static void *target;

static int ifn_fail(int op, void *owner, int completed) {
    if (operation != op || target != owner || after != completed)
        return 0;
    injected++;
    return -1;
}

static int ifn_copy_fault(void *w, void *dst, size_t bytes, const void *const *chunks,
                          const size_t *sizes, size_t count) {
    /* Only the selected stripe writes injected. Both uploaders join
     * before the caller reads it. */
    return ifn_fail(IFN_COPY, w, 0) ||
           ifn_small_cuda_scan_overwrite(w, dst, bytes, chunks, sizes, count) ||
           ifn_fail(IFN_COPY, w, 1);
}

static int ifn_stage_fault(void *w, void *peer, int layer, float *out, int n, ifn_small_post *post,
                           void *state, int pos, const uint8_t *taps) {
    int last = layer == 23 + 24 * device;
    return (last && ifn_fail(IFN_STAGE, w, 0)) ||
           ifn_small_cuda_finish_stripes(w, peer, layer, out, n, post, state, pos, taps) ||
           (last && ifn_fail(IFN_STAGE, w, 1));
}

static int ifn_head_fault(void *w, const uint8_t *weights, size_t n, const float *hidden,
                          float *out) {
    return ifn_fail(IFN_HEAD, w, 0) || ifn_small_cuda_head(w, weights, n, hidden, out) ||
           ifn_fail(IFN_HEAD, w, 1);
}

static int ifn_reset_fault(void *s, int length) {
    return ifn_fail(IFN_RESET, s, 0) || ifn_small_sequence_reset(s, length) ||
           ifn_fail(IFN_RESET, s, 1);
}

#define ifn_small_cuda_scan_overwrite ifn_copy_fault
#define ifn_small_cuda_finish_stripes ifn_stage_fault
#define ifn_small_cuda_head ifn_head_fault
#define ifn_small_sequence_reset ifn_reset_fault
#include "executor.h"

/* Lose the final teardown acknowledgement only after actual device
 * cleanup succeeds. Repeating close must not touch the consumed owner. */
static int closes, release_status;

static int ifn_lost_ack(ifn_executor *w) {
    ++closes;
    release_status = ifn_worker_close(w);
    return -1;
}

#define ifn_worker_close ifn_lost_ack
#include "worker.c"
#undef ifn_worker_close

static int ifn_teardown_trial(ifn_small_mapped *m) {
    ifn_options options;
    ifn_small_worker *owner = NULL;
    target = NULL;
    ifn_small_plan plan;
    if (ifn_options_resolve(NULL, &options) || ifn_small_worker_plan(&plan) ||
        ifn_small_worker_open(&owner, m, &plan, &options))
        return 1;
    if (ifn_small_worker_close(&owner) != IFN_GPU_ERROR || !owner || release_status ||
        ifn_small_worker_close(&owner) != IFN_GPU_ERROR || !owner || closes != 1)
        return 1;
    /* Only the test knows that the underlying cleanup actually succeeded. */
    options.release(options.context, owner);
    puts("lost teardown acknowledgement retained owner and refused reuse");
    return 0;
}

static int ifn_trial(ifn_executor *w, ifn_small_mapped *m) {
    int ids[] = {32, 33}, output = 0;
    ifn_small_request r = {ids, operation == IFN_COPY ? 2 : 1, &output, 1};
    injected = 0;
    target = NULL;
    ifn_small_plan plan;
    int bad = ifn_execution_plan(1, false, &plan) || ifn_prepare(w, m, NULL, &plan, 0);
    if (!bad) {
        target = operation == IFN_RESET ? w->sequence.state[device] : w->stripe[device].work;
        ifn_status st = ifn_small_generate(&w->greedy, &r);
        bad = st != IFN_GPU_ERROR || injected != 1 || !w->poisoned || !w->greedy.poisoned ||
              output != -1 || ifn_small_generate(&w->greedy, &r) != IFN_GPU_ERROR || !ifn_retire(w);
    }
    target = NULL;
    bad |= ifn_worker_close(w);
    printf("op=%d gpu=%d after=%d injected=%d failed=%d\n", operation, device, after, injected,
           bad);
    return bad;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    setbuf(stdout, NULL);
    ifn_small_mapped *m = calloc(1, sizeof *m);
    ifn_executor *w = calloc(1, sizeof *w);
    int bad = !m || !w || ifn_small_map(m, argv[1], NULL);
    /* Each simulated status gets an entirely new owner. Never continue
     * after an actual device failure or a failed close. */
    for (operation = IFN_COPY; !bad && operation <= IFN_RESET; ++operation)
        for (device = 0; !bad && device < (operation == IFN_HEAD ? 1 : 2); ++device)
            for (after = 0; !bad && after < 2; ++after)
                bad = ifn_trial(w, m);
    if (!bad)
        bad = ifn_teardown_trial(m);
    if (m)
        ifn_small_unmap(m);
    free(w);
    free(m);
    return bad ? 1 : 0;
}
