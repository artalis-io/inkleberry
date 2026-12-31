/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nano_request_trial.h"
#include "nano_callback.h"
#include "infer/nemochonk/device_session.h"
#include "engine/device_cuda.h"
#ifdef IFN_NANO_ALL_WEIGHTS
#include "engine/nemochonk/device_lane.h"
#endif
#include "cuda_abi.h"

/* The checked CUDA backend is stateless. Interpose one refusal before
 * freeing either allocation and count retries on this session only. */
typedef struct {
    ifn_device_backend original;
    unsigned calls;
} ifn_release_probe;

static int ifn_refuse_once(void *ctx, void *memory) {
    ifn_release_probe *p = ctx;
    if (++p->calls == 1)
        return -1;
    return p->original.release(p->original.context, memory);
}

int main(int argc, char **argv) {
    ifn_infer_allocator a = {0};
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL, *other = NULL;
    if (argc != 2 || ifn_nano_model_open(argv[1], 4, a, UINT64_MAX, &m))
        return 1;
    ifn_device_scope scope = {-1, NULL};
    void *stream = NULL;
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_release_probe probe = {b, 0};
#ifdef IFN_NANO_ALL_WEIGHTS
    /* The resident images own the immutable weight bank. Admit only the
     * exact four-position plan and reject it one byte short. */
    ifn_nano_history_plan plan;
    size_t work = ifn_nano_work_bytes();
    if (ifn_nano_plan_history(4, SIZE_MAX - work, &plan)) {
        ifn_nano_model_close(&m);
        return 1;
    }
    size_t limit = work + plan.bytes;
#else
    size_t limit = 512u << 20;
#endif
    int failed = b.context || b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream);
    if (!failed) {
        b.context = &probe;
        b.release = ifn_refuse_once;
#ifdef IFN_NANO_ALL_WEIGHTS
        failed = ifn_nano_device_session_open(m, UINT64_MAX, limit - 1, &b, stream,
                                              ifn_cuda_memset_async, &s) != IFN_LIMIT ||
                 s;
#endif
        failed =
            failed ||
            ifn_nano_device_session_open(m, 1, limit, &b, stream, ifn_cuda_memset_async, &s) !=
                IFN_LIMIT ||
            s ||
            ifn_nano_device_session_open(m, UINT64_MAX, limit, &b, stream, ifn_cuda_memset_async,
                                         &s) ||
            ifn_nano_device_session_open(m, UINT64_MAX, limit, &b, stream, ifn_cuda_memset_async,
                                         &other) != IFN_BUSY ||
            other || ifn_nano_model_close(&m) != IFN_BUSY || ifn_trial(s, 1, true) ||
            ifn_callback_check(s, IFN_CALLBACK_CANCEL, IFN_CANCELLED, IFN_FINISH_CANCELLED_V1) ||
            ifn_trial(s, 1, false) || ifn_trial(s, 2, false) || ifn_trial(s, 2, true) ||
            ifn_trial(s, 1, false) || ifn_nano_session_close(&s) != IFN_GPU_ERROR || !s ||
            ifn_nano_model_close(&m) != IFN_BUSY;
    }
    if (ifn_nano_session_close(&other) || ifn_nano_session_close(&s) || s || probe.calls != 3)
        failed = 1;
    if (s || other)
        return 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    if (ifn_nano_model_close(&m))
        failed = 1;
    if (!failed)
        puts("GPU executor cancellation, callback stop, repeat and release retry passed");
    return failed;
}
