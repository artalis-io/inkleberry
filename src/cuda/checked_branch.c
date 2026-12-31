/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine/ordered/branch.h"
#include "engine/device_cuda.h"
#include "cuda_abi.h"

ifn_completion_backend ifn_checked_completion(void) {
    return ifn_cuda_completion_backend();
}

int ifn_checked_stream_wait(void *stream, void *event) {
    if (!stream || !event)
        return 1;
    return ifn_cuda_stream_wait_event(stream, event);
}
