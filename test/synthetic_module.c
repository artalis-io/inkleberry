/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * POSIX test module. The driver owns the worker barrier on standard input. */
#define IFN_SHARED 1
#define IFN_BUILD_SHARED 1
#include "synthetic_provider.h"
#include "synthetic_executor.h"
#include <poll.h>
#include <pthread.h>
#include <unistd.h>

static ifn_status ifn_module_defaults(uint32_t kind, void *out, ifn_infer_error_v1 *e) {
    ifn_status rc = ifn_synthetic_api.defaults(kind, out, e);
    if (!rc && kind == IFN_DEFAULT_REQUEST)
        ((ifn_infer_request_config_v1 *)out)->output_kind = IFN_OUTPUT_TEXT;
    return rc;
}

/* Pause inside the normal RUNNING phase, before emitting any bytes.
 * Only the worker waits. Cancellation still uses the unmodified ABI path. */
static ifn_status ifn_module_begin(ifn_infer_request *r) {
    struct pollfd input = {.fd = STDIN_FILENO, .events = POLLIN};
    if (write(STDOUT_FILENO, "R", 1) != 1)
        return IFN_IO;
    for (unsigned attempt = 0; attempt < 1500; ++attempt) {
        if (ifn_infer_request_cancelled(r))
            return write(STDOUT_FILENO, "C", 1) == 1 ? IFN_OK : IFN_IO;
        int ready = poll(&input, 1, 10);
        if (ready < 0)
            return IFN_IO;
        if (ready) {
            char command;
            return read(STDIN_FILENO, &command, 1) == 1 && command == 'G' ? IFN_OK : IFN_IO;
        }
    }
    return IFN_IO;
}

static ifn_status ifn_module_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                 ifn_infer_error_v1 *e) {
    ifn_infer_executor executor = ifn_synthetic_executor;
    executor.begin = ifn_module_begin;
    return ifn_infer_request_execute(r, emit, context, e, &executor);
}

static ifn_infer_api_v1 ifn_module_api;

static void ifn_module_init(void) {
    ifn_module_api = ifn_synthetic_api;
    ifn_module_api.defaults = ifn_module_defaults;
    ifn_module_api.request_run = ifn_module_run;
}

IFN_API ifn_status IFN_INFER_CALL ifn_infer_get_api(uint32_t major, uint32_t minor,
                                                    const void **out) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (major != IFN_INFER_ABI_MAJOR || minor > IFN_INFER_ABI_MINOR)
        return IFN_INFER_ABI_MISMATCH;
    if (pthread_once(&once, ifn_module_init))
        return IFN_IO;
    *out = &ifn_module_api;
    return IFN_OK;
}
