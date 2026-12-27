/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/cpu/nemochonk/executor.h"
#include "nano_request_trial.h"

int main(int argc, char **argv) {
    ifn_infer_allocator a = {0};
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL, *other = NULL;
    if (ifn_nano_model_open(".", 0, a, UINT64_MAX, &m) != IFN_LIMIT || m ||
        ifn_nano_model_open(".", 4, a, 1, &m) != IFN_LIMIT || m ||
        ifn_nano_session_open(NULL, 1, &s) != IFN_INVALID_ARGUMENT || s ||
        ifn_nano_model_close(&m) || ifn_nano_session_close(&s))
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2 || ifn_nano_model_open(argv[1], 4, a, UINT64_MAX, &m))
        return 1;
    int failed = ifn_nano_session_open(m, 1, &s) != IFN_LIMIT || s ||
                 ifn_nano_session_open(m, UINT64_MAX, &s) ||
                 ifn_nano_session_open(m, UINT64_MAX, &other) ||
                 ifn_nano_model_close(&m) != IFN_BUSY || ifn_trial(s, 1, true);
#ifndef IFN_NANO_ADMISSION_ONLY
    failed =
        failed || ifn_trial(s, 1, false) || ifn_trial(other, 2, false) || ifn_trial(s, 1, false);
#endif
    if (ifn_nano_session_close(&other) || ifn_nano_session_close(&s) || ifn_nano_model_close(&m))
        failed = 1;
    if (!failed)
        puts("Nano executor checks passed");
    return failed;
}
