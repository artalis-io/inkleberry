/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_TRACE_INPUT_H
#define IFN_NANO_TRACE_INPUT_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Keep the original pair as the prefix. Position four evicts the
 * first projection from each four-tap causal convolution. */
static const uint32_t ifn_trace_tokens[] = {1, 42, 17, 42, 2047};

static size_t ifn_trace_length(int argc, char **argv, int required) {
    if (argc == required)
        return 2;
    if (argc == required + 1 && !strcmp(argv[required], "--five"))
        return sizeof ifn_trace_tokens / sizeof ifn_trace_tokens[0];
    return 0;
}
#endif
