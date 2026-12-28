/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_TRACE_INPUT_H
#define IFN_NANO_TRACE_INPUT_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Keep the original pair as the prefix. Position four evicts the
 * first projection from each four-tap causal convolution. */
static const uint32_t ifn_trace_tokens[] = {1, 42, 17, 42, 2047};
/* The capital of France is, without BOS or chat framing. */
static const uint32_t ifn_trace_literal[] = {2599, 9056, 1398, 10188, 1460};
/* Low-effort conversation independently checked in nano_encode.c.
 * The EOS inside the prompt belongs to the completed assistant turn. */
static const uint32_t ifn_trace_turns[] = {
    1,    17,    25415, 18, 36,   3745,   69242, 1322, 7435,  1719, 1449, 1557,  1418,
    2358, 23665, 37,    3,  1091, 213975, 1093,  4,    25415, 2,    3,    25415, 4};

static size_t ifn_trace_input(int argc, char **argv, int required, const uint32_t **tokens) {
    *tokens = ifn_trace_tokens;
    if (argc == required)
        return 2;
    if (argc != required + 1)
        return 0;
    if (!strcmp(argv[required], "--five"))
        return sizeof ifn_trace_tokens / sizeof ifn_trace_tokens[0];
    if (!strcmp(argv[required], "--literal")) {
        *tokens = ifn_trace_literal;
        return sizeof ifn_trace_literal / sizeof ifn_trace_literal[0];
    }
    if (!strcmp(argv[required], "--turns")) {
        *tokens = ifn_trace_turns;
        return sizeof ifn_trace_turns / sizeof ifn_trace_turns[0];
    }
    return 0;
}
#endif
