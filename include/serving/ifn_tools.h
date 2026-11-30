/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TOOLS_H
#define IFN_TOOLS_H
#include <ifn_infer.h>
#ifdef __cplusplus
extern "C" {
#endif
/* A host supplies an immutable tokenizer and worker-exclusive encode scratch.
 * decode borrows bytes until its next call. Codec context outlives all turns;
 * encode belongs to the worker, decode to the loop. No GPU/network handle is involved. */
typedef struct {
    void *context;
    ifn_status (*encode)(void *, const char *, size_t, uint32_t, int32_t *, size_t, size_t *);
    ifn_status (*decode)(void *, int32_t, const void **, size_t *);
} ifn_tool_codec;
typedef struct ifn_tool_turn ifn_tool_turn;

/* Request-private adapter. create validates/copies JSON; prepare runs on the
 * worker before native creation. All other operations belong to the loop.
 * next returns a borrowed JSON delta, or an empty span. message returns the
 * complete JSON message after successful finish. Output-limit finish may queue
 * a final text delta: drain next again before message/terminal delivery. IFN_LIMIT
 * from finish means an incomplete budget-exhausted turn, not a provider failure.
 * Keep generation constant
 * across next/message for a turn. No adapter executes client tools. */
typedef struct {
    size_t struct_size;
    ifn_status (*create)(const ifn_tool_codec *, ifn_infer_allocator, ifn_infer_bytes, uint32_t,
                         ifn_tool_turn **, size_t *);
    ifn_infer_input_v1 *(*input)(ifn_tool_turn *);
    ifn_status (*prepare)(ifn_tool_turn *);
    ifn_status (*push)(ifn_tool_turn *, int32_t);
    ifn_status (*next)(ifn_tool_turn *, uint64_t, ifn_infer_bytes *);
    ifn_status (*finish)(ifn_tool_turn *, uint32_t);
    ifn_status (*message)(ifn_tool_turn *, uint64_t, ifn_infer_bytes *);
    unsigned (*calls)(ifn_tool_turn *);
    void (*destroy)(ifn_tool_turn *);
} ifn_tool_api;

#ifdef __cplusplus
}
#endif
#endif
