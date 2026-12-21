/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_HANDOFF_H
#define IFN_SMALL_HANDOFF_H

#include <stddef.h>
#include "../../../src/model/small/geometry.h"

#if defined(IFN_SMALL_DRAFT_2048) + defined(IFN_SMALL_DRAFT_1024) + defined(IFN_SMALL_DRAFT_256) > 1
#error "Select one verifier capacity"
#endif
#if defined(IFN_SMALL_DRAFT_2048) || defined(IFN_SMALL_DRAFT_1024) || defined(IFN_SMALL_DRAFT_256)
#define IFN_SMALL_CAPTURE_TAPS
#endif

enum {
    // Only the verifier can rewind. Wider committed tiles are opt-in.
    IFN_SMALL_TEMPORAL_ROWS = 4,
    // Extended verification requires a full KV bank in every target layer.
#ifdef IFN_SMALL_LOOKUP_TARGET
#if !defined(IFN_SMALL_EXTENDED_PROMPT) || !defined(IFN_SMALL_LONG_PROMPT) || defined(IFN_SMALL_LOCAL_KV) || defined(IFN_SMALL_CAPTURE_TAPS)
#error "Suffix verification requires full long KV and no MTP draft"
#endif
    IFN_SMALL_VERIFY_CONTEXT = 32768,
#elif defined(IFN_SMALL_DRAFT_2048)
    IFN_SMALL_VERIFY_CONTEXT = 2048,
#elif defined(IFN_SMALL_DRAFT_1024)
    IFN_SMALL_VERIFY_CONTEXT = 1024,
#elif defined(IFN_SMALL_DRAFT_256)
    IFN_SMALL_VERIFY_CONTEXT = 256,
#else
    IFN_SMALL_VERIFY_CONTEXT = 128,
#endif
#ifdef IFN_SMALL_ATTENTION_TILE
#if !defined(IFN_SMALL_WIDE_DENSE) || !defined(IFN_SMALL_LONG_PROMPT) || \
    (IFN_SMALL_ATTENTION_TILE != 64 && IFN_SMALL_ATTENTION_TILE != 128 && IFN_SMALL_ATTENTION_TILE != 512)
#error "Wider attention tiles require the long prompt dense fixture"
#endif
    IFN_SMALL_ATTENTION_ROWS = IFN_SMALL_ATTENTION_TILE,
#elif defined(IFN_SMALL_WIDE_DENSE)
    IFN_SMALL_ATTENTION_ROWS = 32,
#else
    IFN_SMALL_ATTENTION_ROWS = 8,
#endif
    // Keep the larger grouped-expert scratch opt-in for both host and CUDA.
#if defined(IFN_SMALL_PASS_4K) + defined(IFN_SMALL_PASS_8K) + defined(IFN_SMALL_PASS_16K) + defined(IFN_SMALL_PASS_22016) > 1
#error "Choose one Small expert window"
#endif
#if defined(IFN_SMALL_PASS_22016)
#if !defined(IFN_SMALL_LONG_PROMPT) || !defined(IFN_SMALL_EXTENDED_PROMPT)
#error "The 22016-row expert window requires the extended prompt fixture"
#endif
    // Round the 21,800-position rotation up to a whole 512-row attention tile.
    IFN_SMALL_PROMPT_ROWS = 22016,
#elif defined(IFN_SMALL_PASS_16K)
    IFN_SMALL_PROMPT_ROWS = 16384,
#elif defined(IFN_SMALL_PASS_8K)
    IFN_SMALL_PROMPT_ROWS = 8192,
#elif defined(IFN_SMALL_PASS_4K)
    IFN_SMALL_PROMPT_ROWS = 4096,
#elif defined(IFN_SMALL_MACRO_PROMPT)
    IFN_SMALL_PROMPT_ROWS = 2048,
#elif defined(IFN_SMALL_WIDE_PROMPT)
    IFN_SMALL_PROMPT_ROWS = 1024,
#else
    IFN_SMALL_PROMPT_ROWS = 128,
#endif
    IFN_SMALL_WIDTH = IFN_SMALL_MODEL_HIDDEN,
#if defined(IFN_SMALL_EXTENDED_PROMPT) && defined(IFN_SMALL_LONG_PROMPT)
    IFN_SMALL_MAX_DEVICE_CONTEXT = 32768 + 1,
    IFN_SMALL_MAX_PROMPT = 32768,
#elif defined(IFN_SMALL_LONG_PROMPT)
    IFN_SMALL_MAX_DEVICE_CONTEXT = 8192 + 1,
    IFN_SMALL_MAX_PROMPT = 8192,
#else
    IFN_SMALL_MAX_DEVICE_CONTEXT = 4096,
    IFN_SMALL_MAX_PROMPT = 1024,
#endif
    IFN_SMALL_LAYERS = IFN_SMALL_MODEL_LAYERS,
    IFN_SMALL_BLOCK = IFN_SMALL_MODEL_BLOCK,
    IFN_SMALL_BLOCKS = IFN_SMALL_LAYERS / IFN_SMALL_BLOCK,
    IFN_SMALL_HALF = IFN_SMALL_LAYERS / 2
};

// Full wide tiles amortize projection launches. Preserve the 32-row
// profile's dispatch on the tail, including its sub-16 scalar fallback.
static inline size_t ifn_small_attention_chunk(size_t remaining) {
    if (remaining >= IFN_SMALL_ATTENTION_ROWS)
        return IFN_SMALL_ATTENTION_ROWS;
#ifdef IFN_SMALL_ATTENTION_TILE
    // A wide projection must keep the 128-row control's final score tiles.
    if (IFN_SMALL_ATTENTION_ROWS > 128 && remaining >= 128)
        return 128;
    if (remaining > 32)
        return 32;
#endif
    return remaining;
}

typedef struct {
    float hidden[IFN_SMALL_WIDTH];
    // Completed depth rows are normalized once. The live hidden row stays raw.
    float normalized_blocks[IFN_SMALL_BLOCKS][IFN_SMALL_WIDTH];
} ifn_small_frame;

/* Only the current activation and completed depth-residual rows are live. */
static inline size_t ifn_small_handoff_bytes(size_t completed_layers) {
    return sizeof(float) * IFN_SMALL_WIDTH * (1 + completed_layers / IFN_SMALL_BLOCK);
}

#endif
