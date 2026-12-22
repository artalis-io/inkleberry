/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_STATE_H
#define IFN_SMALL_STATE_H
#include "geometry.h"
#include "../../core/state_layout.h"

/* Each stage visits half the layers once. The long-prompt build reserves
 * full-context FP32 KV even for local layers. Six convolution slots include
 * the three possible rejected target inputs. Scratch is private per lane. */
enum { IFN_SMALL_STAGE_LAYERS = IFN_SMALL_MODEL_LAYERS / 2 };

typedef struct {
    size_t kv, convolution, scratch;
} ifn_small_state_bytes;

static inline bool ifn_small_plan_state(size_t context, ifn_small_state_bytes *out) {
    const size_t row =
        2 * IFN_SMALL_MODEL_HIDDEN +
        IFN_SMALL_MODEL_HEADS * (3 * IFN_SMALL_MODEL_HEAD + IFN_SMALL_MODEL_REL + 1) +
        IFN_SMALL_MODEL_KV + 32;
    ifn_state_layout history = {1, SIZE_MAX, 0, 0}, workspace = {1, SIZE_MAX, 0, 0};
    ifn_state_region kv, convolution, tile, scores;
    if (!ifn_state_append(&history, context,
                          2 * IFN_SMALL_STAGE_LAYERS * IFN_SMALL_MODEL_KV * sizeof(float), &kv) ||
        !ifn_state_append(&history, 2 * 6 * IFN_SMALL_STAGE_LAYERS,
                          (IFN_SMALL_MODEL_KV + IFN_SMALL_MODEL_HIDDEN) * sizeof(float),
                          &convolution) ||
        !ifn_state_append(&workspace, 512, row * sizeof(float), &tile) ||
        !ifn_state_append(&workspace, context,
                          IFN_SMALL_MODEL_HEAD * IFN_SMALL_MODEL_HEADS * sizeof(float), &scores))
        return false;
    *out = (ifn_small_state_bytes){kv.bytes, convolution.bytes, workspace.bytes};
    return true;
}
#endif
