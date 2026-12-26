/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_ENCODER_H
#define IFN_ENGINE_VISION_ENCODER_H
#include "engine_vision_patch.h"
/* Private, single-image encoder. Same exclusive owner/retirement contract.
 * prepare copies all 422 original BF16 tensors; mapping is not retained.
 * No public provider feature, decoder hook, codecs, HTTP or scheduler policy. */
ifn_status ifn_vision_encoder_prepare(ifn_vision_patch_owner *, const ifn_safetensors *,
                                      size_t query_rows);
/* Diagnostic trace only: borrowed profile-typed host span, valid until callback returns.
 * Callback must return promptly and must not reenter the owner. Non-OK aborts
 * publication. Boundaries: 0 pre-norm; 1..23 block outputs; 24 merged patch view;
 * 25 projection-in; 26 GELU; 27 final features. Runs with no trace do no D2H. */
typedef ifn_status (*ifn_vision_encoder_trace)(void *, unsigned, const void *, size_t);
ifn_status ifn_vision_encoder_run(ifn_vision_patch_owner *, size_t rows, size_t cols, const float *,
                                  size_t count, bool (*cancel)(void *), void *,
                                  ifn_vision_encoder_trace, void *);
/* Exact N*output_width*(profile element bytes); only a complete successful encoder run is readable.
 */
ifn_status ifn_vision_encoder_read(ifn_vision_patch_owner *, void *, size_t bytes);
#endif
