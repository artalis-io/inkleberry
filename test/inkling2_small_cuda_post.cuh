/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Borrowed for a single projection. Enqueue on the producer stream, which
// the caller drains before releasing scratch or the sequence stage lock.
using ifn_small_prompt_post = cudaError_t(void *sequence, int gpu, int layer, int position,
                                         const uint8_t *taps, int count, const float *source,
                                         float *output, cudaStream_t stream);
extern "C" ifn_small_prompt_post ifn_small_cuda_mlp_post;
