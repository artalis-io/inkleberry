/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_PATCH_H
#define IFN_ENGINE_VISION_PATCH_H
#include "device_backend.h"
#include "vision_model.h"
#include "cuda_abi.h"
#include "vision_block_layout.h"

/* Private first-stage owner, not a second inference session or public API.
 * Calls require exclusive access. Cancellation is a nonblocking borrowed poll.
 * No global GPU owner is acquired: the eventual decoder must invoke this under
 * its existing executor lock. Qualification clients own the device exclusively. */
typedef struct ifn_vision_patch_owner ifn_vision_patch_owner;

typedef enum { IFN_VISION_BF16 = 0, IFN_VISION_FP32 = 1 } ifn_vision_profile;

typedef struct {
    ifn_device_backend memory;
    int (*blas_create)(void **, void *);
    int (*blas_destroy)(void *);
    int32_t (*stage)(int32_t, const ifn_cuda_c_vision_patch *, void *, void *);
    /* Optional single-block probe; absent backends retain patch-only support. */
    int32_t (*block_stage)(int32_t, const ifn_cuda_c_vision_block *, void *, void *, int32_t,
                           int32_t, int32_t);
    int32_t (*projector_stage)(int32_t, const ifn_cuda_c_vision_projector *, void *, void *);
    ifn_vision_profile profile; /* Immutable arithmetic/storage contract; zero retains BF16. */
} ifn_vision_patch_backend;

enum { IFN_VISION_PACKED, IFN_VISION_PROJECTED, IFN_VISION_EMBEDDINGS, IFN_VISION_NORMALIZED };

/* create allocates host bookkeeping only; output is null on failure. */
ifn_status ifn_vision_patch_create(size_t max_tokens, int device, const ifn_options *,
                                   const ifn_vision_patch_backend *, ifn_vision_patch_owner **);
/* Explicit profile, fixed for the owner's lifetime; backend must match. */
ifn_status ifn_vision_patch_create_geometry(ifn_vision_geometry geometry, size_t tokens, int device,
                                            const ifn_options *options,
                                            const ifn_vision_patch_backend *b,
                                            ifn_vision_profile profile,
                                            ifn_vision_patch_owner **out);
ifn_status ifn_vision_patch_create_profile(size_t, int, const ifn_options *,
                                           const ifn_vision_patch_backend *, ifn_vision_profile,
                                           ifn_vision_patch_owner **);
ifn_vision_patch_backend ifn_vision_fp32_cuda_backend(void);
/* Copies only the six first-stage roles after validating all 422. Does not borrow
 * the mapping after return. Failed preparation retains the owner for destroy. */
ifn_status ifn_vision_patch_prepare(ifn_vision_patch_owner *, const ifn_safetensors *);
/* Synchronous execution with synchronization/cancellation between the four
 * operators. Input is canonical FP32 [rows*cols,40,40,3], borrowed until return. */
ifn_status ifn_vision_patch_run(ifn_vision_patch_owner *, size_t rows, size_t cols, const float *,
                                size_t count, bool (*cancel)(void *), void *);
/* Profile-typed snapshots of the last successful run only, exact byte counts required. */
ifn_status ifn_vision_patch_read(ifn_vision_patch_owner *, unsigned buffer, void *, size_t bytes);
/* Never frees pending work. Partial sync/free/BLAS/context cleanup retains the
 * handle and failed resources for explicit retry. No device reset. */
ifn_status ifn_vision_patch_destroy(ifn_vision_patch_owner **);
ifn_vision_patch_backend ifn_vision_patch_cuda_backend(void);
/* Optional layer-zero preparation shares this owner's stream/BLAS and retirement.
 * First block only, fixed pinned Mini geometry (theta=10000, exact GELU). */
ifn_status ifn_vision_block_prepare(ifn_vision_patch_owner *, const ifn_safetensors *,
                                    size_t query_rows);
/* Native path consumes the last successful patch normalization directly on GPU. */
ifn_status ifn_vision_block_run(ifn_vision_patch_owner *, bool (*cancel)(void *), void *);
/* Diagnostic host input, copied into owned staging before CUDA can borrow it. */
ifn_status ifn_vision_block_probe(ifn_vision_patch_owner *, size_t rows, size_t cols, const void *,
                                  size_t bytes, bool (*cancel)(void *), void *);
ifn_status ifn_vision_block_read(ifn_vision_patch_owner *, unsigned buffer, void *, size_t bytes);
ifn_status ifn_vision_block_frequencies(ifn_vision_patch_owner *, float out[16]);
#endif
