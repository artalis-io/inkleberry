/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_PATCH_H
#define IFN_ENGINE_VISION_PATCH_H
#include "weights_internal.h"
#include "vision_model.h"
#include "cuda_abi.h"

/* Private first-stage owner, not a second inference session or public API.
 * Calls require exclusive access. Cancellation is a nonblocking borrowed poll.
 * No global GPU owner is acquired: the eventual decoder must invoke this under
 * its existing executor lock. Qualification clients own the device exclusively. */
typedef struct ifn_vision_patch_owner ifn_vision_patch_owner;

typedef struct {
    ifn_weight_backend memory;
    int (*blas_create)(void **, void *);
    int (*blas_destroy)(void *);
    int32_t (*stage)(int32_t, const ifn_cuda_c_vision_patch *, void *, void *);
} ifn_vision_patch_backend;

enum { IFN_VISION_PACKED, IFN_VISION_PROJECTED, IFN_VISION_EMBEDDINGS, IFN_VISION_NORMALIZED };

/* create allocates host bookkeeping only; output is null on failure. */
ifn_status ifn_vision_patch_create(size_t max_tokens, int device, const ifn_options *,
                                   const ifn_vision_patch_backend *, ifn_vision_patch_owner **);
/* Copies only the six first-stage roles after validating all 422. Does not borrow
 * the mapping after return. Failed preparation retains the owner for destroy. */
ifn_status ifn_vision_patch_prepare(ifn_vision_patch_owner *, const ifn_safetensors *);
/* Synchronous execution with synchronization/cancellation between the four
 * operators. Input is canonical FP32 [rows*cols,40,40,3], borrowed until return. */
ifn_status ifn_vision_patch_run(ifn_vision_patch_owner *, size_t rows, size_t cols, const float *,
                                size_t count, bool (*cancel)(void *), void *);
/* BF16 snapshots of the last successful run only, exact byte counts required. */
ifn_status ifn_vision_patch_read(ifn_vision_patch_owner *, unsigned buffer, void *, size_t bytes);
/* Never frees pending work. Partial sync/free/BLAS/context cleanup retains the
 * handle and failed resources for explicit retry. No device reset. */
ifn_status ifn_vision_patch_destroy(ifn_vision_patch_owner **);
ifn_vision_patch_backend ifn_vision_patch_cuda_backend(void);
#endif
