/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_FORWARD_H
#define IFN_NANO_FORWARD_H
#if defined(IFN_MX8_VECTOR_CONTROL) && !defined(__cplusplus)
#include <stdalign.h>
#endif
#ifdef IFN_ROUTE_FORK_CONTROL
#include "engine/ordered/branch.h"
#if !defined(IFN_MIX_PAIR_CONTROL) || !defined(IFN_MX4_INDEXED_CONTROL) ||                         \
    !defined(IFN_SPARSE_STATUS_CONTROL)
#error "Concurrent routing requires paired reads, resident indexed experts and atomic device status"
#endif
#endif
#include "attention_step.h"
#include "gdp_step.h"
#include "residual_step.h"
#include "route_step.h"

#ifdef IFN_BAND_HEAD_CONTROL
#if !defined(IFN_BAND_GDP_CONTROL) || !defined(IFN_NANO_RESIDENT_OUTPUT) ||                        \
    defined(IFN_MX8_HEAD_CONTROL)
#error "Band readout requires the resident BF16 band trial"
#endif
/* Pinned vocabulary has 103301 raw exceptions. Bound the allocation and
 * reject excess exceptions during preparation. */
enum {
    IFN_NANO_HEAD_GROUPS = 262144 * (3072 / 256),
    IFN_NANO_HEAD_WORDS = 96 * IFN_NANO_HEAD_GROUPS + 32 * 106496
};
#endif

/* Serial control profile. One session allocation, reusing matrix staging
 * across layers. This type describes device memory only. */
typedef struct {
#ifdef IFN_NANO_RESIDENT_OUTPUT
    /* Read-only after prepare. A multiple of the device allocation alignment. */
#ifdef IFN_BAND_HEAD_CONTROL
    unsigned output_index[IFN_NANO_HEAD_GROUPS], output_words[IFN_NANO_HEAD_WORDS];
#elif defined(IFN_MX8_HEAD_CONTROL)
#if !defined(IFN_NANO_VECTOR_TRIAL) || !defined(IFN_MX8_VECTOR_CONTROL)
#error "Calibrated head requires the vector qualification image"
#endif
    uint8_t output[262144][3072], output_scales[262144][3072 / 32];
#else
    uint16_t output[262144][3072];
#endif
#endif
#ifndef IFN_NANO_RESIDENT_GDP
    ifn_nano_gdp_matrices matrices;
#endif
    ifn_gdp_coefficients coefficients;
    ifn_gdp_input projected;
    ifn_gdp_result recurrent;
    ifn_nano_attention_scratch attention;
    ifn_nano_residual_scratch residual;
#ifdef IFN_MX8_VECTOR_CONTROL
    alignas(16) ifn_nano_scaled_scratch scaled;
#else
    ifn_nano_scaled_scratch scaled;
#endif
    ifn_nano_route_scratch experts;
    ifn_nano_dense_scratch dense;
    ifn_nano_device_rows rows, mixed;
#ifdef IFN_NANO_VECTOR_LAYOUT
    /* Move the existing status word ahead of the projection vectors to
     * align them without adding padding or moving the matrix bank. */
    unsigned invalid;
#endif
    float input[3072], update[3072], feed[3072], shortcut[3072], normalized[768], routed[3072];
#ifdef IFN_FIXED_REPLAY_CONTROL
    union {
        ifn_step_control control;
        float logits[262144];
    };
#else
    float logits[262144];
#endif
#ifndef IFN_NANO_VECTOR_LAYOUT
    unsigned invalid;
#endif
} ifn_nano_device_work;

#if defined(IFN_NANO_VECTOR_LAYOUT) || defined(IFN_NANO_VECTOR_TRIAL)
#if !defined(IFN_NANO_ALL_WEIGHTS) || !defined(IFN_BF16_OCTET_CONTROL)
#error "Aligned projection trial requires the full BF16 vector image"
#endif
_Static_assert(offsetof(ifn_nano_device_work, input) % 16 == 0 &&
                   offsetof(ifn_nano_device_work, shortcut) % 16 == 0 &&
                   offsetof(ifn_nano_device_work, normalized) % 16 == 0 &&
                   offsetof(ifn_nano_device_work, recurrent.output) % 16 == 0,
               "unaligned projection input");
_Static_assert(sizeof(ifn_nano_device_work) % 16 == 0 && sizeof(ifn_nano_gdp_matrices) % 16 == 0 &&
                   IFN_NANO_FEED_BYTES % 16 == 0 && sizeof(ifn_nano_route_source) % 16 == 0,
               "unaligned projection bank");
#endif

#ifdef IFN_NANO_RESIDENT_GDP
/* Append the immutable bank to the same allocation. Keep the C record
 * below the object-size limit of compilers with 32-bit field offsets. */
#define IFN_NANO_GDP_SLOTS 32u
_Static_assert((SIZE_MAX - sizeof(ifn_nano_device_work)) / sizeof(ifn_nano_gdp_matrices) >=
                   IFN_NANO_GDP_SLOTS,
               "resident GDP needs a 64-bit device address space");
_Static_assert(sizeof(ifn_nano_device_work) % _Alignof(ifn_nano_gdp_matrices) == 0,
               "unaligned matrix bank");

static inline ifn_nano_gdp_matrices *ifn_nano_gdp_bank(ifn_nano_device_work *work) {
    return (ifn_nano_gdp_matrices *)(void *)(work + 1);
}
#endif

#ifdef IFN_NANO_ALL_WEIGHTS
#ifndef IFN_NANO_RESIDENT_ROUTE
#error "Full residency requires all earlier banks"
#endif
/* Final device span in the workspace. Indexed by mixer ordinal for
 * attention and recurrence, original sublayer ID for residuals. */
typedef struct {
    uint16_t embedding[262144][3072];
    ifn_gdp_coefficients coefficients[32];
    ifn_nano_attention_source sparse[8];
    ifn_nano_residual_scratch attention[72], feed[72], shortcut[72], readout;
#ifdef IFN_MX8_WRITE_CONTROL
    float feed_factors[72][6];
#endif
#ifdef IFN_MX8_ATTENTION_WRITE_CONTROL
    float sparse_factors[8][6];
#ifdef IFN_PREPARED_READ_CONTROL
    float gdp_factors[32][6];
#endif
#endif
} ifn_nano_constants;

#ifdef IFN_NANO_VECTOR_TRIAL
_Static_assert(offsetof(ifn_nano_device_work, experts.latent) % 16 == 0 &&
                   offsetof(ifn_nano_device_work, experts.grouped) % 16 == 0 &&
                   offsetof(ifn_nano_route_source, experts) % 16 == 0 &&
                   sizeof(ifn_nano_expert_weights) % 16 == 0 &&
                   offsetof(ifn_nano_expert_weights, w2) % 16 == 0,
               "unaligned grouped MXFP4 vectors");
#endif
#ifdef IFN_MX8_VECTOR_CONTROL
_Static_assert(offsetof(ifn_nano_device_work, scaled.input) % 16 == 0 &&
                   sizeof(ifn_nano_device_work) % 16 == 0 &&
                   offsetof(ifn_nano_constants, sparse) % 16 == 0 &&
                   sizeof(ifn_nano_attention_source) % 16 == 0,
               "unaligned MXFP8 vectors or bank");
#endif

ifn_status ifn_nano_prepare_constants(ifn_nano_device_history *, const ifn_nano_text *,
                                      ifn_nano_device_work *, unsigned *);
#endif

static inline size_t ifn_nano_work_bytes(void) {
    size_t bytes = sizeof(ifn_nano_device_work);
#ifdef IFN_NANO_RESIDENT_GDP
    bytes += IFN_NANO_GDP_SLOTS * sizeof(ifn_nano_gdp_matrices);
#endif
#ifdef IFN_NANO_RESIDENT_FEED
    _Static_assert(SIZE_MAX > UINT32_MAX, "resident feed bank requires 64-bit addressing");
    bytes += IFN_NANO_FEED_BYTES;
#endif
#ifdef IFN_NANO_RESIDENT_ROUTE
    _Static_assert(IFN_NANO_ROUTE_BYTES == UINT64_C(48268150784), "unexpected expert layout");
    bytes += IFN_NANO_ROUTE_BYTES;
#endif
#ifdef IFN_NANO_ALL_WEIGHTS
    bytes += sizeof(ifn_nano_constants);
#endif
    return bytes;
}

#ifdef IFN_NANO_ALL_WEIGHTS
static inline ifn_nano_constants *ifn_nano_constants_at(ifn_nano_device_work *work) {
    _Static_assert((sizeof(ifn_nano_device_work) +
                    IFN_NANO_GDP_SLOTS * sizeof(ifn_nano_gdp_matrices) + IFN_NANO_FEED_BYTES +
                    IFN_NANO_ROUTE_BYTES) %
                           _Alignof(ifn_nano_constants) ==
                       0,
                   "unaligned device constants");
    size_t offset = ifn_nano_work_bytes() - sizeof(ifn_nano_constants);
    return (ifn_nano_constants *)(void *)((uint8_t *)work + offset);
}
#endif

/* Host-side status destinations must outlive completion on the stream. */
typedef struct {
#ifdef IFN_NANO_RESIDENT_FEED
    ifn_nano_feed_bank feed;
#ifdef IFN_NANO_RESIDENT_ROUTE
    ifn_nano_route_bank routes;
#endif
#endif
#ifdef IFN_ROUTE_FORK_CONTROL
    ifn_ordered_branch route_branch;
#endif
    ifn_nano_attention_status attention;
    ifn_route_work route;
    unsigned invalid;
} ifn_nano_device_status;

/* Advance the active mixer into unpublished session history. The caller
 * supplies the mixer index within its kind. No token publication here. */
ifn_status ifn_nano_device_block(ifn_nano_device_history *, const ifn_nano_checkpoint *,
                                 const ifn_nano_block *, size_t mixer, ifn_nano_device_work *,
                                 ifn_nano_device_status *, bool (*cancel)(void *), void *);
#endif
