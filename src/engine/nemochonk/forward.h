/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_FORWARD_H
#define IFN_NANO_FORWARD_H
#include "attention_step.h"
#include "gdp_step.h"
#include "residual_step.h"
#include "route_step.h"

/* Serial control profile. One session allocation, reusing matrix staging
 * across layers. This type describes device memory only. */
typedef struct {
#ifdef IFN_NANO_RESIDENT_OUTPUT
    /* Read-only after prepare. A multiple of the device allocation alignment. */
    uint16_t output[262144][3072];
#endif
#ifndef IFN_NANO_RESIDENT_GDP
    ifn_nano_gdp_matrices matrices;
#endif
    ifn_gdp_coefficients coefficients;
    ifn_gdp_input projected;
    ifn_gdp_result recurrent;
    ifn_nano_attention_scratch attention;
    ifn_nano_residual_scratch residual;
    ifn_nano_scaled_scratch scaled;
    ifn_nano_route_scratch experts;
    ifn_nano_dense_scratch dense;
    ifn_nano_device_rows rows, mixed;
    float input[3072], update[3072], feed[3072], shortcut[3072], normalized[768], routed[3072];
    float logits[262144];
    unsigned invalid;
} ifn_nano_device_work;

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

static inline size_t ifn_nano_work_bytes(void) {
#ifdef IFN_NANO_RESIDENT_GDP
    size_t bytes =
        sizeof(ifn_nano_device_work) + IFN_NANO_GDP_SLOTS * sizeof(ifn_nano_gdp_matrices);
#ifdef IFN_NANO_RESIDENT_FEED
    _Static_assert(SIZE_MAX > UINT32_MAX, "resident feed bank requires 64-bit addressing");
    bytes += IFN_NANO_FEED_BYTES;
#ifdef IFN_NANO_RESIDENT_ROUTE
    _Static_assert(IFN_NANO_ROUTE_BYTES == UINT64_C(48268150784), "unexpected expert layout");
    bytes += IFN_NANO_ROUTE_BYTES;
#endif
#endif
    return bytes;
#else
    return sizeof(ifn_nano_device_work);
#endif
}

/* Host-side status destinations must outlive completion on the stream. */
typedef struct {
#ifdef IFN_NANO_RESIDENT_FEED
    ifn_nano_feed_bank feed;
#ifdef IFN_NANO_RESIDENT_ROUTE
    ifn_nano_route_bank routes;
#endif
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
