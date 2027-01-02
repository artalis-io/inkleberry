/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_DEVICE_SESSION_H
#define IFN_NANO_DEVICE_SESSION_H
#include "request.h"
#include "engine/device_backend.h"

/* The qualification image fixes both arithmetic and history layout at
 * link time. Never describe a diagnostic session as the ordered image. */
#if defined(IFN_GDP_CARRY_CONTROL) != defined(IFN_ROUTE_WEIGHT_CONTROL)
#error "Incomplete Nano device session arithmetic profile"
#endif
#if defined(IFN_NANO_RESIDENT_OUTPUT) && defined(IFN_GDP_CARRY_CONTROL)
#error "Output residency is qualified separately on ordered arithmetic only"
#elif defined(IFN_MX4_WARP_CONTROL) && !defined(IFN_NANO_RESIDENT_OUTPUT)
#error "Warp trial requires the resident output control"
#elif defined(IFN_NANO_RESIDENT_FEED)
#if !defined(IFN_NANO_RESIDENT_GDP) || !defined(IFN_MX4_WARP_CONTROL) ||                           \
    defined(IFN_MX4_SUBGROUP_CONTROL)
#error "Feed residency requires the ordered GDP bank control"
#endif
#ifdef IFN_NANO_ALL_WEIGHTS
#ifdef IFN_NANO_VECTOR_TRIAL
#if !defined(IFN_MX8_VECTOR_CONTROL) || !defined(IFN_MX4_VECTOR_BATCH) ||                          \
    !defined(IFN_MX4_GROUP_CONTROL)
#error "Incomplete vector diagnostic"
#endif
#ifdef IFN_TREE_RMS_CONTROL
#if !defined(IFN_FIXED_REPLAY_CONTROL) || defined(IFN_MX8_HEAD_CONTROL) ||                         \
    defined(IFN_MX8_GDP_CONTROL)
#error "B1 requires the frozen Track A weight and replay profile"
#endif
#ifdef IFN_TREE_ATTENTION_CONTROL
#define IFN_NANO_DEVICE_PROFILE "nano-device-tree-attention-trial-v1"
#else
#define IFN_NANO_DEVICE_PROFILE "nano-device-tree-rms-trial-v1"
#endif
#elif defined(IFN_MX8_GDP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-vector-mx8-gdp-trial-v1"
#elif defined(IFN_MX8_HEAD_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-vector-mx8-head-trial-v1"
#else
#define IFN_NANO_DEVICE_PROFILE "nano-device-vector-trial-v1"
#endif
#elif defined(IFN_MX8_VECTOR_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-mx8-vector-v1"
#elif defined(IFN_MX4_VECTOR_BATCH)
#ifndef IFN_MX4_GROUP_CONTROL
#error "Vector batch requires grouped resident projections"
#endif
#define IFN_NANO_DEVICE_PROFILE "nano-device-mx4-vector-batch-v1"
#elif defined(IFN_RMS_WARP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-rms-v1"
#elif defined(IFN_MX4_GROUP_CONTROL) && defined(IFN_SPARSE_HEAD_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-head-v1"
#elif defined(IFN_MX4_GROUP_CONTROL) && defined(IFN_INDEX_BITONIC_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-index-v1"
#elif defined(IFN_MX4_GROUP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-grouped-v1"
#elif defined(IFN_NANO_VECTOR_LAYOUT)
#define IFN_NANO_DEVICE_PROFILE "nano-device-bf16-aligned-v1"
#elif defined(IFN_BF16_OCTET_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-bf16-octet-v1"
#elif defined(IFN_ROUTE_PARALLEL_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-parallel-v1"
#elif defined(IFN_BF16_WARP_CONTROL) && defined(IFN_MX8_WARP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-warp16-v1"
#elif defined(IFN_MX8_WARP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-warp8-v1"
#else
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-resident-v1"
#endif
#elif defined(IFN_NANO_RESIDENT_ROUTE)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-route-v1"
#else
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-feed-v1"
#endif
#elif defined(IFN_MX4_SUBGROUP_CONTROL)
#if !defined(IFN_NANO_RESIDENT_GDP) || !defined(IFN_NANO_RESIDENT_OUTPUT) ||                       \
    defined(IFN_MX4_WARP_CONTROL)
#error "Subgroup image requires both resident banks and a distinct expert object"
#endif
#define IFN_NANO_DEVICE_PROFILE "nano-device-subgroup-mx4-v1"
#elif defined(IFN_NANO_RESIDENT_GDP) && !defined(IFN_MX4_WARP_CONTROL)
#error "GDP residency trial requires the warp control"
#elif defined(IFN_NANO_RESIDENT_GDP)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-output-warp-gdp-v1"
#elif defined(IFN_MX4_WARP_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-output-warp-v1"
#elif defined(IFN_NANO_RESIDENT_OUTPUT)
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-output-v1"
#elif defined(IFN_GDP_CARRY_CONTROL)
#define IFN_NANO_DEVICE_PROFILE "nano-device-carry-weight-v1"
#else
#define IFN_NANO_DEVICE_PROFILE "nano-device-ordered-v1"
#endif

/* Private session extension for the qualification provider only.
 * Copy the backend table. Borrow its context and stream through close. */
#define IFN_NANO_EXT_DEVICE UINT64_C(0x4e444556)

typedef struct {
    ifn_infer_in hdr;
    ifn_device_backend backend;
    void *stream;
    int32_t (*fill)(void *, int32_t, size_t, void *);
} ifn_nano_device_binding_v1;

/* Exclusive qualification session. Caller holds the active device scope
 * on one execution thread. Borrow stream and backend context through the
 * last close retry. One session per model while the device is attached. */
ifn_status ifn_nano_device_session_open(ifn_infer_model *, uint64_t host_limit, size_t device_limit,
                                        const ifn_device_backend *, void *stream,
                                        int32_t (*fill)(void *, int32_t, size_t, void *),
                                        ifn_infer_session **);
ifn_status ifn_nano_device_session_configure(ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                             const ifn_device_backend *, void *stream,
                                             int32_t (*fill)(void *, int32_t, size_t, void *),
                                             ifn_infer_session **);
#endif
