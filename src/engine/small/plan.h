/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_PLAN_H
#define IFN_SMALL_PLAN_H
#include "ifn_core.h"
#include <stdbool.h>

/* Internal Small profile: one owner, one or two FP32 histories, 24 layers per device.
 * All quantities are bytes unless named otherwise. */
typedef struct {
    size_t nvfp4_slots, mxfp8_slots;
    size_t fixed, workspace, vendor_reserve;
} ifn_small_device_requirements;

typedef struct {
    size_t context, host_fixed, host_cache, pinned_staging;
    ifn_small_device_requirements device[2];
} ifn_small_requirements;

typedef struct {
    size_t host, pinned, device[2];
} ifn_small_limits;

typedef struct {
    size_t context, lanes, staging_slot;
    /* Per-device private bytes for one history. Shared pools are charged once. */
    size_t kv, convolution, attention_scratch;
    size_t slots[2][2], stride[2]; /* GPU, then NVFP4 / MXFP8 */
    size_t expert_bytes[2], full_host_cache;
    ifn_small_limits peak;
} ifn_small_plan;

/* One serialized owner. Never publish a partial plan. */
ifn_status ifn_small_plan_build(const ifn_small_requirements *, const ifn_small_limits *,
                                ifn_small_plan *);

ifn_status ifn_small_plan_striped(const ifn_small_requirements *, size_t lanes, size_t staging_slot,
                                  const ifn_small_limits *, ifn_small_plan *);

/* Only the two compiled persistent layouts have qualified scratch budgets. */
enum {
    IFN_SMALL_PILOT_PROMPT_LIMIT = 8192,
    IFN_SMALL_WIDE_PROMPT_LIMIT = 21800,
    IFN_SMALL_DECODE_LIMIT = 512
};

ifn_status ifn_small_plan_persistent(size_t prompt, size_t lanes, bool pinned, ifn_small_plan *);

/* Recheck a previously admitted plan against a fresh capacity snapshot. */
ifn_status ifn_small_plan_check(const ifn_small_plan *, const ifn_small_limits *);

/* Reservation tickets are accounting only. A successful claim must have an
 * infallible matching release. No CUDA allocation occurs under this contract. */
enum { IFN_SMALL_HOST, IFN_SMALL_PINNED, IFN_SMALL_GPU0, IFN_SMALL_GPU1, IFN_SMALL_RESOURCES };

typedef struct {
    void *context;
    ifn_status (*claim)(void *, unsigned, size_t);
    void (*release)(void *, unsigned, size_t);
} ifn_small_budget;

typedef struct {
    ifn_small_budget budget;
    size_t charge[IFN_SMALL_RESOURCES];
    unsigned held;
} ifn_small_reservation;

ifn_status ifn_small_reserve(const ifn_small_plan *, const ifn_small_budget *,
                             ifn_small_reservation *);
void ifn_small_unreserve(ifn_small_reservation *);
#endif
