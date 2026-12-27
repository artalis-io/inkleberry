/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_EXPERTS_H
#define IFN_ORDERED_EXPERTS_H
#include "core/ordered/route_types.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans and stream. Check route.invalid after sync. */
int ifn_checked_bf16_logits(const void *, size_t, const float *, size_t, float *, size_t, void *);
int ifn_checked_sigmoid_route(const float *, const float *, unsigned, unsigned, float,
                              ifn_route_work *, void *);
int ifn_checked_mxfp4(const uint8_t *, size_t, const uint8_t *, size_t, const float *, size_t,
                      float *, size_t, void *);
int ifn_checked_capped_square(float *, unsigned, float, void *);
int ifn_checked_weighted_sum(float *, const float *, float *, unsigned, unsigned, void *);
#ifdef __cplusplus
}
#endif
#endif
