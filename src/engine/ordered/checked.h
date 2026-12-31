/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CHECKED_ORDERED_H
#define IFN_CHECKED_ORDERED_H
#include <stddef.h>
#include "core/ordered/gdp_types.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private checked launch adapters. Borrow disjoint device spans and the
 * session stream. Zero indicates enqueue success only. */
int ifn_checked_bf16_project(const void *, size_t bytes, const float *, size_t cols, float *,
                             size_t rows, void *);
#ifdef IFN_GDP_CARRY_CONTROL
int ifn_checked_gdp_bank(const ifn_gdp_state *, size_t bytes, unsigned *invalid, void *);
#endif
int ifn_checked_gdp(const ifn_gdp_coefficients *, const ifn_gdp_input *, const ifn_gdp_state *,
                    ifn_gdp_state *, ifn_gdp_result *,
#ifdef IFN_FINITE_WRITE_CONTROL
                    unsigned *invalid,
#endif
#ifdef IFN_GDP_FUSE_CONTROL
                    float *capture,
#endif
                    void *);
#ifdef __cplusplus
}
#endif
#endif
