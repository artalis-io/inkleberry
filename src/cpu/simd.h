/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_SIMD_H
#define IFN_CPU_SIMD_H
#include "weight_decode.h"
#include <stdbool.h>

typedef ifn_status (*ifn_cpu_bf16_dot_fn)(const uint8_t *, size_t, const float *, size_t, float *);
#define IFN_CPU_SCALAR_PROFILE "cpu-scalar-fp32-v1"
#define IFN_CPU_AVX2_PROFILE "cpu-avx2-fp32-v1"
#define IFN_CPU_NEON_PROFILE "cpu-neon-fp32-v1"

typedef struct {
    const char *name;
    ifn_cpu_bf16_dot_fn bf16;
    ifn_cpu_nvfp4_fn nvfp4;
} ifn_cpu_profile;

extern const ifn_cpu_profile ifn_cpu_scalar_profile;
const ifn_cpu_profile *ifn_cpu_profile_find(const void *name, size_t length);
bool ifn_cpu_avx2_available(void);
bool ifn_cpu_neon_available(void);
ifn_status ifn_cpu_bf16_dot_avx2(const uint8_t *, size_t, const float *, size_t, float *);
ifn_status ifn_cpu_bf16_dot_neon(const uint8_t *, size_t, const float *, size_t, float *);
ifn_status ifn_cpu_decode_nvfp4_avx2(const uint8_t *, uint8_t, float, float *);
ifn_status ifn_cpu_decode_nvfp4_neon(const uint8_t *, uint8_t, float, float *);
#endif
