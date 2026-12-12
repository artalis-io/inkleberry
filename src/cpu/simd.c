/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "simd.h"
#include "weights.h"
#include <string.h>

#if defined(IFN_CPU_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(IFN_CPU_HAVE_NEON) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

bool ifn_cpu_avx2_available(void) {
#if defined(IFN_CPU_HAVE_AVX2) && defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7)
        return false;
    __cpuidex(registers, 1, 0);
    const int avx_state = (1 << 27) | (1 << 28);
    if ((registers[2] & avx_state) != avx_state || (_xgetbv(0) & 6u) != 6u)
        return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(IFN_CPU_HAVE_AVX2) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") != 0;
#else
    return false;
#endif
}

bool ifn_cpu_neon_available(void) {
#if defined(IFN_CPU_HAVE_NEON) && defined(__aarch64__) && !defined(__AARCH64EB__)
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#elif defined(__APPLE__)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

const ifn_cpu_profile ifn_cpu_scalar_profile = {IFN_CPU_SCALAR_PROFILE, ifn_cpu_bf16_dot,
                                                ifn_cpu_decode_nvfp4};

const ifn_cpu_profile *ifn_cpu_profile_find(const void *name, size_t length) {
    if (!name)
        return NULL;
    if (length == sizeof IFN_CPU_SCALAR_PROFILE - 1 &&
        memcmp(name, IFN_CPU_SCALAR_PROFILE, length) == 0)
        return &ifn_cpu_scalar_profile;
#ifdef IFN_CPU_HAVE_AVX2
    static const ifn_cpu_profile avx2 = {IFN_CPU_AVX2_PROFILE, ifn_cpu_bf16_dot_avx2,
                                         ifn_cpu_decode_nvfp4_avx2};
    if (length == sizeof IFN_CPU_AVX2_PROFILE - 1 &&
        memcmp(name, IFN_CPU_AVX2_PROFILE, length) == 0 && ifn_cpu_avx2_available())
        return &avx2;
#endif
#ifdef IFN_CPU_HAVE_NEON
    static const ifn_cpu_profile neon = {IFN_CPU_NEON_PROFILE, ifn_cpu_bf16_dot_neon,
                                         ifn_cpu_decode_nvfp4_neon};
    if (length == sizeof IFN_CPU_NEON_PROFILE - 1 &&
        memcmp(name, IFN_CPU_NEON_PROFILE, length) == 0 && ifn_cpu_neon_available())
        return &neon;
#endif
    return NULL;
}
