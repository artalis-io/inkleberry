/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Exercise the full image's device budget without allocating GPU memory. */
#define IFN_NANO_RESIDENT_OUTPUT
#define IFN_NANO_RESIDENT_GDP
#define IFN_NANO_RESIDENT_FEED
#define IFN_NANO_RESIDENT_ROUTE
#define IFN_NANO_ALL_WEIGHTS
#include "engine/nemochonk/forward.h"

#ifdef IFN_NANO_VECTOR_LAYOUT
/* A vector load needs both the first row and every subsequent row aligned. */
#define IFN_NANO_CHECK_MATRIX(type, field)                                                         \
    _Static_assert(offsetof(type, field) % 16 == 0 && sizeof(((type *)0)->field[0]) % 16 == 0,     \
                   "unaligned BF16 rows in " #type "." #field)
IFN_NANO_CHECK_MATRIX(ifn_nano_device_work, output);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, q);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, k);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, v);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, gate);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, decay);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, beta);
IFN_NANO_CHECK_MATRIX(ifn_nano_gdp_matrices, out);
IFN_NANO_CHECK_MATRIX(ifn_nano_route_source, gate);
IFN_NANO_CHECK_MATRIX(ifn_nano_route_source, down);
IFN_NANO_CHECK_MATRIX(ifn_nano_route_source, up);
IFN_NANO_CHECK_MATRIX(ifn_nano_attention_source, ik);
IFN_NANO_CHECK_MATRIX(ifn_nano_attention_source, coeff);
IFN_NANO_CHECK_MATRIX(ifn_nano_constants, sparse);
#undef IFN_NANO_CHECK_MATRIX
_Static_assert(sizeof(ifn_nano_device_work) == 1742270608u,
               "aligned trial changed workspace budget");
#endif

int main(void) {
    /* Independent byte ledger from the admitted shapes. The resident
     * scratch record already includes the vocabulary projection. */
    const uint64_t gdp = UINT64_C(3944742912);
    const uint64_t feeds = UINT64_C(1038090240);
    const uint64_t routes = UINT64_C(48268150784);
    const uint64_t embeddings = UINT64_C(262144) * 3072 * 2;
    const uint64_t attention = UINT64_C(226492416) / 32 * 33 + 6590464;
    const uint64_t coefficients = UINT64_C(32) * (16896 * 4 + 24 + 24 + 1536) * 4;
    const uint64_t connections = (3 * 72 + 1) * (3072 + 9) * 2;
    const uint64_t tail = embeddings + attention + coefficients + connections;
    const uint64_t aligned = (tail + 3) / 4 * 4;
    size_t work = ifn_nano_work_bytes();
    if (sizeof(ifn_nano_constants) != aligned ||
        work != sizeof(ifn_nano_device_work) + gdp + feeds + routes + aligned)
        return 1;
    ifn_nano_history_plan plan;
    if (ifn_nano_plan_history(99, SIZE_MAX - work, &plan))
        return 1;
    size_t limit = work + plan.bytes;
    if (ifn_nano_plan_history(99, limit - work - 1, &plan) != IFN_LIMIT ||
        ifn_nano_plan_history(99, limit - work, &plan) || plan.bytes + work != limit ||
        ifn_nano_plan_history(100, limit - work, &plan) != IFN_LIMIT)
        return 1;
    return 0;
}
