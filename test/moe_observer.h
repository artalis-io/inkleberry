/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Read-only research observer. Routing synchronization is never in timing builds. */
#ifndef IFN_TEST_MOE_OBSERVER_H
#define IFN_TEST_MOE_OBSERVER_H
#include <cuda_profiler_api.h>
static const unsigned ifn_moe_starts[] = {16, 1024, 2048, 4096};
static bool ifn_moe_collecting;
static unsigned ifn_moe_lane, ifn_moe_mask;

static int ifn_moe_window(unsigned step) {
    for (unsigned i = 0; i < 4; i++)
        if (step >= ifn_moe_starts[i] && step < ifn_moe_starts[i] + 8)
            return (int)i;
    return -1;
}
#ifdef IFN_MOE_ROUTING
static uint64_t ifn_moe_seen[4];
static int32_t ifn_moe_ids[4][IFN_INKLING_VISITS][8];
static bool ifn_moe_failed;

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    (void)data;
    (void)width;
    if (!ifn_moe_collecting || strcmp(stage, "router_weights"))
        return;
    if (batch != 1 || visit >= IFN_INKLING_VISITS || ifn_moe_lane >= 4 ||
        !(ifn_moe_mask & (1u << ifn_moe_lane)) ||
        (ifn_moe_seen[ifn_moe_lane] & (UINT64_C(1) << visit))) {
        ifn_moe_failed = true;
        return;
    }
    if (ifn_cuda_stream_sync(s->stream) ||
        ifn_cuda_memcpy_d2h(ifn_moe_ids[ifn_moe_lane][visit], s->route_ids, 8 * 4)) {
        ifn_moe_failed = true;
        return;
    }
    ifn_moe_seen[ifn_moe_lane] |= UINT64_C(1) << visit;
}

static int ifn_moe_routes(unsigned step) {
    const uint64_t all = (UINT64_C(1) << IFN_INKLING_VISITS) - 1;
    if (ifn_moe_failed)
        return 1;
    for (unsigned i = 0; i < 4; i++)
        if (ifn_moe_seen[i] != ((ifn_moe_mask & (1u << i)) ? all : 0))
            return 1;
    printf("{\"kind\":\"moe_occupancy\",\"step\":%u,\"active_mask\":%u,\"visits\":[", step,
           ifn_moe_mask);
    for (unsigned v = 0; v < IFN_INKLING_VISITS; v++) {
        unsigned occupancy[IFN_INKLING_EXPERTS] = {0}, histogram[5] = {0};
        for (unsigned i = 0; i < 4; i++) {
            if (!(ifn_moe_mask & (1u << i)))
                continue;
            for (unsigned j = 0; j < 8; j++) {
                int32_t expert = ifn_moe_ids[i][v][j];
                if (expert < 0 || expert >= IFN_INKLING_EXPERTS)
                    return 1;
                for (unsigned k = 0; k < j; k++)
                    if (expert == ifn_moe_ids[i][v][k])
                        return 1;
                occupancy[expert]++;
            }
        }
        for (unsigned e = 0; e < IFN_INKLING_EXPERTS; e++)
            histogram[occupancy[e]]++;
        printf("%s[%u,%u,%u,%u,%u]", v ? "," : "", histogram[0], histogram[1], histogram[2],
               histogram[3], histogram[4]);
    }
    printf("]}\n");
    return 0;
}
#endif
static int ifn_moe_begin(unsigned step, bool eligible, unsigned mask) {
    ifn_moe_collecting = eligible && ifn_moe_window(step) >= 0;
    ifn_moe_mask = mask;
#ifdef IFN_MOE_ROUTING
    memset(ifn_moe_seen, 0, sizeof ifn_moe_seen);
#else
    if (ifn_moe_collecting && step == ifn_moe_starts[ifn_moe_window(step)]) {
        if (cudaProfilerStart() != cudaSuccess)
            return 1;
    }
#endif
    return 0;
}

static int ifn_moe_end(unsigned step) {
    int failed = 0;
    if (ifn_moe_collecting) {
#ifdef IFN_MOE_ROUTING
        failed = ifn_moe_routes(step);
#else
        if (step == ifn_moe_starts[ifn_moe_window(step)] + 7) {
            failed = cudaProfilerStop() != cudaSuccess;
            printf("{\"kind\":\"moe_capture\",\"start_step\":%u,\"steps\":8,\"active_mask\":%u}\n",
                   step - 7, ifn_moe_mask);
        }
#endif
    }
    ifn_moe_collecting = false;
    return failed;
}
#endif
