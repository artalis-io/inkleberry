/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TEST_BATCH2_TOKEN_CLOCK_H
#define IFN_TEST_BATCH2_TOKEN_CLOCK_H

static int ifn_batch2_task_clock(void *context, int32_t token) {
    (void)token;
    ifn_batch2_lane *lane = context;
    if (lane->time_count == IFN_BATCH2_OUTPUT)
        return 0;
    lane->token_times[lane->time_count++] = ifn_host_now_ns();
    return 1;
}

#endif
