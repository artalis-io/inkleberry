/* SPDX-License-Identifier: Apache-2.0 */
/* Time only admission through the first prediction. Prefixes always start
 * at zero. Packed and contiguous contexts have different causal semantics. */
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

static void ifn_mark_stage(bool enter) {
    if (enter)
        nvtxRangePushA("stage");
    else
        nvtxRangePop();
}

static int ifn_measure_prompt(ifn_small_cohort *c, ifn_case *a, ifn_case *b, bool record,
                              const char *label, bool trace) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_case *row[] = {a, b};
    ifn_small_ticket tickets[2];
    uint64_t before[2] = {w->stripe[0].bytes, w->stripe[1].bytes};
    w->stripe[0].packing = w->stripe[1].packing = 0;
    w->stage_event = trace ? ifn_mark_stage : NULL;
    if (trace)
        nvtxRangePushA(label);
    double start = ifn_now();
    int bad = b ? ifn_pack_admit(c, row, tickets)
                : ifn_small_admit(c, 0, a->ids, a->length, 1, tickets) != IFN_OK;
    double elapsed = ifn_now() - start;
    if (trace)
        nvtxRangePop();
    w->stage_event = NULL;
    if (bad)
        return 1;
    if (w->stripe[0].pinned)
        printf("packing_s=%.9f,%.9f pinned_budget=%zu\n", w->stripe[0].packing,
               w->stripe[1].packing, w->plan.peak.pinned);
    printf("arm=%s rows=%d seconds=%.9f gpu0=%llu gpu1=%llu", label,
           a->length + (b ? b->length : 0), elapsed,
           (unsigned long long)(w->stripe[0].bytes - before[0]),
           (unsigned long long)(w->stripe[1].bytes - before[1]));
    for (int i = 0; i < (b ? 2 : 1); ++i) {
        const float *scores = b ? p->scores + i * IFN_SMALL_VOCAB : w->logits;
        if (ifn_compare(row[i], 0, scores, record) || c->lanes[i].token != row[i]->tokens[0] ||
            ifn_small_detach(c, tickets[i], false))
            return 1;
        printf(" token%d=%d hash%d=", i, row[i]->tokens[0], i);
        for (int j = 0; j < 32; ++j)
            printf("%02x", row[i]->hash[0][j]);
    }
    puts("");
    return 0;
}

static int ifn_parity(ifn_small_cohort *c, ifn_case *cases, bool trace) {
    ifn_pair *p = c->owner;
    p->scan = true;
    for (int i = 0; i < 7; ++i) {
        cases[i].length = IFN_P1_PROMPT;
        cases[i].count = 1;
        if (!trace && ifn_measure_prompt(c, cases + i, NULL, true, "rotation", false))
            return 1;
    }
    if (IFN_P1_PROMPT != 8192) {
        for (int g = 0; g < 2; ++g) {
            size_t free_bytes, total;
            size_t budget = p->owner.plan.peak.device[g];
            if (cudaSetDevice(g) || cudaMemGetInfo(&free_bytes, &total) ||
                total - free_bytes > budget)
                return 1;
            printf("gpu=%d used=%zu budget=%zu\n", g, total - free_bytes, budget);
        }
        puts("wide passed");
        return 0;
    }
    for (int i = 1; i <= (trace ? 1 : 3); ++i) {
        ifn_case *whole = cases + i;
        ifn_case half[2] = {0};
        printf("fixture=%d\n", i);
        if (trace && ifn_measure_prompt(c, whole, NULL, true, "warm", false))
            return 1;
        for (int j = 0; j < 2; ++j) {
            half[j].length = 4096;
            half[j].count = 1;
            memcpy(half[j].ids, whole->ids + 4096 * j, 4096 * sizeof(int));
            if (ifn_measure_prompt(c, half + j, NULL, true, "half", false))
                return 1;
        }
        if (trace && cudaProfilerStart())
            return 1;
        int bad = ifn_measure_prompt(c, whole, NULL, false, "before", trace) ||
                  ifn_measure_prompt(c, half, half + 1, false, "packed", trace) ||
                  (!trace && ifn_measure_prompt(c, whole, NULL, false, "after", false));
        if (trace && cudaProfilerStop())
            return 1;
        if (bad)
            return 1;
    }
    puts("parity passed");
    return 0;
}
