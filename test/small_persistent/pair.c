/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#ifdef IFN_SMALL_CACHE_CAPTURE
#include "capture.h"
#endif
#include "pair.h"
#include "sha256.h"
#include <stdio.h>
#include <time.h>

typedef struct {
    int ids[IFN_P1_PROMPT], expected[512], tokens[512], length, count;
    unsigned char hash[512][32], oracle[32];
    bool verify;
    ifn_sha256 digest;
} ifn_case;

static double ifn_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int ifn_compare(ifn_case *r, int step, const float *scores, bool record) {
    unsigned char hash[32];
    int id = ifn_small_text_greedy(scores);
    if (id < 0 || id >= IFN_SMALL_VOCAB ||
        !ifn_sha256_hash(scores, IFN_SMALL_VOCAB * sizeof(float), hash))
        return 1;
    if (record && r->verify) {
        if (!step)
            ifn_sha256_init(&r->digest);
        if (id != r->expected[step] ||
            !ifn_sha256_update(&r->digest, scores, IFN_SMALL_VOCAB * sizeof(float)))
            return 1;
        if (step + 1 == r->count) {
            unsigned char all[32];
            ifn_sha256_final(&r->digest, all);
            if (memcmp(all, r->oracle, sizeof all))
                return 1;
        }
    }
    if (record) {
        memcpy(r->hash[step], hash, 32);
        r->tokens[step] = id;
    }
    if (memcmp(r->hash[step], hash, 32) || r->tokens[step] != id ||
        (r->length == IFN_P1_PROMPT && step < 4 && r->expected[step] != id)) {
        printf("mismatch length=%d step=%d got=%d solo=%d\n", r->length, step, id, r->tokens[step]);
        return 1;
    }
    return 0;
}

/* Age only after 128 complete advances of the same pair. */
static bool ifn_age_pair(ifn_executor *w, int completed) {
    if (!w->stripe[0].average || !completed || completed % 128)
        return false;
    for (int g = 0; g < 2; ++g)
        for (int l = 0; l < 48; ++l)
            for (int e = g; e < 384; e += 2)
                w->stripe[g].score[l][e] /= 2;
    return true;
}

static int ifn_panel(ifn_small_cohort *c, ifn_case *a, ifn_case *b) {
    ifn_pair *p = c->owner;
    ifn_executor *w = &p->owner;
    ifn_case *rows[2] = {a, b};
    ifn_small_ticket tickets[2];
    double elapsed = 0;
    int useful = 0;
    uint64_t before = w->stripe[0].bytes + w->stripe[1].bytes;
    uint64_t groups = p->groups, distinct = p->distinct;
    for (unsigned i = 0; i < (b ? 2u : 1u); ++i) {
        ifn_case *r = rows[i];
        double start = ifn_now();
        if (ifn_small_admit(c, i, r->ids, r->length, r->count, tickets + i))
            return 1;
        printf("prompt=%d seconds=%.3f\n", r->length, ifn_now() - start);
        if (ifn_compare(r, 0, w->logits, !b))
            return 1;
    }
    if (p->restore)
        printf("restore_s=%.6f gpu0=%llu gpu1=%llu\n", p->restore_seconds,
               (unsigned long long)p->restored[0], (unsigned long long)p->restored[1]);
    int length = b && b->count > a->count ? b->count : a->count;
    p->cost = (ifn_pair_cost){0};
    uint64_t bytes = w->stripe[0].bytes + w->stripe[1].bytes;
    if (p->study)
        printf("prompt_uploaded=%llu\n", (unsigned long long)(bytes - before));
    for (int t = 1; t < length; ++t) {
        bool both = t < a->count && b && t < b->count;
        double start = ifn_now();
        if (both)
            ifn_age_pair(w, t - 1);
        if (ifn_small_tick(c))
            return 1;
        double dt = ifn_now() - start;
        elapsed += dt;
        for (int i = 0; i < (b ? 2 : 1); ++i) {
            ifn_case *r = rows[i];
            if (t >= r->count)
                continue;
            const float *scores = both ? p->scores + i * IFN_SMALL_VOCAB : w->logits;
            if (!ifn_small_current(c, tickets[i]) || ifn_compare(r, t, scores, !b) ||
                r->tokens[t] != c->lanes[i].token)
                return 1;
            ++useful;
            if (t + 1 == r->count && ifn_small_detach(c, tickets[i], false))
                return 1;
        }
        printf("step=%d active=%d ms=%.6f\n", t, both ? 2 : 1, dt * 1e3);
    }
    if (p->groups - groups !=
        (b && !p->serial ? 48ull * ((a->count < b->count ? a->count : b->count) - 1) : 0))
        return 1;
    printf("width=%d useful=%d seconds=%.6f rate=%.3f groups=%llu distinct=%llu uploaded=%llu\n",
           b ? 2 : 1, useful, elapsed, useful / elapsed, (unsigned long long)(p->groups - groups),
           (unsigned long long)(p->distinct - distinct),
           (unsigned long long)(w->stripe[0].bytes + w->stripe[1].bytes - bytes));
    if (b && !p->serial)
        printf("attention=%.6f select=%.6f stage=%.6f finish=%.6f conv=%.6f head=%.6f\n",
               p->cost.attention, p->cost.select, p->cost.stage, p->cost.finish, p->cost.conv,
               p->cost.head);
    for (int g = 0; g < 2; ++g) {
        size_t remain, total;
        if (cudaSetDevice(g) || cudaMemGetInfo(&remain, &total) ||
            total - remain > w->plan.peak.device[g])
            return 1;
        printf("gpu=%d used=%zu budget=%zu\n", g, total - remain, w->plan.peak.device[g]);
    }
    return 0;
}

/* Keep one history live while cancelling, retiring and refilling its peer.
 * A full prefill here measures interference. No sliced-prefill claim. */
static int ifn_refill_trial(ifn_small_cohort *c, ifn_case *a, ifn_case *b) {
    ifn_pair *p = c->owner;
    ifn_small_ticket first, peer, replacement;
    if (ifn_small_admit(c, 0, a->ids, a->length, 4, &first) ||
        ifn_small_admit(c, 1, b->ids, b->length, 5, &peer) || ifn_small_tick(c) ||
        ifn_compare(a, 1, p->scores, false) ||
        ifn_compare(b, 1, p->scores + IFN_SMALL_VOCAB, false) ||
        ifn_small_detach(c, first, false) != IFN_BUSY || ifn_small_detach(c, first, true) ||
        ifn_small_tick(c) || ifn_compare(b, 2, p->owner.logits, false))
        return 1;
    double start = ifn_now();
    if (ifn_small_admit(c, 0, a->ids, a->length, 3, &replacement) ||
        ifn_compare(a, 0, p->owner.logits, false) ||
        ifn_small_detach(c, first, true) != IFN_INVALID_ARGUMENT ||
        !ifn_small_current(c, replacement) || ifn_small_tick(c))
        return 1;
    printf("refill=%d survivor_pause_ms=%.3f\n", a->length, (ifn_now() - start) * 1e3);
    return ifn_compare(a, 1, p->scores, false) ||
           ifn_compare(b, 3, p->scores + IFN_SMALL_VOCAB, false) || ifn_small_tick(c) ||
           ifn_compare(a, 2, p->scores, false) ||
           ifn_compare(b, 4, p->scores + IFN_SMALL_VOCAB, false) ||
           ifn_small_detach(c, peer, false) || ifn_small_detach(c, replacement, false);
}

#include "interleave.h"
#include "turnover.h"
#include "flow.h"
#include "packed.h"
#include "parity.h"

int main(int argc, char **argv) {
    const bool pinned = argc == 5 && !strcmp(argv[4], "--pinned");
    if (pinned)
        --argc;
    const bool flow = argc == 4 && !strcmp(argv[3], "--flow");
    const bool timeline = argc == 4 && !strcmp(argv[3], "--timeline");
    const bool parity = timeline || (argc == 4 && !strcmp(argv[3], "--parity"));
    const bool aging = argc == 4 && !strcmp(argv[3], "--aging");
    const bool interference = aging || (argc == 4 && !strcmp(argv[3], "--interference"));
    const bool generation = interference || (argc == 4 && !strcmp(argv[3], "--generation"));
#ifdef IFN_SMALL_WIDE_WORKER
    if ((!parity || timeline) && !generation)
        return 2;
#endif
    int rotation = -1;
    if (argc == 4 && !strncmp(argv[3], "--queue-", 8) &&
        argv[3][8] >= '0' && argv[3][8] <= '2' && !argv[3][9])
        rotation = argv[3][8] - '0';
    const bool dynamic = rotation >= 0 || (argc == 4 && !strcmp(argv[3], "--dynamic"));
    const bool packed = argc == 4 && !strcmp(argv[3], "--packed");
    if (pinned && !(parity || generation || dynamic || packed || flow))
        return 2;
    const bool turnover = dynamic || parity || packed || flow || (argc == 4 && !strcmp(argv[3], "--turnover"));
    const bool restore = argc == 4 && !strcmp(argv[3], "--restore");
    const bool scan = restore || (argc == 4 && !strcmp(argv[3], "--scan"));
    const bool mixed = argc == 4 && !strcmp(argv[3], "--mixed");
    const bool serial = argc == 4 && !strcmp(argv[3], "--serial");
    const bool study = serial || (argc == 4 && !strcmp(argv[3], "--retention"));
    if (argc != 3 && !study && !mixed && !scan && !turnover && !generation)
        return 2;
#ifdef IFN_SMALL_CACHE_CAPTURE
    if (argc != 3 && (!generation || interference))
        return 2;
    const bool capture_only = true;
    trace = fopen("picks.bin", "wbx");
    if (!trace)
        return 1;
#else
    const bool capture_only = false;
#endif
    setbuf(stdout, NULL);
    ifn_case cases[7] = {0};
    FILE *f = fopen(argv[2], "r");
    if (!f)
        return 1;
    for (int i = 0; i < (dynamic ? 3 : parity ? 7 : (scan || turnover) ? 6 : 2); ++i) {
        for (int j = 0; j < IFN_P1_PROMPT; ++j)
            if (fscanf(f, "%d", &cases[i].ids[j]) != 1)
                return 1;
        for (int j = 0; j < (generation || dynamic ? 512 : parity ? 1 : 4); ++j)
            if (fscanf(f, "%d", &cases[i].expected[j]) != 1)
                return 1;
        if (generation || dynamic) {
            char digest[65];
            if (fscanf(f, "%64s", digest) != 1 ||
                !ifn_sha256_unhex(digest, strlen(digest), cases[i].oracle))
                return 1;
            cases[i].verify = true;
        }
    }
    fclose(f);
    ifn_small_mapped *m = calloc(1, sizeof *m);
    ifn_pair *p = calloc(1, sizeof *p);
    int bad = !m || !p || ifn_small_map(m, argv[1], NULL) || ifn_pair_open(p, m, pinned);
    puts(bad ? "initialization failed" : "prepared");
    ifn_small_cohort c = {p,
                          IFN_P1_PROMPT,
                          IFN_P1_OUTPUT,
                          IFN_P1_CONTEXT,
                          IFN_SMALL_VOCAB,
                          ifn_pair_prompt,
                          ifn_pair_advance,
                          ifn_pair_reset,
                          {{0}},
                          false,
                          false};
#ifdef IFN_SMALL_CACHE_CAPTURE
    const int panels[][4] = {{8192, 8192, 129, 129}};
#else
    const int panels[][4] = {{31, 47, 5, 7}, {1023, 1025, 10, 8}, {8192, 8192, 129, 129}};
#endif
    if ((parity || generation) && !bad) {
        ifn_small_ticket t = {0};
        size_t n = c.prompt_limit, out = c.output_limit;
        if (ifn_small_admit(&c, 0, cases->ids, n + 1, 1, &t) != IFN_LIMIT ||
            ifn_small_admit(&c, 0, cases->ids, n, out + 1, &t) != IFN_LIMIT ||
            c.poisoned || c.lanes[0].generation || c.lanes[0].attached ||
            ifn_small_can_admit(&c, 0, cases->ids, n, out, &t))
            bad = 1;
    }
    if (generation && !bad) {
        ifn_case *a = cases, *b = cases + 1;
        a->length = b->length = IFN_P1_PROMPT;
        a->count = b->count = 512;
        p->scan = true;
        p->study = interference;
        bad = ifn_panel(&c, a, NULL) || ifn_panel(&c, b, NULL);
        for (int j = 0; !bad && !capture_only && j < (interference ? 3 : 1); ++j) {
            p->retain = j == 1;
            for (int g = 0; g < 2; ++g)
                p->owner.stripe[g].average = aging && p->retain;
            if (interference)
                puts(!p->retain ? "control" : aging ? "aging" : "combined");
            bad = ifn_panel(&c, a, b) || ifn_panel(&c, b, a);
        }
        if (!bad && !capture_only)
            bad = ifn_refill_trial(&c, a, b);
        if (!bad && interference)
            bad = ifn_mixed(&c, a, b) || ifn_mixed(&c, b, a);
        if (!bad)
            puts(capture_only ? "routes passed" : interference ? "interference passed" : "generation passed");
    }
    if (dynamic && !bad)
        bad = ifn_dynamic(&c, cases, rotation);
    else if (parity && !bad)
        bad = ifn_parity(&c, cases, timeline);
    else if (turnover && !bad)
        bad = packed ? ifn_packed(&c, cases) : flow ? ifn_flow(&c, cases) : ifn_turnover(&c, cases);
    for (int k = 0; scan && !bad && k < 3; ++k) {
        ifn_case *a = cases + 2 * k, *b = a + 1;
        a->length = b->length = 8192;
        a->count = b->count = 129;
        p->restore = p->scan = false;
        p->study = p->retain = true;
        printf("fixture=%d\n", k);
        bad = ifn_panel(&c, a, NULL) || ifn_panel(&c, b, NULL);
        for (int j = 0; !bad && j < 3; ++j) {
            p->scan = restore || j == 1;
            p->restore = restore && j == 1;
            puts(p->restore ? "restore" : p->scan ? "scan" : "combined");
            bad = ifn_panel(&c, a, b) || ifn_panel(&c, b, a);
        }
    }
    for (size_t i = 0; !scan && !turnover && !generation && !bad &&
                       i < sizeof panels / sizeof *panels; i++) {
        if ((study || mixed) && panels[i][0] != 8192)
            continue;
        ifn_case *a = cases, *b = cases + 1;
        a->length = panels[i][0];
        b->length = panels[i][1];
        a->count = panels[i][2];
        b->count = panels[i][3];
        p->study = study;
        p->serial = serial;
        bad = ifn_panel(&c, a, NULL) || ifn_panel(&c, b, NULL);
        if (mixed) {
            p->retain = true;
            if (!bad)
                bad = ifn_mixed(&c, a, b) || ifn_mixed(&c, b, a);
            break;
        }
        bad = bad || ifn_panel(&c, a, b) || ifn_panel(&c, b, a);
        if (study) {
            for (int j = 0; !bad && j < 2; ++j) {
                p->retain = j == 0;
                puts(p->retain ? "combined" : "control");
                bad = ifn_panel(&c, a, b) || ifn_panel(&c, b, a);
            }
        } else if (!bad && !capture_only)
            bad = ifn_refill_trial(&c, a, b);
    }
#ifdef IFN_SMALL_CACHE_CAPTURE
    if (fclose(trace))
        bad = 1;
#endif
    if (!bad && !capture_only && !study && !mixed && !scan && !turnover && !generation) {
        p->local_gate = true;
        puts("local-gate control");
        bad = ifn_panel(&c, cases, cases + 1) || ifn_panel(&c, cases + 1, cases);
        c.draining = true;
        ifn_small_ticket denied;
        if (ifn_small_admit(&c, 0, cases->ids, 1, 1, &denied) != IFN_BUSY)
            bad = 1;
    }
    if (p && ifn_pair_close(p))
        return 1;
    if (m)
        ifn_small_unmap(m);
    free(p);
    free(m);
    return bad ? 1 : 0;
}
