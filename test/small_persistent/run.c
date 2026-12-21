/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include "executor.h"
#include "sha256.h"
#include <stdio.h>
#include <time.h>
#include <sys/resource.h>

static double ifn_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static long ifn_memory(const char *name) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f)
        return -1;
    char line[256];
    long result = -1;
    while (fgets(line, sizeof line, f))
        if (!strncmp(line, name, strlen(name))) {
            result = strtol(line + strlen(name), NULL, 10);
            break;
        }
    fclose(f);
    return result;
}

static int ifn_metrics(ifn_executor *w) {
    size_t pins = 0;
    for (int g = 0; g < 2; g++) {
        if (w->stripe[g].team)
            pins += 2 * 3 * (1u << 20);
        if (w->ready)
            pins += sizeof(ifn_small_route);
        pins += ifn_small_gate_pinned(w->dense[g]);
    }
    if (w->ready && pins > w->plan.peak.pinned)
        return 1;
    printf(" pinned_bytes=%zu", pins);
    printf(" rss=%ld anon=%ld rss_peak=%ld pin=%ld", ifn_memory("VmRSS:"), ifn_memory("RssAnon:"),
           ifn_memory("VmHWM:"), ifn_memory("VmPin:"));
    for (int g = 0; g < 2; g++) {
        size_t remain, total;
        if (cudaSetDevice(g) || cudaMemGetInfo(&remain, &total))
            return 1;
        if (w->ready && total - remain > w->plan.peak.device[g])
            return 1;
        printf(" gpu%d=%zu budget%d=%zu", g, total - remain, g, w->plan.peak.device[g]);
    }
    puts("");
    return 0;
}

static void ifn_hash(ifn_sha256 h, char hex[65]) {
    unsigned char hash[32];
    ifn_sha256_final(&h, hash);
    ifn_sha256_hex(hash, hex);
}

typedef struct {
    ifn_executor *worker;
    ifn_sha256 hash;
    char first[65];
    double start, last, ttft, decode, reset, end;
    size_t before[2];
    long anon;
    uint64_t pre, uploads;
    unsigned generated;
    bool bad;
} ifn_measure;

static void ifn_observe(void *ctx, const float *logits, size_t bytes) {
    ifn_measure *p = ctx;
    const double t = ifn_now();
    if (!ifn_sha256_update(&p->hash, logits, bytes))
        p->bad = true;
    if (!p->generated++) {
        p->ttft = t - p->start;
        p->pre = p->worker->stripe[0].bytes + p->worker->stripe[1].bytes;
        ifn_hash(p->hash, p->first);
    } else
        p->decode += t - p->last;
    p->last = ifn_now();
}

static void ifn_measure_reset(void *ctx, bool done) {
    ifn_measure *p = ctx;
    ifn_executor *w = p->worker;
    size_t after, total;
    if (!done) {
        p->end = ifn_now();
        p->uploads = w->stripe[0].uploads + w->stripe[1].uploads;
        p->anon = ifn_memory("RssAnon:");
        for (int g = 0; g < 2; g++)
            if (cudaSetDevice(g) || cudaMemGetInfo(&p->before[g], &total))
                p->bad = true;
        p->reset = ifn_now();
    } else {
        p->reset = ifn_now() - p->reset;
        for (int g = 0; g < 2; g++)
            if (cudaSetDevice(g) || cudaMemGetInfo(&after, &total) || p->before[g] != after)
                p->bad = true;
        if (p->uploads != w->stripe[0].uploads + w->stripe[1].uploads)
            p->bad = true;
    }
}

static int ifn_request(ifn_executor *w, FILE *in, int index) {
    int tokens[IFN_P1_PROMPT], n, out, expected[IFN_P1_OUTPUT];
    char first[65], all[65], hex[65];
    if (fscanf(in, "%d%d%64s%64s", &n, &out, first, all) != 4 || n < 1 || n > IFN_P1_PROMPT ||
        out < 1 || out > IFN_P1_OUTPUT)
        return 1;
    for (int i = 0; i < n; i++)
        if (fscanf(in, "%d", &tokens[i]) != 1)
            return 1;
    for (int i = 0; i < out; i++)
        if (fscanf(in, "%d", &expected[i]) != 1)
            return 1;
    ifn_measure p = {.worker = w};
    ifn_sha256_init(&p.hash);
    int output[IFN_P1_OUTPUT];
    ifn_small_request r = {tokens, n, output, out};
    w->observe = ifn_observe;
    w->reset_probe = ifn_measure_reset;
    w->probe = &p;
    const uint64_t before = w->stripe[0].bytes + w->stripe[1].bytes;
    p.start = ifn_now();
    ifn_status st = ifn_small_generate(&w->greedy, &r);
    w->probe = NULL;
    w->observe = NULL;
    w->reset_probe = NULL;
    if (st || p.bad || p.generated != (unsigned)out) {
        fprintf(stderr, "request %d failed (%u) after %u outputs\n", index, st, p.generated);
        return 1;
    }
    for (int i = 0; i < out; i++)
        if (expected[i] >= 0 && output[i] != expected[i])
            return 1;
    ifn_hash(p.hash, hex);
    if ((strcmp(first, "-") && strcmp(first, p.first)) || (strcmp(all, "-") && strcmp(all, hex)))
        return 1;
    unsigned long long tc[2];
    for (int g = 0; g < 2; g++)
        if (ifn_small_cuda_maya_tc_picks(w->stripe[g].work, &tc[g]))
            return 1;
    printf("uploads=%lu hits=%lu delta_anon=%ld tc0=%llu tc1=%llu ", p.uploads,
           w->stripe[0].hits + w->stripe[1].hits, ifn_memory("RssAnon:") - p.anon, tc[0], tc[1]);
    printf("request=%d n=%d out=%d ttft=%.6f decode=%.6f wall=%.6f reset_us=%.2f prompt_bytes=%lu "
           "decode_bytes=%lu digest=%s",
           index, n, out, p.ttft, p.decode, p.end - p.start, p.reset * 1e6, p.pre - before,
           w->stripe[0].bytes + w->stripe[1].bytes - p.pre, hex);
    return ifn_metrics(w);
}

static void *ifn_trial_allocate(void *ctx, size_t n) {
    int *outstanding = ctx;
    if (*outstanding)
        return NULL;
    void *p = malloc(n);
    if (p)
        (*outstanding)++;
    return p;
}

static void ifn_trial_release(void *ctx, void *p) {
    int *outstanding = ctx;
    (*outstanding)--;
    free(p);
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    setbuf(stdout, NULL);
    FILE *in = fopen(argv[2], "r");
    if (!in)
        return 2;
    ifn_small_mapped *m = calloc(1, sizeof *m);
    ifn_executor *w = calloc(1, sizeof *w);
    if (!w || !m) {
        free(m);
        free(w);
        fclose(in);
        return 1;
    }
    double start = ifn_now();
    int status = ifn_small_map(m, argv[1], NULL);
    printf("map=%.4f status=%d\n", ifn_now() - start, status);
    int count, cycles = 0;
    while (!status && fscanf(in, "%d", &count) == 1) {
        if (count < -3 || count > 10000) {
            status = 1;
            break;
        }
        cycles++;
        double t = ifn_now();
        int outstanding = 0;
        ifn_options options = IFN_OPTIONS_INIT;
        options.context = &outstanding;
        options.allocate = ifn_trial_allocate;
        options.release = ifn_trial_release;
        ifn_small_plan plan;
        status = ifn_execution_plan(1, false, &plan) ||
                 ifn_prepare(w, m, count == -1 ? &options : NULL, &plan, count < 0 ? -count : 0);
        printf("prepare=%.4f status=%d", ifn_now() - t, status);
        if (count < 0)
            status = !(status && w->injected == -count);
        if (ifn_metrics(w))
            status = 1;
        for (int i = 0; i < count && !status; i++)
            status = ifn_request(w, in, i);
        if (!status && count == 0) {
            int id = 32;
            w->inject_layer = 24;
            int output;
            ifn_small_request request = {&id, 1, &output, 1};
            status = !ifn_small_generate(&w->greedy, &request) || !w->injected || !w->poisoned ||
                     output != -1 || ifn_small_generate(&w->greedy, &request) != IFN_GPU_ERROR ||
                     !ifn_retire(w);
        }
        t = ifn_now();
        status |= ifn_worker_close(w);
        if (outstanding)
            status = 1;
        printf("close=%.4f status=%d", ifn_now() - t, status);
        status |= ifn_metrics(w);
    }
    if (!feof(in) || !cycles || ferror(in))
        status = 1;
    ifn_small_unmap(m);
    printf("unmapped_rss=%ld\n", ifn_memory("VmRSS:"));
    free(m);
    free(w);
    fclose(in);
    return status ? 1 : 0;
}
