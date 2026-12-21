// SPDX-License-Identifier: Apache-2.0
// Isolated Linux qualification process. Fatal CUDA errors terminate the fixture.
#include "../experimental/small/host/inkling2_small_decode_stage.c"
#include <math.h>
#include <stdio.h>
#include <time.h>

#ifdef IFN_SLOT_FAULT
// Linux test build only, link with -Wl,--wrap=cudaMemcpyAsync.
// Reject the second chunk after the first real asynchronous submission.
static _Thread_local int ifn_until_failure;
extern cudaError_t __real_cudaMemcpyAsync(void *, const void *, size_t, enum cudaMemcpyKind,
                                          cudaStream_t);

cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t n, enum cudaMemcpyKind kind,
                                   cudaStream_t stream) {
    if (ifn_until_failure && !--ifn_until_failure)
        return cudaErrorInvalidValue;
    return __real_cudaMemcpyAsync(dst, src, n, kind, stream);
}
#endif

typedef struct ifn_slot ifn_slot;
int ifn_slot_create(ifn_slot **, cudaStream_t);
int ifn_slot_close(ifn_slot *);
int ifn_slot_retire(ifn_slot *);
int ifn_slot_start(ifn_slot *, int, int, const int *, const unsigned char *const *, const float *,
                   float *);

enum { IFN_COUNT = 384, IFN_OUTPUT = 2 * 4608, IFN_MAX_BANK = 32 << 20 };

typedef struct {
    const void *source[IFN_COUNT][4];
    float scale[IFN_COUNT * 2];
} ifn_sources;

typedef struct {
    int layer, picks[16];
    unsigned missing;
} ifn_visit;

typedef struct {
    int gpu, count, rounds;
    const ifn_visit *visits;
    const ifn_sources *banks;
    ifn_stage *stage;
    pthread_barrier_t *gate;
} ifn_trial;

#define IFN_REQUIRE(x)                                                                             \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "replay failure line %d: %s\n", __LINE__, #x);                         \
            _Exit(1);                                                                              \
        }                                                                                          \
    } while (0)
#define IFN_OK(x) IFN_REQUIRE((x) == 0)

static unsigned long long ifn_time_ns(void) {
    struct timespec ts;
    IFN_OK(clock_gettime(CLOCK_MONOTONIC, &ts));
    return ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static size_t ifn_layout(int mx, size_t sizes[4]) {
    const size_t n = 4608 * 2304;
    sizes[0] = mx ? 2 * n : n;
    sizes[1] = mx ? n / 16 : n / 8;
    sizes[2] = sizes[0] / 2;
    sizes[3] = sizes[1] / 2;
    return sizes[0] + sizes[1] + sizes[2] + sizes[3];
}

static void *ifn_replay(void *arg) {
    ifn_trial *trial = arg;
    int d = trial->gpu;
    IFN_OK(cudaSetDevice(d));
    cudaStream_t stream;
    IFN_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    ifn_slot *slots[2];
    unsigned char *scratch[2], *resident[2];
    for (int i = 0; i < 2; ++i) {
        IFN_OK(ifn_slot_create(&slots[i], stream));
        IFN_OK(cudaMalloc((void **)&scratch[i], 16 * IFN_MAX_BANK));
    }
    for (int mx = 0; mx <= d; ++mx) {
        size_t sizes[4], bytes = ifn_layout(mx, sizes);
        IFN_REQUIRE(bytes <= IFN_MAX_BANK);
        IFN_OK(cudaMalloc((void **)&resident[mx], IFN_COUNT * bytes));
        for (int e = 0; e < IFN_COUNT; ++e) {
            unsigned char *dst = resident[mx] + e * bytes;
            for (int j = 0; j < 4; ++j) {
                IFN_OK(cudaMemcpy(dst, trial->banks[mx].source[e][j], sizes[j],
                                  cudaMemcpyHostToDevice));
                dst += sizes[j];
            }
        }
    }
    const size_t length = (size_t)trial->count * IFN_OUTPUT;
    float *out, *ref = malloc(length * sizeof(float)), *back = malloc(length * sizeof(float));
    IFN_REQUIRE(ref && back);
    IFN_OK(cudaMalloc((void **)&out, length * sizeof(float)));
    // -2 builds an independent resident result. -1 warms the staged path.
    for (int round = -2; round < trial->rounds; ++round) {
        int depth = round < 0 ? 1 : 1 + ((round ^ (round >> 1)) & 1);
        size_t uploaded = 0;
        IFN_OK(cudaMemsetAsync(out, 255, length * sizeof(float), stream));
        IFN_OK(cudaStreamSynchronize(stream));
        pthread_barrier_wait(trial->gate);
        unsigned long long begin = ifn_time_ns();
        for (int i = 0; i < trial->count; ++i) {
            const ifn_visit *v = trial->visits + i;
            int k = i % depth;
            IFN_OK(ifn_slot_retire(slots[k]));
            IFN_REQUIRE(v->layer >= 24 * d && v->layer < 24 * (d + 1));
            const int mx = v->layer >= 40;
            size_t sizes[4], bytes = ifn_layout(mx, sizes);
            const ifn_sources *bank = &trial->banks[mx];
            const unsigned char *picks[16];
            for (int j = 0; j < 16; ++j) {
                int e = v->picks[j];
                IFN_REQUIRE(e >= 0 && e < IFN_COUNT);
                int first = 0;
                while (v->picks[first] != e)
                    ++first;
                if (first < j) {
                    IFN_REQUIRE(!(v->missing & (1u << j)));
                    picks[j] = picks[first];
                } else if (round != -2 && (v->missing & (1u << j))) {
                    void *target = scratch[k] + j * IFN_MAX_BANK;
                    IFN_OK(
                        ifn_stage_upload(trial->stage, d, bytes, bank->source[e], sizes, &target));
                    picks[j] = target;
                    uploaded += bytes;
                } else {
                    picks[j] = resident[mx] + bytes * e;
                }
            }
            float *result = out + (size_t)i * IFN_OUTPUT;
            if (round == -1 && i == 0) {
                // Discard a submitted projection. The slot stays busy until
                // retirement. Invalid upload lengths must leave it untouched.
                IFN_OK(ifn_slot_start(slots[k], v->layer, i + 1, v->picks, picks, bank->scale,
                                      result));
                IFN_REQUIRE(ifn_slot_start(slots[k], v->layer, i, v->picks, picks, bank->scale,
                                           result) == cudaErrorNotReady);
                IFN_REQUIRE(ifn_slot_close(slots[k]) == cudaErrorInvalidValue);
                void *ptr = scratch[k];
                IFN_REQUIRE(ifn_stage_upload(trial->stage, d, bytes - 1, bank->source[0], sizes,
                                             &ptr) == cudaErrorInvalidValue);
#ifdef IFN_SLOT_FAULT
                // The other slot may fail staging while this result is pending.
                // No pointer publication on failure. Retry into private storage.
                void *retry = NULL;
                ifn_until_failure = 2;
                IFN_REQUIRE(ifn_stage_upload(trial->stage, d, bytes, bank->source[v->picks[0]],
                                             sizes, &retry) == cudaErrorInvalidValue);
                IFN_REQUIRE(!retry && !ifn_until_failure);
                IFN_OK(cudaStreamQuery(trial->stage->gpu[d].stream));
                retry = scratch[1];
                IFN_OK(ifn_stage_upload(trial->stage, d, bytes, bank->source[v->picks[0]], sizes,
                                        &retry));
                picks[0] = retry;
#endif
                IFN_OK(ifn_slot_retire(slots[k]));
            }
            IFN_OK(ifn_slot_start(slots[k], v->layer, i, v->picks, picks, bank->scale, result));
        }
        for (int i = 0; i < depth; ++i)
            IFN_OK(ifn_slot_retire(slots[i]));
        unsigned long long end = ifn_time_ns();
        pthread_barrier_wait(trial->gate);
        IFN_OK(cudaMemcpy(back, out, length * sizeof(float), cudaMemcpyDeviceToHost));
        if (round == -2) {
            for (size_t i = 0; i < length; ++i)
                IFN_REQUIRE(isfinite(back[i]));
            memcpy(ref, back, length * sizeof(float));
        } else {
            IFN_REQUIRE(memcmp(ref, back, length * sizeof(float)) == 0);
        }
        printf("%d %d %d %zu %llu %llu\n", round, depth, d, uploaded, begin, end);
        IFN_OK(fflush(stdout));
    }
    IFN_OK(cudaFree(out));
    free(back);
    free(ref);
    for (int i = 0; i <= d; ++i)
        IFN_OK(cudaFree(resident[i]));
    for (int i = 0; i < 2; ++i) {
        IFN_OK(ifn_slot_close(slots[i]));
        IFN_OK(cudaFree(scratch[i]));
    }
    IFN_OK(cudaStreamDestroy(stream));
    return NULL;
}

void ifn_replay_slots(const ifn_sources *banks, const ifn_visit *visits, int count, int rounds) {
    IFN_REQUIRE(banks && visits && count > 0 && count <= 12288 && rounds >= 1 && rounds <= 24);
    const int cpus[2][7] = {{4, 12, 28, 36, 44, 52, 60}, {5, 13, 29, 37, 45, 53, 61}};
    pthread_barrier_t gate;
    IFN_OK(pthread_barrier_init(&gate, NULL, 2));
    ifn_trial trials[2];
    for (int d = 0; d < 2; ++d) {
        trials[d] = (ifn_trial){d, count, rounds, visits + d * count, banks + d, NULL, &gate};
        IFN_OK(ifn_stage_open(&trials[d].stage, cpus[d]));
    }
    pthread_t thread;
    IFN_OK(pthread_create(&thread, NULL, ifn_replay, &trials[1]));
    ifn_replay(&trials[0]);
    IFN_OK(pthread_join(thread, NULL));
    for (int d = 0; d < 2; ++d)
        IFN_OK(ifn_stage_close(trials[d].stage));
    IFN_OK(pthread_barrier_destroy(&gate));
}
