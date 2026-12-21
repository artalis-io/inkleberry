// SPDX-License-Identifier: Apache-2.0
// Linux x86-64 qualification only. One scalar owner drains each expert
// before publication. CPU workers never touch CUDA or the expert LRU.
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { IFN_WORKERS = 7, IFN_SLOTS = 3, IFN_CHUNK = 1 << 20 };

typedef struct {
    struct ifn_stage *owner;
    pthread_t thread;
    atomic_ulong ack;
    unsigned char padding[64]; // Keep independent acknowledgments on separate cache lines.
} ifn_worker;

typedef struct {
    cudaStream_t stream;
    cudaEvent_t ready[IFN_SLOTS];
    unsigned char *buffer;
    // Prompt and decode are mutually exclusive. Share the slot events.
    unsigned char *scan;
    size_t capacity;
    unsigned next;
} ifn_ring;

typedef struct ifn_stage {
    ifn_ring gpu[2];
    pthread_mutex_t lock;
    pthread_cond_t wake;
    unsigned started;
    ifn_worker workers[IFN_WORKERS];
    atomic_ulong epoch;
    const unsigned char *src;
    unsigned char *dst;
    size_t bytes;
#ifdef IFN_LINK_NT
    int streaming;
#endif
} ifn_stage;

static void ifn_part(ifn_stage *s, size_t i) {
    size_t stripe = s->bytes / (IFN_WORKERS + 1) / 64 * 64;
    size_t start = stripe * i;
    size_t len = i == IFN_WORKERS ? s->bytes - start : stripe;
#ifdef IFN_LINK_NT
    if (s->streaming) {
        unsigned char *dst = s->dst + start;
        if (((uintptr_t)dst | len) & 31)
            abort();
        for (size_t j = 0; j < len; j += 32)
            _mm256_stream_si256((__m256i *)(dst + j), _mm256_loadu_si256((const __m256i *)(s->src + start + j)));
        _mm_sfence();
        return;
    }
#endif
    memcpy(s->dst + start, s->src + start, len);
}

static void *ifn_copy_worker(void *arg) {
    ifn_worker *w = arg;
    ifn_stage *s = w->owner;
    unsigned long seen = 0;
    for (;;) {
        // Keep adjacent chunks cheap, but sleep between bursts.
        for (int j = 0; j < 8000 && atomic_load(&s->epoch) == seen; ++j)
            _mm_pause();
        if (atomic_load(&s->epoch) == seen) {
            pthread_mutex_lock(&s->lock);
            while (atomic_load(&s->epoch) == seen)
                pthread_cond_wait(&s->wake, &s->lock);
            pthread_mutex_unlock(&s->lock);
        }
        seen = atomic_load(&s->epoch);
        if (!s->src)
            return NULL;
        ifn_part(s, (size_t)(w - s->workers) + 1);
        atomic_store(&w->ack, seen);
    }
}

// One outstanding command. The owner waits for all acknowledgments
// before changing the borrowed spans. A null source means join instead.
static void ifn_copy_chunk(ifn_stage *s, unsigned char *dst, const void *src, size_t n) {
    s->dst = dst;
    s->src = src;
    s->bytes = n;
    pthread_mutex_lock(&s->lock);
    unsigned long next = ++s->epoch;
    pthread_cond_broadcast(&s->wake);
    pthread_mutex_unlock(&s->lock);
    if (!src)
        return;
    ifn_part(s, 0);
    for (unsigned i = 0; i < s->started; ++i)
        while (atomic_load(&s->workers[i].ack) != next)
            _mm_pause();
}

int ifn_stage_close(ifn_stage *s) {
    if (!s)
        return 0;
    ifn_copy_chunk(s, NULL, NULL, 0);
    for (unsigned i = 0; i < s->started; ++i)
        pthread_join(s->workers[i].thread, NULL);
    pthread_cond_destroy(&s->wake);
    pthread_mutex_destroy(&s->lock);
    int failed = 0;
    for (int d = 0; d < 2; ++d) {
        ifn_ring *r = &s->gpu[d];
        if (!r->stream)
            continue;
        if (cudaSetDevice(d) != cudaSuccess) {
            failed = 1;
            continue;
        }
        failed |= cudaStreamSynchronize(r->stream) != cudaSuccess;
        for (int j = 0; j < IFN_SLOTS; ++j)
            if (r->ready[j])
                failed |= cudaEventDestroy(r->ready[j]) != cudaSuccess;
        failed |= cudaStreamDestroy(r->stream) != cudaSuccess;
        if (r->scan)
            failed |= cudaFreeHost(r->scan) != cudaSuccess;
        if (r->buffer)
            failed |= cudaFreeHost(r->buffer) != cudaSuccess;
    }
    free(s);
    return failed;
}

int ifn_stage_open(ifn_stage **out, const int *cpus) {
    if (!out || !cpus)
        return 1;
    *out = NULL;
    ifn_stage *s = calloc(1, sizeof(*s));
    if (!s)
        return 1;
    atomic_init(&s->epoch, 0);
    if (pthread_mutex_init(&s->lock, NULL))
        goto release;
    if (pthread_cond_init(&s->wake, NULL)) {
        pthread_mutex_destroy(&s->lock);
        goto release;
    }
    for (unsigned i = 0; i < IFN_WORKERS; ++i) {
        ifn_worker *w = &s->workers[i];
        w->owner = s;
        atomic_init(&w->ack, 0);
        cpu_set_t mask;
        pthread_attr_t attr;
        if (cpus[i] < 0 || cpus[i] >= CPU_SETSIZE || pthread_attr_init(&attr))
            goto fail;
        CPU_ZERO(&mask);
        CPU_SET(cpus[i], &mask);
        int error = pthread_attr_setaffinity_np(&attr, sizeof(mask), &mask) ||
                    pthread_create(&w->thread, &attr, ifn_copy_worker, w);
        pthread_attr_destroy(&attr);
        if (error)
            goto fail;
        ++s->started;
    }
    for (int d = 0; d < 2; ++d) {
        ifn_ring *r = &s->gpu[d];
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaStreamCreateWithFlags(&r->stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMallocHost((void **)&r->buffer, IFN_SLOTS * IFN_CHUNK) != cudaSuccess)
            goto fail;
        for (int j = 0; j < IFN_SLOTS; ++j)
            if (cudaEventCreateWithFlags(&r->ready[j], cudaEventDisableTiming) != cudaSuccess)
                goto fail;
    }
    *out = s;
    return 0;
fail:
    ifn_stage_close(s);
    return 1;
release:
    free(s);
    return 1;
}

// Only the persistent pair experiment reserves two whole-expert slots.
// Each successful pack borrows a slot until the caller records its event on
// the scan stream. The caller must fence waves on that stream and drain it
// before closing the stage. Submission errors retire the worker.
int ifn_stage_reserve(ifn_stage *s, int d, size_t capacity) {
    if (!s || d < 0 || d > 1 || !capacity || capacity > SIZE_MAX / 2 || s->gpu[d].scan)
        return cudaErrorInvalidValue;
    ifn_ring *r = &s->gpu[d];
    cudaError_t err = cudaSetDevice(d);
    if (err == cudaSuccess)
        err = cudaMallocHost((void **)&r->scan, 2 * capacity);
    if (err == cudaSuccess)
        r->capacity = capacity;
    return err;
}

int ifn_stage_pack(ifn_stage *s, int d, size_t n, const void *const *parts,
                   const size_t *sizes, const void **data, cudaEvent_t *ready, double *packing) {
    if (!s || d < 0 || d > 1 || !parts || !sizes || !data || !ready || !n || !packing)
        return cudaErrorInvalidValue;
    ifn_ring *r = &s->gpu[d];
    if (n > r->capacity)
        return cudaErrorInvalidValue;
    size_t left = n;
    for (int i = 0; i < 4; ++i) {
        if (!parts[i] || !sizes[i] || sizes[i] > left)
            return cudaErrorInvalidValue;
        left -= sizes[i];
    }
    if (left)
        return cudaErrorInvalidValue;
    unsigned j = r->next;
    cudaError_t err = cudaSetDevice(d);
    if (err == cudaSuccess)
        err = cudaEventSynchronize(r->ready[j]);
    if (err != cudaSuccess)
        return err;
    unsigned char *base = r->scan + j * r->capacity;
    struct timespec begin, end;
    if (clock_gettime(CLOCK_MONOTONIC, &begin))
        return cudaErrorUnknown;
    for (int i = 0; i < 4; ++i) {
        ifn_copy_chunk(s, base + left, parts[i], sizes[i]);
        left += sizes[i];
    }
    if (clock_gettime(CLOCK_MONOTONIC, &end))
        return cudaErrorUnknown;
    *packing += (end.tv_sec - begin.tv_sec) + 1e-9 * (end.tv_nsec - begin.tv_nsec);
    *data = base;
    *ready = r->ready[j];
    r->next ^= 1u;
    return cudaSuccess;
}

int ifn_stage_upload(ifn_stage *s, int d, size_t n, const void *const *parts,
                     const size_t *sizes, void **target) {
    if (!s || d < 0 || d > 1 || !parts || !sizes || !target || !n)
        return cudaErrorInvalidValue;
    size_t left = n;
    for (int i = 0; i < 4; ++i) {
        if (!parts[i] || !sizes[i] || sizes[i] > left)
            return cudaErrorInvalidValue;
        left -= sizes[i];
    }
    if (left)
        return cudaErrorInvalidValue;
    ifn_ring *r = &s->gpu[d];
    void *memory = *target;
    cudaError_t err = cudaSetDevice(d);
    if (err == cudaSuccess && !memory)
        err = cudaMalloc(&memory, n);
    if (err != cudaSuccess)
        return err;
    size_t offset = 0;
    int j = 0;
    for (int i = 0; i < 4 && err == cudaSuccess; ++i) {
        for (size_t a = 0; a < sizes[i] && err == cudaSuccess;) {
            size_t len = sizes[i] - a;
            if (len > IFN_CHUNK)
                len = IFN_CHUNK;
            unsigned char *p = r->buffer + IFN_CHUNK * j;
            err = cudaEventSynchronize(r->ready[j]);
            if (err != cudaSuccess)
                break;
            ifn_copy_chunk(s, p, (const unsigned char *)parts[i] + a, len);
            err = cudaMemcpyAsync((unsigned char *)memory + offset, p, len,
                                  cudaMemcpyHostToDevice, r->stream);
            if (err == cudaSuccess)
                err = cudaEventRecord(r->ready[j], r->stream);
            offset += len;
            a += len;
            j = (j + 1) % IFN_SLOTS;
        }
    }
    cudaError_t drained = cudaStreamSynchronize(r->stream);
    if (err == cudaSuccess)
        err = drained;
    if (err == cudaSuccess)
        *target = memory;
    else if (!*target)
        cudaFree(memory);
    return err;
}
