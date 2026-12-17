// SPDX-License-Identifier: Apache-2.0
// Linux qualification only. Measure amortized costs on warm synthetic banks.
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

enum { IFN_EXPERTS = 48, IFN_BANKS = 4 * IFN_EXPERTS };

static void ifn_check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(status));
        exit(1);
    }
}

static double ifn_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        exit(1);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(void) {
    int devices;
    ifn_check(cudaGetDeviceCount(&devices));
    if (devices != 2)
        return 2;
    for (int d = 1; d >= 0; --d) {
        ifn_check(cudaSetDevice(d));
        ifn_check(cudaFree(NULL));
    }
    const size_t n = 4608 * 2304;
    const size_t layout[2][4] = {{n, n / 8, n / 2, n / 16}, {2 * n, n / 16, n, n / 32}};
    size_t offsets[IFN_BANKS], lengths[IFN_BANKS], total = 0;
    for (int j = 0; j < IFN_BANKS; ++j) {
        lengths[j] = layout[(j / 4) % 3 == 2][j % 4];
        offsets[j] = total;
        total += lengths[j];
    }
    unsigned char *src = mmap(NULL, total, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (src == MAP_FAILED)
        return 1;
    for (int j = 0; j < IFN_BANKS; ++j)
        memset(src + offsets[j], j + 1, lengths[j]);
    unsigned char *dst = NULL;
    ifn_check(cudaHostAlloc((void **)&dst, total, cudaHostAllocPortable));
    for (int rep = -1; rep < 5; ++rep) {
        double start = ifn_now();
        for (int j = 0; j < IFN_BANKS; ++j)
            ifn_check(cudaHostRegister(src + offsets[j], lengths[j], cudaHostRegisterPortable));
        double registered = ifn_now();
        for (int j = IFN_BANKS - 1; j >= 0; --j)
            ifn_check(cudaHostUnregister(src + offsets[j]));
        double released = ifn_now();
        printf("%d %zu %.9f %.9f", rep, total, registered - start, released - registered);
        for (int arm = 0; arm < 7; ++arm) {
            int workers = 1 << (arm < 5 ? arm : arm - 2);
            memset(dst, 0, total);
            start = ifn_now();
#pragma omp parallel for num_threads(workers) schedule(static)
            for (int j = 0; j < IFN_BANKS * (arm < 5 ? 1 : workers); ++j) {
                int bank = j % IFN_BANKS;
                size_t bytes = lengths[bank] / (arm < 5 ? 1 : workers);
                size_t begin = offsets[bank] + (j / IFN_BANKS) * bytes;
                memcpy(dst + begin, src + begin, bytes);
            }
            printf(" %.9f", ifn_now() - start);
            if (memcmp(src, dst, total))
                return 1;
        }
        putchar('\n');
    }
    ifn_check(cudaFreeHost(dst));
    return munmap(src, total) || fflush(stdout) || ferror(stdout);
}
