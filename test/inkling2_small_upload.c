/* SPDX-License-Identifier: Apache-2.0
 * Two independent CUDA copy streams. Replay only B4 decode miss traffic.
 * Source selection comes from the trace. All payloads here are synthetic. */
#include <cuda_runtime_api.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { IFN_LAYERS = 48, IFN_STEPS = 127, IFN_COHORTS = 6, IFN_MAX = 32 };
enum { IFN_PAGEABLE, IFN_FIRST, IFN_TRAINED, IFN_PINNED, IFN_ARMS };
typedef struct {
    unsigned count;
    unsigned masks[IFN_MAX];
} ifn_upload_group;

static ifn_upload_group ifn_groups[IFN_COHORTS * IFN_STEPS * IFN_LAYERS];

static void ifn_check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(status));
        exit(1);
    }
}

static int ifn_read(void) {
    for (unsigned i = 0; i < sizeof ifn_groups / sizeof *ifn_groups; ++i) {
        unsigned index;
        ifn_upload_group *g = &ifn_groups[i];
        if (scanf("%u%u", &index, &g->count) != 2 || index != i || g->count > IFN_MAX)
            return 0;
        for (unsigned j = 0; j < g->count; ++j)
            if (scanf("%u", &g->masks[j]) != 1 || g->masks[j] > 7)
                return 0;
    }
    char extra;
    return scanf(" %c", &extra) == EOF && !ferror(stdin);
}

int main(void) {
    if (!ifn_read())
        return 2;
    const size_t slot = 32u << 20;
    const size_t bytes = slot * IFN_MAX;
    puts("repeat,cohort,step,arm,seconds");
#pragma omp parallel num_threads(2)
    {
        if (omp_get_num_threads() != 2)
            exit(1);
        const int gpu = omp_get_thread_num();
        ifn_check(cudaSetDevice(gpu));
        cudaStream_t stream;
        ifn_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        unsigned char *device, *sources[2];
        ifn_check(cudaMalloc((void **)&device, bytes));
        ifn_check(cudaHostAlloc((void **)&sources[1], bytes, cudaHostAllocPortable));
        sources[0] = malloc(bytes);
        if (!sources[0])
            exit(1);
        memset(sources[0], 0x55, bytes);
        memset(sources[1], 0xaa, bytes);
        unsigned cursor = 0;
        for (int rep = -1; rep < 6; ++rep) {
            for (int c = 0; c < IFN_COHORTS; ++c) {
                for (int s = 0; s < IFN_STEPS; s += 16) {
                    const int base = (c * IFN_STEPS + s) * IFN_LAYERS;
                    for (int k = 0; k < IFN_ARMS; ++k) {
                        const int arm = (rep + 1 + c + s/16 + k) % IFN_ARMS;
#pragma omp barrier
                        const double start = omp_get_wtime();
                        for (int layer = 0; layer < IFN_LAYERS; ++layer) {
                            const ifn_upload_group *g = &ifn_groups[base + layer];
                            if (!g->count)
                                continue;
                            const size_t elements = 4608u * 4608u;
                            const size_t data = elements / (layer < 40 ? 2 : 1);
                            const size_t scale = elements / (layer < 40 ? 16 : 32);
                            const size_t parts[] = {data, scale, data/2, scale/2};
                            int pending = 0;
                            for (unsigned j = 0; j < g->count; ++j) {
                                unsigned mask = g->masks[j];
                                if ((mask & 1u) != (unsigned)gpu)
                                    continue;
                                int pin = arm == IFN_PINNED || (arm != IFN_PAGEABLE && (mask & (1u << arm)));
                                size_t offset = slot * (cursor++ % IFN_MAX);
                                for (int part = 0; part < 4; ++part) {
                                    ifn_check(cudaMemcpyAsync(device + offset, sources[pin] + offset,
                                              parts[part], cudaMemcpyHostToDevice, stream));
                                    offset += parts[part];
                                }
                                pending = 1;
                            }
                            if (pending)
                                ifn_check(cudaStreamSynchronize(stream));
#pragma omp barrier
                        }
                        if (!gpu)
                            printf("%d,%d,%d,%d,%.9f\n", rep, c, s, arm, omp_get_wtime() - start);
                    }
                }
            }
            if (!gpu)
                fflush(stdout);
        }
        ifn_check(cudaStreamDestroy(stream));
        ifn_check(cudaFree(device));
        ifn_check(cudaFreeHost(sources[1]));
        free(sources[0]);
    }
    return ferror(stdout) ? 1 : 0;
}
