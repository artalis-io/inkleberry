// SPDX-License-Identifier: Apache-2.0
// Standalone dual-device qualification. Pass seven reserved CPU IDs.
#include "../experimental/small/host/inkling2_small_decode_stage.c"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != IFN_WORKERS + 1)
        return 2;
    int cpus[IFN_WORKERS];
    for (int i = 0; i < IFN_WORKERS; ++i) {
        char *end;
        long id = strtol(argv[i + 1], &end, 10);
        if (!*argv[i + 1] || *end || id < 0 || id >= CPU_SETSIZE)
            return 2;
        cpus[i] = (int)id;
    }
    ifn_stage *s = NULL;
    int saved = cpus[3];
    cpus[3] = -1;
    if (!ifn_stage_open(&s, cpus) || s)
        return 1;
    cpus[3] = saved;
    if (ifn_stage_open(&s, cpus))
        return 1;
    size_t sizes[] = {7, IFN_CHUNK - 1, IFN_CHUNK, IFN_CHUNK * 4 + 19};
    size_t n = sizes[0] + sizes[1] + sizes[2] + sizes[3];
    unsigned char *src = malloc(n), *back = malloc(n);
    int failed = !src || !back;
    for (int d = 0; d < 2 && !failed; ++d) {
        const void *parts[4];
        size_t off = 0;
        for (int i = 0; i < 4; ++i) {
            parts[i] = src + off;
            off += sizes[i];
        }
        void *target = NULL;
        failed = ifn_stage_upload(s, d, n - 1, parts, sizes, &target) != cudaErrorInvalidValue || target;
        for (int rep = 0; rep < 32 && !failed; ++rep) {
            for (size_t i = 0; i < n; ++i)
                src[i] = (unsigned char)(i + (i >> 17) + rep + d);
            void *old = target;
            failed = ifn_stage_upload(s, d, n, parts, sizes, &target) ||
                     (old && target != old) ||
                     cudaMemcpy(back, target, n, cudaMemcpyDeviceToHost) || memcmp(src, back, n);
        }
        // Fill and wrap both slots without a per-expert stream barrier.
        // Overwrite the source immediately after every synchronous pack.
        double packing = 0;
        void *burst = NULL;
        const void *data = NULL;
        cudaEvent_t ready = NULL;
        cudaStream_t stream = NULL;
        if (!failed)
            failed = ifn_stage_pack(s, d, n, parts, sizes, &data, &ready, &packing) != cudaErrorInvalidValue ||
                     ifn_stage_reserve(s, d, SIZE_MAX) != cudaErrorInvalidValue ||
                     ifn_stage_reserve(s, d, n) ||
                     ifn_stage_reserve(s, d, n) != cudaErrorInvalidValue ||
                     ifn_stage_pack(s, d, n + 1, parts, sizes, &data, &ready, &packing) != cudaErrorInvalidValue ||
                     ifn_stage_pack(s, d, n - 1, parts, sizes, &data, &ready, &packing) != cudaErrorInvalidValue ||
                     cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ||
                     cudaMalloc(&burst, 5 * n);
        for (int j = 0; j < 5 && !failed; ++j) {
            memset(src, j + 1, n);
            failed = ifn_stage_pack(s, d, n, parts, sizes, &data, &ready, &packing) ||
                     cudaMemcpyAsync((unsigned char *)burst + j * n, data, n, cudaMemcpyHostToDevice, stream) ||
                     cudaEventRecord(ready, stream);
        }
        if (stream) {
            failed |= cudaStreamSynchronize(stream) != cudaSuccess;
            failed |= cudaStreamDestroy(stream) != cudaSuccess;
        }
        for (int j = 0; j < 5 && !failed; ++j) {
            memset(src, j + 1, n);
            failed = cudaMemcpy(back, (unsigned char *)burst + j * n, n, cudaMemcpyDeviceToHost) ||
                     memcmp(src, back, n);
        }
        if (!failed)
            failed = ifn_stage_upload(s, d, n, parts, sizes, &target) ||
                     cudaMemcpy(back, target, n, cudaMemcpyDeviceToHost) || memcmp(src, back, n);
        if (burst && cudaFree(burst))
            failed = 1;
        if (target && cudaFree(target))
            failed = 1;
    }
    free(src);
    free(back);
    failed |= ifn_stage_close(s);
    if (!failed)
        puts("Decode and pinned prefill staging passed on both devices.");
    return failed ? 1 : 0;
}
