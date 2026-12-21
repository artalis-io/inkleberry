/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "../experimental/small/host/inkling2_small_handoff.h"

#include <cuda_runtime_api.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static int ifn_small_cuda_ok(cudaError_t status, const char *operation) {
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return 0;
}

static double ifn_small_seconds(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec + 1e-9 * (double)time.tv_nsec;
}

static int ifn_small_bandwidth(void) {
    const size_t bytes = 64u << 20;

    enum { IFN_SMALL_COPIES = 128 };

    void *host[2] = {NULL, NULL}, *device[2] = {NULL, NULL};
    cudaStream_t streams[2] = {NULL, NULL};
    double rates[3];
    int result = 1;
    for (int gpu = 0; gpu < 2; ++gpu) {
        if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select GPU") ||
            !ifn_small_cuda_ok(cudaHostAlloc(&host[gpu], bytes, cudaHostAllocPortable),
                               "allocate pinned source") ||
            !ifn_small_cuda_ok(cudaMalloc(&device[gpu], bytes), "allocate destination") ||
            !ifn_small_cuda_ok(cudaStreamCreateWithFlags(&streams[gpu], cudaStreamNonBlocking),
                               "create copy stream"))
            goto done;
        memset(host[gpu], gpu + 1, bytes);
        if (!ifn_small_cuda_ok(cudaMemcpy(device[gpu], host[gpu], bytes, cudaMemcpyHostToDevice),
                               "warm copy"))
            goto done;
    }
    for (int mode = 0; mode < 3; ++mode) {
        const int first = mode == 1, end = mode == 0 ? 1 : 2;
        const double start = ifn_small_seconds();
        for (int repeat = 0; repeat < IFN_SMALL_COPIES; ++repeat) {
            for (int gpu = first; gpu < end; ++gpu) {
                if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select copy GPU") ||
                    !ifn_small_cuda_ok(cudaMemcpyAsync(device[gpu], host[gpu], bytes,
                                                       cudaMemcpyHostToDevice, streams[gpu]),
                                       "queue pinned copy"))
                    goto done;
            }
        }
        for (int gpu = first; gpu < end; ++gpu) {
            if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select GPU for synchronization") ||
                !ifn_small_cuda_ok(cudaStreamSynchronize(streams[gpu]), "complete pinned copies"))
                goto done;
        }
        rates[mode] = (double)(end - first) * IFN_SMALL_COPIES * bytes /
                      ((ifn_small_seconds() - start) * (1u << 30));
    }
    for (int gpu = 0; gpu < 2; ++gpu) {
        unsigned char value = 0;
        if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select verification GPU") ||
            !ifn_small_cuda_ok(cudaMemcpy(&value, device[gpu], 1, cudaMemcpyDeviceToHost),
                               "verify copy byte") ||
            value != (unsigned char)(gpu + 1))
            goto done;
    }
    printf("{\"bytes_per_copy\":%zu,\"copies_per_gpu\":%d,\"gpu0_gib_s\":%.3f,"
           "\"gpu1_gib_s\":%.3f,\"dual_aggregate_gib_s\":%.3f}\n",
           bytes, IFN_SMALL_COPIES, rates[0], rates[1], rates[2]);
    result = 0;
done:
    for (int gpu = 0; gpu < 2; ++gpu) {
        if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select GPU for cleanup")) {
            result = 1;
            continue;
        }
        if (streams[gpu] &&
            (!ifn_small_cuda_ok(cudaStreamSynchronize(streams[gpu]), "drain copy stream") ||
             !ifn_small_cuda_ok(cudaStreamDestroy(streams[gpu]), "destroy copy stream")))
            result = 1;
        if (device[gpu] && !ifn_small_cuda_ok(cudaFree(device[gpu]), "free destination"))
            result = 1;
        if (host[gpu] && !ifn_small_cuda_ok(cudaFreeHost(host[gpu]), "free pinned source"))
            result = 1;
    }
    return result;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bandwidth"))
        return ifn_small_bandwidth();
    if (argc != 2 || (strcmp(argv[1], "--p2p") && strcmp(argv[1], "--staged") &&
                      strcmp(argv[1], "--unmapped"))) {
        fputs("usage: small-handoff --p2p|--unmapped|--staged|--bandwidth (reserved CUDA devices 0 and 1)\n",
              stderr);
        return 2;
    }
    const int mapped = !strcmp(argv[1], "--p2p");
    const int peer = mapped || !strcmp(argv[1], "--unmapped");
    const size_t bytes = ifn_small_handoff_bytes(IFN_SMALL_HALF);

    enum { IFN_SMALL_REPETITIONS = 1000 };

    void *device[2] = {NULL, NULL};
    unsigned char *staging = NULL;
    unsigned char expected[sizeof(ifn_small_frame)], returned[sizeof(ifn_small_frame)];
    int result = 1, capable = 0;
    for (size_t i = 0; i < bytes; ++i)
        expected[i] = (unsigned char)((i * 137 + i / 251) & 255);
    if (peer &&
        (!ifn_small_cuda_ok(cudaDeviceCanAccessPeer(&capable, 1, 0), "peer query") || !capable)) {
        fputs("Device 1 cannot directly access device 0\n", stderr);
        return 2;
    }
    for (int gpu = 0; gpu < 2; ++gpu) {
        if (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select device") ||
            !ifn_small_cuda_ok(cudaMalloc(&device[gpu], bytes), "allocate handoff"))
            goto done;
    }
    if (peer) {
        if (mapped && !ifn_small_cuda_ok(cudaDeviceEnablePeerAccess(0, 0), "enable peer access"))
            goto done;
    } else if (!ifn_small_cuda_ok(cudaMallocHost((void **)&staging, bytes),
                                  "allocate pinned handoff")) {
        goto done;
    }
    if (!ifn_small_cuda_ok(cudaSetDevice(0), "select source") ||
        !ifn_small_cuda_ok(cudaMemcpy(device[0], expected, bytes, cudaMemcpyHostToDevice),
                           "seed source"))
        goto done;
    const double start = ifn_small_seconds();
    for (int iteration = 0; iteration < IFN_SMALL_REPETITIONS; ++iteration) {
        if (peer) {
            if (!ifn_small_cuda_ok(cudaSetDevice(1), "select destination") ||
                !ifn_small_cuda_ok(cudaMemcpyPeer(device[1], 1, device[0], 0, bytes),
                                   "peer handoff") ||
                !ifn_small_cuda_ok(cudaDeviceSynchronize(), "complete peer handoff"))
                goto done;
        } else {
            if (!ifn_small_cuda_ok(cudaSetDevice(0), "select source") ||
                !ifn_small_cuda_ok(cudaMemcpy(staging, device[0], bytes, cudaMemcpyDeviceToHost),
                                   "read source") ||
                !ifn_small_cuda_ok(cudaSetDevice(1), "select destination") ||
                !ifn_small_cuda_ok(cudaMemcpy(device[1], staging, bytes, cudaMemcpyHostToDevice),
                                   "write destination") ||
                !ifn_small_cuda_ok(cudaDeviceSynchronize(), "complete staged handoff"))
                goto done;
        }
    }
    const double elapsed = ifn_small_seconds() - start;
    if (!ifn_small_cuda_ok(cudaMemcpy(returned, device[1], bytes, cudaMemcpyDeviceToHost),
                           "read destination"))
        goto done;
    if (memcmp(expected, returned, bytes)) {
        fputs("Handoff payload differed\n", stderr);
        goto done;
    }
    printf("{\"mode\":\"%s\",\"bytes\":%zu,\"copies\":%d,\"mean_us\":%.3f}\n",
           argv[1] + 2, bytes, IFN_SMALL_REPETITIONS,
           elapsed * 1e6 / IFN_SMALL_REPETITIONS);
    result = 0;
done:
    if (staging && !ifn_small_cuda_ok(cudaFreeHost(staging), "free pinned handoff"))
        result = 1;
    for (int gpu = 0; gpu < 2; ++gpu) {
        if (device[gpu] && (!ifn_small_cuda_ok(cudaSetDevice(gpu), "select device for cleanup") ||
                            !ifn_small_cuda_ok(cudaFree(device[gpu]), "free handoff")))
            result = 1;
    }
    return result;
}
