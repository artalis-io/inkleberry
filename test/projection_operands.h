/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Diagnostic-only immutable first-layer operands. Caller owns partial device data. */
#ifndef IFN_TEST_PROJECTION_OPERANDS_H
#define IFN_TEST_PROJECTION_OPERANDS_H
#include "engine_internal.h"
#include "sha256.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef IFN_TEST_PROJECTION_SHA256
#define IFN_TEST_PROJECTION_SHA256                                                                 \
    "81ad20afae0d028a9dacb0a6d2bba347b21b4e5c274cf8396bdee65888f612a9"
#endif
static ifn_status ifn_projection_operand_load(const char *path, ifn_cuda_c_linear_weight *out,
                                              char hash[65]) {
    if (!path || !out || out->data)
        return IFN_INVALID_ARGUMENT;
    const size_t bytes = (size_t)6552 * 2304 * 2;
    unsigned char *host = malloc(bytes);
    FILE *file = fopen(path, "rb");
    if (!host || !file) {
        ifn_status error = host ? IFN_IO : IFN_OUT_OF_MEMORY;
        free(host);
        if (file)
            fclose(file);
        return error;
    }
    int failed = fread(host, 1, bytes, file) != bytes || fgetc(file) != EOF || ferror(file);
    if (fclose(file))
        failed = 1;
    for (size_t i = 0; !failed && i < bytes; i += 2) {
        uint16_t bits = (uint16_t)host[i] | (uint16_t)host[i + 1] << 8;
        if ((bits & 0x7f80u) == 0x7f80u)
            failed = 1;
    }
    if (!failed) {
        ifn_sha256 digest;
        unsigned char sum[32];
        ifn_sha256_init(&digest);
        failed = !ifn_sha256_update(&digest, host, bytes);
        ifn_sha256_final(&digest, sum);
        ifn_sha256_hex(sum, hash);
        failed = failed || strcmp(hash, IFN_TEST_PROJECTION_SHA256);
    }
    ifn_status status = failed ? IFN_FORMAT : IFN_OK;
    if (!failed) {
        void *device = NULL;
        if (ifn_cuda_malloc(&device, bytes))
            status = IFN_GPU_ERROR;
        out->data = device;
        out->kind = 0;
        out->rows = 6552;
        out->cols = 2304;
        out->global_scale = 1;
        if (!status && ifn_cuda_memcpy_h2d(device, host, bytes))
            status = IFN_GPU_ERROR;
    }
    free(host);
    return status;
}
#endif
