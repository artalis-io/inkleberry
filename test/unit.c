/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "internal.h"
#include "expert_storage.h"
#include "tensor_binding.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "filesystem.h"
#define IFN_UNIT_LOCAL_CHECK(x)                                                                    \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #x, ifn_last_error());                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct {
    size_t calls, fail_at, live;
} ifn_unit_local_faults;

static void *ifn_unit_local_allocate(void *context, size_t bytes) {
    ifn_unit_local_faults *f = context;
    if (f->calls++ == f->fail_at)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        f->live++;
    return p;
}

static void ifn_unit_local_release(void *context, void *p) {
    ifn_unit_local_faults *f = context;
    if (p)
        f->live--;
    free(p);
}

static size_t ifn_unit_local_fixture(unsigned char *out, const char *header, size_t payload) {
    size_t n = strlen(header);
    for (unsigned i = 0; i < 8; i++)
        out[i] = (unsigned char)((uint64_t)n >> (8 * i));
    memcpy(out + 8, header, n);
    memset(out + 8 + n, 0x42, payload);
    return 8 + n + payload;
}

static int ifn_unit_local_storage(void) {
    ifn_expert_storage storage;
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_NVFP4, 3, 5, 64, &storage) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(storage.weights.dtype == IFN_U8 && storage.weights.columns == 32 &&
                         storage.weights.stride == 160 && storage.weights.bytes == 480);
    IFN_UNIT_LOCAL_CHECK(storage.scales.dtype == IFN_F8_E4M3 && storage.scales.columns == 4 &&
                         storage.scales.stride == 20 && storage.scales.bytes == 60 &&
                         storage.amax_bytes == 12 && storage.denominator_bytes == 4);
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_MXFP8, 3, 5, 64, &storage) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(storage.weights.dtype == IFN_F8_E4M3 && storage.weights.bytes == 960 &&
                         storage.scales.dtype == IFN_U8 && storage.scales.stride == 10 &&
                         storage.scales.bytes == 30 && !storage.amax_bytes &&
                         !storage.denominator_bytes);
    /* Aggregating two short rows must never manufacture one complete block. */
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_MXFP8, 1, 2, 16, &storage) ==
                         IFN_FORMAT);
    IFN_UNIT_LOCAL_CHECK(!storage.weights.bytes && !storage.scales.bytes);
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_NVFP4, SIZE_MAX, 2, 16, &storage) ==
                         IFN_LIMIT);
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_MXFP8, 1, SIZE_MAX, 32, &storage) ==
                         IFN_LIMIT);
    IFN_UNIT_LOCAL_CHECK(ifn_expert_storage_plan(IFN_STORAGE_NVFP4, 1, 0, 16, &storage) ==
                         IFN_INVALID_ARGUMENT);
    return 0;
}

static int ifn_unit_local_shards(void) {
    unsigned char first[256], second[256];
    size_t a = ifn_unit_local_fixture(
        first, "{\"bank\":{\"dtype\":\"U8\",\"shape\":[2,3],\"data_offsets\":[0,6]}}", 6);
    size_t b = ifn_unit_local_fixture(
        second,
        "{\"scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,1],\"data_offsets\":[0,2]},"
        "\"gain\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[2,6]}}",
        6);
    ifn_safetensors *shards[2] = {0};
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(first, a, NULL, &shards[0]) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(second, b, NULL, &shards[1]) == IFN_OK);
    ifn_tensor_binding view;
    const uint64_t bank[] = {2, 3}, transpose[] = {3, 2}, scale[] = {2, 1};
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "bank", IFN_U8, 2, bank, &view) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(view.shard == 0 && view.info->bytes == 6 && view.data == first + a - 6);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "scale", IFN_F8_E4M3, 2, scale, &view) ==
                         IFN_OK);
    IFN_UNIT_LOCAL_CHECK(view.shard == 1 && view.info->bytes == 2 && view.data == second + b - 6);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "gain", IFN_F32, 0, NULL, &view) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(view.shard == 1 && view.data == second + b - 4);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 1, "scale", IFN_F8_E4M3, 2, scale, &view) ==
                         IFN_NOT_FOUND);
    IFN_UNIT_LOCAL_CHECK(!view.info && !view.data && !view.shard);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "scale", IFN_U8, 2, scale, &view) ==
                         IFN_FORMAT);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "bank", IFN_U8, 2, transpose, &view) ==
                         IFN_FORMAT);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "bank", IFN_U8, 1, bank, &view) == IFN_FORMAT);
    ifn_safetensors_close(shards[1]);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(first, a, NULL, &shards[1]) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "bank", IFN_U8, 2, bank, &view) == IFN_FORMAT);
    IFN_UNIT_LOCAL_CHECK(!view.info && !view.data);
    ifn_safetensors_close(shards[1]);
    shards[1] = NULL;
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 2, "bank", IFN_U8, 2, bank, &view) ==
                         IFN_INVALID_ARGUMENT);
    IFN_UNIT_LOCAL_CHECK(ifn_tensor_bind(shards, 1, "bank", IFN_U8, 2, bank, &view) == IFN_OK);
    ifn_safetensors_close(shards[0]);
    return 0;
}

int main(void) {
    IFN_UNIT_LOCAL_CHECK(!ifn_unit_local_storage());
    IFN_UNIT_LOCAL_CHECK(!ifn_unit_local_shards());
    size_t n;
    IFN_UNIT_LOCAL_CHECK(ifn_size_add(1, 2, &n) && n == 3);
    IFN_UNIT_LOCAL_CHECK(!ifn_size_add(SIZE_MAX, 1, &n));
    IFN_UNIT_LOCAL_CHECK(!ifn_size_mul(SIZE_MAX, 2, &n));
    IFN_UNIT_LOCAL_CHECK(ifn_size_mul(SIZE_MAX, 0, &n) && n == 0);
    IFN_UNIT_LOCAL_CHECK(ifn_size_align(257, 256, &n) && n == 512);
    IFN_UNIT_LOCAL_CHECK(!ifn_size_align(SIZE_MAX, 256, &n));
    IFN_UNIT_LOCAL_CHECK(!ifn_size_align(1, 3, &n));
    IFN_UNIT_LOCAL_CHECK(!ifn_size_align(1, 0, &n));
    IFN_UNIT_LOCAL_CHECK(!ifn_size_add(0, 0, NULL));
    unsigned char bytes[2048];
    n = ifn_unit_local_fixture(
        bytes, "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}", 4);
    ifn_safetensors *file = NULL;
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(bytes, n, NULL, &file) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_count(file) == 1 && ifn_safetensors_data_bytes(file) == 4);
    const ifn_tensor_info *info = NULL;
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_find(file, "a", 1, &info) == IFN_OK);
    IFN_UNIT_LOCAL_CHECK(info->dtype == IFN_BF16 && info->rank == 1 && info->shape[0] == 2);
    const void *data = NULL;
    size_t size = 0;
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_data(file, 0, &data, &size) == IFN_OK && size == 4);
    IFN_UNIT_LOCAL_CHECK(!memcmp(data, "BBBB", 4));
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_find(file, "no", 2, &info) == IFN_NOT_FOUND && !info);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_at(file, 0, &info) == IFN_OK && !ifn_last_error()[0]);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_find(file, "a\0b", 3, &info) == IFN_INVALID_ARGUMENT &&
                         !info);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_data(file, 99, &data, &size) == IFN_NOT_FOUND && !data &&
                         !size);
    ifn_safetensors_close(file);
    ifn_safetensors_close(NULL);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_count(NULL) == 0 && ifn_safetensors_data_bytes(NULL) == 0);
    ifn_options options = IFN_OPTIONS_INIT;
    options.api_version++;
    file = (ifn_safetensors *)(uintptr_t)1;
    IFN_UNIT_LOCAL_CHECK(
        ifn_safetensors_open_memory(bytes, n, &options, &file) == IFN_INVALID_ARGUMENT && !file);
    options = (ifn_options)IFN_OPTIONS_INIT;
    options.struct_size = 0;
    IFN_UNIT_LOCAL_CHECK(
        ifn_safetensors_open_memory(bytes, n, &options, &file) == IFN_INVALID_ARGUMENT && !file);
    options = (ifn_options)IFN_OPTIONS_INIT;
    options.allocate = ifn_unit_local_allocate;
    IFN_UNIT_LOCAL_CHECK(
        ifn_safetensors_open_memory(bytes, n, &options, &file) == IFN_INVALID_ARGUMENT && !file);
    IFN_UNIT_LOCAL_CHECK(
        ifn_safetensors_open_memory(NULL, 0, NULL, &file) == IFN_INVALID_ARGUMENT && !file);
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(bytes, n, NULL, NULL) == IFN_INVALID_ARGUMENT);
    /* Every allocator site, both memory and mapped-file entrypoints. */
    char path[512];
    int fd = ifn_test_temp(path, sizeof path);
    IFN_UNIT_LOCAL_CHECK(fd >= 0 && ifn_test_write(fd, bytes, n) == (int)n && !ifn_test_close(fd));
    for (size_t fail = 0; fail < 4; fail++) {
        for (int mapped = 0; mapped < 2; mapped++) {
            ifn_unit_local_faults f = {0, fail, 0};
            options = (ifn_options)IFN_OPTIONS_INIT;
            options.allocate = ifn_unit_local_allocate;
            options.release = ifn_unit_local_release;
            options.context = &f;
            ifn_status status = mapped ? ifn_safetensors_open(path, &options, &file)
                                       : ifn_safetensors_open_memory(bytes, n, &options, &file);
            size_t allocations = 2;
#ifdef _WIN32
            allocations += (size_t)mapped;
#endif
            IFN_UNIT_LOCAL_CHECK(status ==
                                 (ifn_status)(fail < allocations ? IFN_OUT_OF_MEMORY : IFN_OK));
            if (status == IFN_OK)
                IFN_UNIT_LOCAL_CHECK(file && f.live == 2);
            else
                IFN_UNIT_LOCAL_CHECK(!file && !f.live);
            ifn_safetensors_close(file);
            IFN_UNIT_LOCAL_CHECK(!f.live);
        }
    }
    IFN_UNIT_LOCAL_CHECK(!ifn_test_remove(path));
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open(path, NULL, &file) == IFN_IO && !file);
    /* Failed parse releases both owned allocations. */
    ifn_unit_local_faults f = {0, SIZE_MAX, 0};
    options = (ifn_options)IFN_OPTIONS_INIT;
    options.allocate = ifn_unit_local_allocate;
    options.release = ifn_unit_local_release;
    options.context = &f;
    bytes[8] = '[';
    IFN_UNIT_LOCAL_CHECK(ifn_safetensors_open_memory(bytes, n, &options, &file) == IFN_FORMAT &&
                         !file && !f.live);
    IFN_UNIT_LOCAL_CHECK(ifn_status_string(999) && ifn_version());
    puts("host API, checked arithmetic, ownership and allocation failure tests passed");
    return 0;
}
