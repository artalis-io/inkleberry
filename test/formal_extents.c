/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Canonical checked arithmetic/parser; observe the real map-close boundary. */
#define _POSIX_C_SOURCE 200809L
#include "file_map.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static unsigned ifn_extent_map_closes, ifn_extent_live_on_close;
static unsigned *ifn_extent_current_live;

static void ifn_extent_map_close(ifn_file_map *map) {
    assert(map->data && map->size);
    ifn_extent_map_closes++;
    if (ifn_extent_current_live)
        ifn_extent_live_on_close = *ifn_extent_current_live;
    ifn_file_map_close(map);
}

#define ifn_file_map_close ifn_extent_map_close
#include "../src/model/safetensors.c"
#undef ifn_file_map_close
#include "../src/core/foundation.c"

typedef struct {
    unsigned calls, fail, live;
} ifn_extent_spy;

static void *ifn_extent_allocate(void *context, size_t bytes) {
    ifn_extent_spy *s = context;
    if (++s->calls == s->fail)
        return NULL;
    void *p = malloc(bytes);
    assert(p);
    s->live++;
    return p;
}

static void ifn_extent_release(void *context, void *pointer) {
    ifn_extent_spy *s = context;
    assert(pointer && s->live);
    s->live--;
    free(pointer);
}

static ifn_options ifn_extent_options(ifn_extent_spy *s) {
    ifn_options o = IFN_OPTIONS_INIT;
    o.context = s;
    o.allocate = ifn_extent_allocate;
    o.release = ifn_extent_release;
    return o;
}

typedef struct {
    uint64_t pad, offset, end;
    size_t payload;
} ifn_extent_layout;

static const ifn_extent_layout ifn_extent_layouts[] = {{0, 0, 0, 0},
                                                       {0, 0, 1, 1},
                                                       {0, 0, 2, 2},
                                                       {0, 0, 6, 6},
                                                       {1, 1, 7, 7},
                                                       {8, 8, 32, 32},
                                                       {1, 0, 1, 2},
                                                       {0, 1, 2, 1},
                                                       {0, 2, 3, 1},
                                                       {0, 1, 0, 0},
                                                       {0, UINT64_MAX, UINT64_MAX, 0},
                                                       {0, 0, UINT64_MAX, 0},
                                                       {0, 0, 0, 1},
                                                       {0, 0, 1, 2},
                                                       {1, 1, 1, 1},
                                                       {0, 0, 4, 4}};
static const char *const ifn_extent_types[] = {"U8", "BF16", "F32", "F8_E4M3", "F64"};

static size_t ifn_extent_packet(unsigned char *buffer, unsigned type, unsigned shape,
                                unsigned layout) {
    const uint64_t m = UINT64_MAX;
    char shapes[12][192] = {"[]", "[0]", "[1]", "[2,3]"};
    (void)snprintf(shapes[4], sizeof shapes[4], "[%llu]", (unsigned long long)m);
    (void)snprintf(shapes[5], sizeof shapes[5], "[%llu,2]", (unsigned long long)m);
    (void)snprintf(shapes[6], sizeof shapes[6], "[%llu,2]", (unsigned long long)(m / 2 + 1));
    (void)snprintf(shapes[7], sizeof shapes[7], "[0,%llu]", (unsigned long long)m);
    (void)snprintf(shapes[8], sizeof shapes[8], "[%llu,0]", (unsigned long long)m);
    (void)snprintf(shapes[9], sizeof shapes[9], "[%llu,2,0]", (unsigned long long)m);
    strcpy(shapes[10], "[1,1,1,1,1,1,1,1,1]");
    (void)snprintf(shapes[11], sizeof shapes[11], "[%llu]", (unsigned long long)(m / 2 + 1));
    ifn_extent_layout l = ifn_extent_layouts[layout];
    memset(buffer, 0, 2048);
    int n = snprintf((char *)buffer + 8, 1900,
                     "{\"pad\":{\"dtype\":\"U8\",\"shape\":[%llu],\"data_offsets\":[0,%llu]},"
                     "\"main\":{\"dtype\":\"%s\",\"shape\":%s,\"data_offsets\":[%llu,%llu]}}",
                     (unsigned long long)l.pad, (unsigned long long)l.pad, ifn_extent_types[type],
                     shapes[shape], (unsigned long long)l.offset, (unsigned long long)l.end);
    assert(n > 0 && n < 1900);
    for (unsigned i = 0; i < 8; i++)
        buffer[i] = (unsigned char)((uint64_t)n >> (8 * i));
    memset(buffer + 8 + n, 0xa5, 64);
    return 8 + (size_t)n + l.payload;
}

static unsigned ifn_extent_code(ifn_status status) {
    return status == IFN_OK ? 0 : status == IFN_FORMAT ? 1 : status == IFN_OUT_OF_MEMORY ? 2 : 99;
}

static void ifn_extent_export(void) {
    const size_t values[] = {0, 1, 2, SIZE_MAX / 2, SIZE_MAX / 2 + 1, SIZE_MAX - 1, SIZE_MAX};
    printf("{\"word_max\":%zu,\"math_domain\":[", (size_t)SIZE_MAX);
    for (unsigned k = 0; k < 98; k++)
        printf("%s%u", k ? "," : "", k);
    printf("],\"math\":[");
    for (unsigned k = 0; k < 98; k++) {
        size_t out = 17;
        unsigned a = k / 14, b = k / 2 % 7, op = k % 2;
        bool ok = op ? ifn_size_mul(values[a], values[b], &out)
                     : ifn_size_add(values[a], values[b], &out);
        printf("%s[%u,%u,%zu]", k ? "," : "", k, ok, out);
    }
    printf("],\"domain\":[");
    for (unsigned k = 0; k < 960; k++)
        printf("%s%u", k ? "," : "", k);
    printf("],\"rows\":[");
    for (unsigned k = 0; k < 960; k++) {
        unsigned type = k / 192, shape = k / 16 % 12, layout = k % 16;
        unsigned char buffer[2048];
        size_t size = ifn_extent_packet(buffer, type, shape, layout);
        ifn_extent_spy spy = {0};
        ifn_options options = ifn_extent_options(&spy);
        ifn_safetensors sentinel = {0}, *f = &sentinel;
        ifn_status status = ifn_safetensors_open_memory(buffer, size, &options, &f);
        unsigned clear = status == IFN_OK || f == NULL, view = status != IFN_OK;
        if (status == IFN_OK) {
            ifn_extent_layout l = ifn_extent_layouts[layout];
            /* Never evaluate pointer arithmetic outside even the logical extent in
             * a deliberately broken parser. Admission itself remains observable. */
            if (l.end >= l.offset && l.offset <= l.payload &&
                l.end - l.offset <= l.payload - l.offset) {
                const ifn_tensor_info *info = NULL;
                const void *data = NULL;
                size_t bytes = 0;
                view = f && ifn_safetensors_count(f) == 2 &&
                       ifn_safetensors_data_bytes(f) == l.payload &&
                       ifn_safetensors_find(f, "main", 4, &info) == IFN_OK &&
                       info->offset == l.offset && info->bytes == l.end - l.offset &&
                       ifn_safetensors_data(f, 1, &data, &bytes) == IFN_OK &&
                       bytes == info->bytes && data == buffer + size - l.payload + l.offset;
                if (view)
                    for (size_t i = 0; i < bytes; i++)
                        view &= ((const unsigned char *)data)[i] == 0xa5;
            }
            ifn_safetensors_close(f);
        }
        printf("%s[%u,%u,%u,%u,%u]", k ? "," : "", k, ifn_extent_code(status), view, clear,
               spy.live == 0);
    }
    printf("],\"headers\":[");
    for (unsigned k = 0; k < 15; k++) {
        unsigned char data[16] = {0};
        data[8] = '{';
        data[9] = '}';
        size_t size = k < 10 ? k : 10;
        uint64_t h = k == 10   ? 2
                     : k == 11 ? 1
                     : k == 12 ? UINT64_MAX
                     : k == 13 ? (uint64_t)IFN_MAX_HEADER + 1
                               : 3;
        for (unsigned i = 0; i < 8; i++)
            data[i] = (unsigned char)(h >> (8 * i));
        ifn_extent_spy spy = {0};
        ifn_options o = ifn_extent_options(&spy);
        ifn_safetensors sentinel = {0}, *f = &sentinel;
        ifn_status rc = ifn_safetensors_open_memory(data, size, &o, &f);
        unsigned clear = rc == IFN_OK || !f;
        if (rc == IFN_OK)
            ifn_safetensors_close(f);
        printf("%s[%u,%u,%u,%u]", k ? "," : "", k, ifn_extent_code(rc), clear, spy.live == 0);
    }
    printf("]}\n");
}

static void ifn_extent_schedules(void) {
    unsigned char data[2048];
    size_t bytes = ifn_extent_packet(data, 0, 3, 3);
    char path[] = "/tmp/ifn-extent-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    size_t written = 0;
    while (written < bytes) {
        ssize_t n = write(fd, data + written, bytes - written);
        assert(n > 0);
        written += (size_t)n;
    }
    assert(!close(fd));
    for (unsigned mapped = 0; mapped < 2; mapped++)
        for (unsigned fail = 0; fail < 3; fail++) {
            ifn_extent_map_closes = 0;
            ifn_extent_spy spy = {0};
            spy.fail = fail;
            ifn_extent_current_live = &spy.live;
            ifn_options o = ifn_extent_options(&spy);
            ifn_safetensors *file = NULL;
            ifn_status rc = mapped ? ifn_safetensors_open(path, &o, &file)
                                   : ifn_safetensors_open_memory(data, bytes, &o, &file);
            if (fail)
                assert(rc == IFN_OUT_OF_MEMORY && !file && !spy.live);
            else {
                assert(rc == IFN_OK && file && spy.live == 2);
                const void *p = (const void *)data;
                size_t n = 99;
                assert(ifn_safetensors_data(file, 2, &p, &n) == IFN_NOT_FOUND && !p && !n);
                assert(ifn_safetensors_data(file, 1, &p, &n) == IFN_OK && n == 6);
                for (size_t i = 0; i < n; i++)
                    assert(((const unsigned char *)p)[i] == 0xa5);
                ifn_safetensors_close(file);
                assert(!spy.live);
            }
            assert(ifn_extent_map_closes == mapped);
            if (mapped)
                assert(ifn_extent_live_on_close == (fail ? 0u : 2u));
            ifn_extent_current_live = NULL;
        }
    assert(!unlink(path));
    ifn_extent_map_closes = 0;
    ifn_extent_spy missing = {0};
    ifn_options missing_options = ifn_extent_options(&missing);
    ifn_safetensors *missing_file = NULL;
    assert(ifn_safetensors_open(path, &missing_options, &missing_file) != IFN_OK);
    assert(!missing_file && !missing.calls && !missing.live && !ifn_extent_map_closes);
    bytes = ifn_extent_packet(data, 0, 2, 6); /* Individually bounded, overlapping tensors. */
    ifn_extent_spy spy = {0};
    ifn_options o = ifn_extent_options(&spy);
    ifn_safetensors *file = NULL;
    assert(ifn_safetensors_open_memory(data, bytes, &o, &file) == IFN_FORMAT && !file && !spy.live);
    ifn_safetensors_close(NULL);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_extent_export();
        return 0;
    }
    ifn_extent_schedules();
    puts("Artifact memory/mapping admission, allocation rollback and bounded access passed");
    return 0;
}
