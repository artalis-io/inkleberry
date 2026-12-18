/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "small/small_checkpoint.h"
#include "small/plan.h"
#include "filesystem.h"
#include "sha256.h"

#define IFN_CHECK(test)                                                                            \
    do {                                                                                           \
        if (!(test)) {                                                                             \
            fprintf(stderr, "line %d: %s\n", __LINE__, #test);                                     \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct {
    unsigned fail, depth, bad;
    size_t bytes[IFN_SMALL_RESOURCES];
} ifn_trial;

static ifn_status ifn_claim(void *ctx, unsigned key, size_t n) {
    ifn_trial *t = ctx;
    if (key != t->depth || !n)
        t->bad++;
    if (key == t->fail)
        return IFN_OUT_OF_MEMORY;
    t->bytes[t->depth++] = n;
    return IFN_OK;
}

static void ifn_release_charge(void *ctx, unsigned key, size_t n) {
    ifn_trial *t = ctx;
    if (!t->depth || --t->depth != key || t->bytes[key] != n)
        t->bad++;
}

static int ifn_check_plan(void) {
    const size_t mib = 1024 * 1024;
    ifn_small_limits max = {SIZE_MAX, SIZE_MAX, {SIZE_MAX, SIZE_MAX}};
    ifn_small_requirements r = {
        8192,
        4 * mib,
        128 * mib,
        16 * mib,
        {{32, 0, 512 * mib, 64 * mib, 128 * mib}, {32, 32, 768 * mib, 32 * mib, 128 * mib}}};
    ifn_small_plan p;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_OK);
    IFN_CHECK(p.kv == 1536 * mib && p.convolution == 6488064);
    IFN_CHECK(p.expert_bytes[0] == 32 * 17915904);
    IFN_CHECK(p.expert_bytes[1] == 32 * (17915904 + 32845824));
    IFN_CHECK(p.peak.host == 148 * mib && p.peak.pinned == 16 * mib);
    IFN_CHECK(p.full_host_cache == UINT64_C(376090779648));
    ifn_small_limits limit = p.peak;
    IFN_CHECK(ifn_small_plan_build(&r, &limit, &p) == IFN_OK);
    size_t *fields[] = {&limit.host, &limit.pinned, &limit.device[0], &limit.device[1]};
    for (unsigned i = 0; i < 4; i++) {
        (*fields[i])--;
        IFN_CHECK(ifn_small_plan_build(&r, &limit, &p) == IFN_LIMIT);
        IFN_CHECK(!p.peak.host && !p.peak.device[0] && !p.peak.device[1]);
        (*fields[i])++;
    }
    r.device[0].nvfp4_slots = 7;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.device[0].nvfp4_slots = 8;
    r.device[1].mxfp8_slots = 0;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.device[1].mxfp8_slots = 8;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_OK);
    r.context = 32769;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.context = 32768;
    r.device[0].mxfp8_slots = 1;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.device[0].mxfp8_slots = 0;
    r.device[1].vendor_reserve = 0;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_INVALID_ARGUMENT);
    r.device[1].vendor_reserve = SIZE_MAX;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.device[1].vendor_reserve = mib;
    r.host_fixed = SIZE_MAX;
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_LIMIT);
    r.host_fixed = mib;
    r.host_cache = UINT64_C(376090779648);
    IFN_CHECK(ifn_small_plan_build(&r, &max, &p) == IFN_OK);
    for (unsigned fail = 0; fail <= IFN_SMALL_RESOURCES; fail++) {
        ifn_trial trial = {.fail = fail};
        ifn_small_budget b = {&trial, ifn_claim, ifn_release_charge};
        ifn_small_reservation res = {0};
        if (fail < IFN_SMALL_RESOURCES) {
            IFN_CHECK(ifn_small_reserve(&p, &b, &res) == IFN_OUT_OF_MEMORY);
            IFN_CHECK(!trial.depth && !trial.bad && !res.held);
            trial.fail = IFN_SMALL_RESOURCES;
        }
        IFN_CHECK(ifn_small_reserve(&p, &b, &res) == IFN_OK);
        IFN_CHECK(ifn_small_reserve(&p, &b, &res) == IFN_BUSY);
        IFN_CHECK(trial.depth == IFN_SMALL_RESOURCES);
        ifn_small_unreserve(&res);
        ifn_small_unreserve(&res);
        IFN_CHECK(!trial.depth && !trial.bad && !res.held);
    }
    return 0;
}

static void *ifn_fail_alloc(void *ctx, size_t bytes) {
    ifn_trial *t = ctx;
    if (t->depth == t->fail)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        t->depth++;
    return p;
}

static void ifn_free_alloc(void *ctx, void *p) {
    ifn_trial *t = ctx;
    if (p)
        t->depth--;
    free(p);
}

static int ifn_check_file(int malformed) {
    char path[512], hex[65];
    unsigned char hash[32];
    unsigned char file[] =
        "\0\0\0\0\0\0\0\0{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}x";
    file[0] = (unsigned char)(sizeof file - 10);
    if (malformed)
        file[sizeof file - 6] = '2';
    int fd = ifn_test_temp(path, sizeof path);
    IFN_CHECK(fd >= 0);
    IFN_CHECK(ifn_test_write(fd, file, sizeof file - 1) == (int)sizeof file - 1);
    IFN_CHECK(!ifn_test_close(fd));
    IFN_CHECK(ifn_sha256_hash(file, sizeof file - 1, hash));
    ifn_sha256_hex(hash, hex);
    const char *name = strrchr(path, '/');
    IFN_CHECK(name != NULL);
    ifn_small_pin pin = {name + 1, sizeof file - 1, hex, 1};
    char root[512];
    memcpy(root, path, (size_t)(name - path));
    root[name - path] = 0;
    ifn_small_inventory row;
    ifn_status status = ifn_small_verify_file(root, &pin, NULL, &row);
    IFN_CHECK(status == (malformed ? IFN_FORMAT : IFN_OK));
    if (!malformed) {
        IFN_CHECK(row.tensors == 1 && row.payload == 1);
        for (unsigned i = 0; i < 2; ++i) {
            ifn_trial t = {.fail = i};
            ifn_options options = IFN_OPTIONS_INIT;
            options.context = &t;
            options.allocate = ifn_fail_alloc;
            options.release = ifn_free_alloc;
            IFN_CHECK(ifn_small_verify_file(root, &pin, &options, &row) == IFN_OUT_OF_MEMORY);
            IFN_CHECK(!t.depth && !row.payload);
        }
        hex[0] = hex[0] == '0' ? '1' : '0';
        IFN_CHECK(ifn_small_verify_file(root, &pin, NULL, &row) == IFN_FORMAT);
        pin.bytes++;
        IFN_CHECK(ifn_small_verify_file(root, &pin, NULL, &row) == IFN_FORMAT);
    }
    IFN_CHECK(!ifn_test_remove(path));
    IFN_CHECK(ifn_small_verify_file(root, &pin, NULL, &row) == IFN_IO);
    return 0;
}

int main(void) {
    IFN_CHECK(!ifn_check_plan());
    IFN_CHECK(!ifn_check_file(0));
    IFN_CHECK(!ifn_check_file(1));
    puts("Small P0: shard validation, asymmetric budgets, exact fit and rollback passed");
    return 0;
}
