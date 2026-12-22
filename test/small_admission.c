/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include "small/small_checkpoint.h"
#include "small/plan.h"
#include "small/state.h"
#include "small/quant.h"
#include "small/greedy.h"
#include "small/mapped.h"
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
    IFN_CHECK(IFN_SMALL_NVFP4_LAYER(0) && IFN_SMALL_NVFP4_LAYER(39));
    IFN_CHECK(!IFN_SMALL_NVFP4_LAYER(40) && !IFN_SMALL_NVFP4_LAYER(47));
    const size_t mib = 1024 * 1024;
    ifn_small_state_bytes state = {1, 2, 3};
    IFN_CHECK(!ifn_small_plan_state(SIZE_MAX, &state));
    IFN_CHECK(state.kv == 1 && state.convolution == 2 && state.scratch == 3);
    IFN_CHECK(ifn_small_plan_state(8193, &state));
    IFN_CHECK(state.kv == 1536 * mib + 196608 && state.convolution == 6488064 &&
              state.scratch == 261783552 + 24576);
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
    IFN_CHECK(p.attention_scratch == 261783552);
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
    /* The striped profile may route all 192 local experts in one window,
     * including MXFP8 on the first device. The layer split stays 24/24. */
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &max, &p) == IFN_LIMIT);
    for (unsigned i = 0; i < 2; i++) {
        r.device[i].nvfp4_slots = 192;
        r.device[i].mxfp8_slots = 192;
    }
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &max, &p) == IFN_OK);
    IFN_CHECK(p.expert_bytes[0] == 192ull * (17915904 + 32845824));
    IFN_CHECK(p.expert_bytes[0] == p.expert_bytes[1]);
    limit = p.peak;
    ifn_small_plan pair;
    const size_t slot = 32 * mib;
    IFN_CHECK(ifn_small_plan_striped(&r, 2, slot, &max, &pair) == IFN_OK);
    IFN_CHECK(pair.peak.pinned == p.peak.pinned + 4 * slot &&
              pair.peak.host == p.peak.host + 4 * slot);
    for (unsigned g = 0; g < 2; ++g) {
        IFN_CHECK(pair.peak.device[g] ==
                  p.peak.device[g] + p.kv + p.convolution + p.attention_scratch);
        IFN_CHECK(pair.expert_bytes[g] == p.expert_bytes[g]);
        IFN_CHECK(pair.slots[g][0] * pair.stride[0] + pair.slots[g][1] * pair.stride[1] ==
                  p.expert_bytes[g]);
    }
    for (unsigned i = 0; i < 4; ++i) {
        ifn_small_limits live = pair.peak;
        size_t *field[] = {&live.host, &live.pinned, &live.device[0], &live.device[1]};
        --*field[i];
        IFN_CHECK(ifn_small_plan_check(&pair, &live) == IFN_LIMIT);
        IFN_CHECK(ifn_small_plan_check(&pair, &pair.peak) == IFN_OK);
        ifn_small_plan rejected;
        IFN_CHECK(ifn_small_plan_striped(&r, 2, slot, &live, &rejected) == IFN_LIMIT &&
                  !rejected.peak.host);
    }
    IFN_CHECK(ifn_small_plan_striped(&r, 2, SIZE_MAX, &max, &pair) == IFN_LIMIT);
    IFN_CHECK(ifn_small_plan_striped(&r, 1, slot, &max, &pair) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_small_plan_striped(&r, 3, 0, &max, &pair) == IFN_INVALID_ARGUMENT);
    limit.device[1]--;
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &limit, &p) == IFN_LIMIT && p.peak.host == 0);
    r.device[0].mxfp8_slots = 191;
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &max, &p) == IFN_LIMIT);
    r.device[0].mxfp8_slots = 1537;
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &max, &p) == IFN_LIMIT);
    r.device[0].mxfp8_slots = 1536;
    IFN_CHECK(ifn_small_plan_striped(&r, 1, 0, &max, &p) == IFN_OK);
    ifn_small_plan solo, wide;
    IFN_CHECK(ifn_small_plan_persistent(8192, 1, false, &solo) == IFN_OK);
    IFN_CHECK(ifn_small_plan_persistent(8192, 2, true, &pair) == IFN_OK);
    IFN_CHECK(ifn_small_plan_persistent(21800, 2, true, &wide) == IFN_OK);
    IFN_CHECK(solo.context == 8704 && solo.lanes == 1 && !solo.staging_slot);
    IFN_CHECK(pair.context == solo.context && pair.lanes == 2 && pair.staging_slot == slot);
    IFN_CHECK(pair.peak.pinned == 144 * mib && pair.peak.host == (8192 + 144) * mib);
    IFN_CHECK(wide.context == 22312 && wide.peak.host == (9216 + 144) * mib);
    for (unsigned g = 0; g < 2; ++g) {
        IFN_CHECK(pair.expert_bytes[g] == solo.expert_bytes[g]);
        IFN_CHECK(pair.peak.device[g] ==
                  solo.peak.device[g] + solo.kv + solo.convolution + solo.attention_scratch);
        IFN_CHECK(wide.expert_bytes[g] < pair.expert_bytes[g] && wide.kv > pair.kv);
    }
    IFN_CHECK(ifn_small_plan_persistent(8193, 2, true, &wide) == IFN_INVALID_ARGUMENT &&
              !wide.context);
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

typedef struct {
    int calls, fail_at, retired;
} ifn_fake;

static ifn_status ifn_eval(void *owner, const int *in, size_t n, int *id) {
    ifn_fake *f = owner;
    if (++f->calls == f->fail_at)
        return IFN_GPU_ERROR;
    *id = in[n - 1] + 1;
    return IFN_OK;
}

static ifn_status ifn_reset(void *owner) {
    ifn_fake *f = owner;
    f->retired++;
    return f->fail_at == -1 ? IFN_GPU_ERROR : IFN_OK;
}

static int ifn_check_greedy(void) {
    int prompt[] = {1, 2}, output[3];
    ifn_fake f = {0};
    ifn_small_greedy w = {&f, 2, 3, 4, 10, ifn_eval, ifn_reset, false, false};
    ifn_small_request r = {prompt, 2, output, 3};
    IFN_CHECK(ifn_small_generate(&w, &r) == IFN_LIMIT && !w.poisoned && !f.calls);
    r.count = 2;
    prompt[1] = 10;
    IFN_CHECK(ifn_small_generate(&w, &r) == IFN_INVALID_ARGUMENT && !f.calls);
    prompt[1] = 2;
    w.busy = true;
    IFN_CHECK(ifn_small_generate(&w, &r) == IFN_BUSY && !f.calls);
    w.busy = false;
    for (int i = 1; i <= 2; i++) {
        IFN_CHECK(ifn_small_generate(&w, &r) == IFN_OK && output[0] == 3 && output[1] == 4);
        IFN_CHECK(f.calls == 2 * i && f.retired == i && !w.busy);
    }
    for (int i = -1; i <= 2; i++) {
        if (!i)
            continue;
        f = (ifn_fake){.fail_at = i};
        ifn_small_greedy trial = w;
        IFN_CHECK(ifn_small_generate(&trial, &r) == IFN_GPU_ERROR && trial.poisoned);
        IFN_CHECK(output[0] == -1 && output[1] == -1 && f.retired == (i == -1));
        int calls = f.calls;
        IFN_CHECK(ifn_small_generate(&trial, &r) == IFN_GPU_ERROR && calls == f.calls);
    }
    return 0;
}

int main(void) {
    IFN_CHECK(!ifn_check_greedy());
    IFN_CHECK(!ifn_check_plan());
    IFN_CHECK(!ifn_check_file(0));
    IFN_CHECK(!ifn_check_file(1));
    ifn_small_mapped *model = calloc(1, sizeof *model);
    IFN_CHECK(model);
    IFN_CHECK(ifn_small_map(model, "", NULL) == IFN_INVALID_ARGUMENT);
    IFN_CHECK(ifn_small_map(model, "test/small_admission.c", NULL) == IFN_IO);
    ifn_small_unmap(model);
    free(model);
    puts("Small admission, rollback and greedy owner lifecycle passed");
    return 0;
}
