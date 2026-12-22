/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_patch.h"
#include "mock_gpu.h"
#define IFN_CHECK IFN_MOCK_GPU_LOCAL_CHECK

static int ifn_vision_test_blas_create(void **out, void *stream) {
    ifn_mock_gpu_local_mock *m =
        (ifn_mock_gpu_local_mock *)((char *)stream - offsetof(ifn_mock_gpu_local_mock, stream));
    *out = m; /* acquired handles survive an initialization failure */
    return ifn_mock_gpu_local_fail(m, IFN_MOCK_GPU_LOCAL_AVAILABLE) ? 700 : 0;
}

static int ifn_vision_test_blas_destroy(void *handle) {
    return ifn_mock_gpu_local_fail(handle, IFN_MOCK_GPU_LOCAL_FOLD) ? 700 : 0;
}

static int32_t ifn_vision_test_stage(int32_t stage, const ifn_cuda_c_vision_patch *io, void *handle,
                                     void *stream) {
    (void)io;
    (void)stream;
    return ifn_mock_gpu_local_fail(handle, PACK + stage) ? 700 : 0;
}

static int ifn_vision_test_block_fault = -1; /* Test-only stage injection. */

static int32_t ifn_vision_test_block_stage(int32_t stage, const ifn_cuda_c_vision_block *io,
                                           void *handle, void *stream, int32_t head, int32_t first,
                                           int32_t count) {
    (void)io;
    (void)stream;
    (void)head;
    (void)first;
    (void)count;
    return stage == ifn_vision_test_block_fault || ifn_mock_gpu_local_fail(handle, PACK + stage % 4)
               ? 700
               : 0;
}

static ifn_vision_patch_backend ifn_vision_test_backend(ifn_mock_gpu_local_mock *m) {
    ifn_vision_patch_backend b = {0};
    b.memory = ifn_mock_gpu_local_backend(m).device;
    b.blas_create = ifn_vision_test_blas_create;
    b.blas_destroy = ifn_vision_test_blas_destroy;
    b.stage = ifn_vision_test_stage;
    return b;
}

typedef struct {
    size_t live, calls, fail;
} ifn_vision_test_allocator;

static void *ifn_vision_test_alloc(void *context, size_t bytes) {
    ifn_vision_test_allocator *a = context;
    if (a->calls++ == a->fail)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        ++a->live;
    return p;
}

static void ifn_vision_test_free(void *context, void *p) {
    ifn_vision_test_allocator *a = context;
    if (p) {
        --a->live;
        free(p);
    }
}

typedef struct {
    size_t polls, cancel_at;
} ifn_vision_test_cancel;

static bool ifn_vision_test_cancelled(void *context) {
    ifn_vision_test_cancel *c = context;
    return ++c->polls >= c->cancel_at;
}

int main(int argc, char **argv) {
    IFN_CHECK(argc == 2);
    ifn_safetensors *file = NULL;
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    float pixels[4800] = {0};
    for (size_t fail = 0; fail < 4; ++fail) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        ifn_vision_test_allocator allocator = {0, 0, fail};
        ifn_options a = IFN_OPTIONS_INIT;
        a.context = &allocator;
        a.allocate = ifn_vision_test_alloc;
        a.release = ifn_vision_test_free;
        ifn_vision_patch_owner *owner = NULL;
        ifn_status s = ifn_vision_patch_create(4, 0, &a, &b, &owner);
        if (fail < 2)
            IFN_CHECK(s == IFN_OUT_OF_MEMORY && !owner);
        else {
            IFN_CHECK(s == IFN_OK);
            s = ifn_vision_patch_prepare(owner, file);
            ifn_status expected = fail == 2 ? IFN_OUT_OF_MEMORY : IFN_OK;
            IFN_CHECK(s == expected);
            IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner);
        }
        IFN_CHECK(!allocator.live && !m.live && !m.stream);
    }
    const int prepare_faults[] = {
        IFN_MOCK_GPU_LOCAL_ENTER, LEAVE, ALLOC, CREATE, IFN_MOCK_GPU_LOCAL_AVAILABLE,
        IFN_MOCK_GPU_LOCAL_COPY,  SYNC};
    for (size_t j = 0; j < sizeof prepare_faults / sizeof prepare_faults[0]; ++j) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        m.fail_op = prepare_faults[j];
        m.fail_nth = 1;
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) != IFN_OK);
        m.fail_op = -1;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    for (size_t stop = 1; stop <= 6; ++stop) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        ifn_vision_test_cancel cancel = {0, stop};
        IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, ifn_vision_test_cancelled,
                                       &cancel) == IFN_CANCELLED);
        unsigned char out[10240];
        memset(out, 0xcc, sizeof out);
        IFN_CHECK(ifn_vision_patch_read(owner, IFN_VISION_NORMALIZED, out, sizeof out) ==
                  IFN_INVALID_ARGUMENT);
        IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, NULL, NULL) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_read(owner, IFN_VISION_NORMALIZED, out, sizeof out) == IFN_OK);
        size_t live = m.live, frees = m.calls[IFN_MOCK_GPU_LOCAL_FREE];
        m.fail_op = SYNC;
        m.persistent = true;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_GPU_ERROR && owner);
        IFN_CHECK(m.live == live && m.calls[IFN_MOCK_GPU_LOCAL_FREE] == frees);
        m.fail_op = -1;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    const int cleanup_faults[] = {IFN_MOCK_GPU_LOCAL_FREE, IFN_MOCK_GPU_LOCAL_FOLD,
                                  IFN_MOCK_GPU_LOCAL_DESTROY, LEAVE};
    for (size_t i = 0; i < sizeof cleanup_faults / sizeof cleanup_faults[0]; ++i) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        m.fail_op = cleanup_faults[i];
        m.fail_nth = m.calls[m.fail_op] + 1;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_GPU_ERROR && owner);
        m.fail_op = -1;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    for (int op = PACK; op <= IFN_MOCK_GPU_LOCAL_FOLD; ++op) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        m.fail_op = op;
        m.fail_nth = 1;
        IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, NULL, NULL) == IFN_GPU_ERROR);
        m.fail_op = -1;
        IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, NULL, NULL) == IFN_GPU_ERROR);
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    /* Optional block shares all retirement and remains unavailable unless opted in. */
    for (int fault = -1; fault < 4; ++fault) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        b.block_stage = ifn_vision_test_block_stage;
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        IFN_CHECK(ifn_vision_block_prepare(owner, file, 0) == IFN_INVALID_ARGUMENT);
        if (fault >= 0) {
            const int ops[] = {ALLOC, IFN_MOCK_GPU_LOCAL_COPY, SYNC, LEAVE};
            m.fail_op = ops[fault];
            m.fail_nth = m.calls[m.fail_op] + 1;
        }
        ifn_status prepared = ifn_vision_block_prepare(owner, file, 3);
        IFN_CHECK((prepared == IFN_OK) == (fault < 0));
        if (fault < 0) {
            unsigned char input[5 * 1024 * 2] = {0}, output[sizeof input];
            ifn_vision_test_cancel count = {0, SIZE_MAX};
            IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input,
                                             ifn_vision_test_cancelled, &count) == IFN_OK);
            for (size_t stop = 1; stop <= count.polls; ++stop) {
                ifn_vision_test_cancel cancel = {0, stop};
                IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input,
                                                 ifn_vision_test_cancelled,
                                                 &cancel) == IFN_CANCELLED);
                IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, sizeof output) ==
                          IFN_INVALID_ARGUMENT);
            }
            IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input, NULL, NULL) ==
                      IFN_OK);
            IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, sizeof output) == IFN_OK);
            float frequencies[16];
            IFN_CHECK(ifn_vision_block_frequencies(owner, frequencies) == IFN_OK &&
                      frequencies[0] == 1.0f);
            IFN_CHECK(ifn_vision_block_run(owner, NULL, NULL) == IFN_INVALID_ARGUMENT);
            IFN_CHECK(ifn_vision_patch_run(owner, 1, 1, pixels, 4800, NULL, NULL) == IFN_OK);
            IFN_CHECK(ifn_vision_block_run(owner, NULL, NULL) == IFN_OK);
            size_t live = m.live, frees = m.calls[IFN_MOCK_GPU_LOCAL_FREE];
            m.fail_op = SYNC;
            m.persistent = true;
            IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_GPU_ERROR && owner);
            IFN_CHECK(m.live == live && m.calls[IFN_MOCK_GPU_LOCAL_FREE] == frees);
        }
        m.fail_op = -1;
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    /* Every block operation must poison publication and retain safe cleanup. */
    for (int fault = IFN_VB_PROJECT_Q; fault <= IFN_VB_ADD_MLP; ++fault) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        b.block_stage = ifn_vision_test_block_stage;
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, NULL, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        IFN_CHECK(ifn_vision_block_prepare(owner, file, 3) == IFN_OK);
        uint16_t input[5 * 1024] = {0}, output[5 * 1024];
        input[0] = 0x7f80;
        IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input, NULL, NULL) ==
                  IFN_INVALID_ARGUMENT);
        input[0] = 0;
        ifn_vision_test_block_fault = fault;
        IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input, NULL, NULL) ==
                  IFN_GPU_ERROR);
        ifn_vision_test_block_fault = -1;
        IFN_CHECK(ifn_vision_block_read(owner, IFN_VB_OUTPUT, output, sizeof output) ==
                  IFN_INVALID_ARGUMENT);
        IFN_CHECK(ifn_vision_block_probe(owner, 1, 1, input, sizeof input, NULL, NULL) ==
                  IFN_GPU_ERROR);
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
    }
    /* Both block host allocations can fail before GPU work and allow retry. */
    for (size_t offset = 0; offset < 2; ++offset) {
        ifn_mock_gpu_local_mock m;
        ifn_mock_gpu_local_reset(&m);
        ifn_vision_patch_backend b = ifn_vision_test_backend(&m);
        b.block_stage = ifn_vision_test_block_stage;
        ifn_vision_test_allocator allocator = {0, 0, SIZE_MAX};
        ifn_options options = IFN_OPTIONS_INIT;
        options.context = &allocator;
        options.allocate = ifn_vision_test_alloc;
        options.release = ifn_vision_test_free;
        ifn_vision_patch_owner *owner = NULL;
        IFN_CHECK(ifn_vision_patch_create(4, 0, &options, &b, &owner) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
        allocator.fail = allocator.calls + offset;
        IFN_CHECK(ifn_vision_block_prepare(owner, file, 3) == IFN_OUT_OF_MEMORY);
        allocator.fail = SIZE_MAX;
        IFN_CHECK(ifn_vision_block_prepare(owner, file, 3) == IFN_OK);
        IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !allocator.live &&
                  !m.live);
    }
    ifn_safetensors_close(file);
    puts("vision patch owner: host/backend faults, stage cancellation/recovery, poison and "
         "retained cleanup passed (mock GPU)");
    return 0;
}
