/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_internal.h"
#include <math.h>
#include "mock_gpu.h"
#define IFN_CHECK IFN_MOCK_GPU_LOCAL_CHECK
static int ifn_encoder_test_fault = -1;
static unsigned ifn_encoder_test_qcount, ifn_encoder_test_projectors;
static const void *ifn_encoder_test_qweights[23];

static int ifn_encoder_test_blas(void **out, void *stream) {
    *out = (char *)stream - offsetof(ifn_mock_gpu_local_mock, stream);
    return 0;
}

static int ifn_encoder_test_destroy(void *handle) {
    (void)handle;
    return 0;
}

static int32_t ifn_encoder_test_patch(int32_t stage, const ifn_cuda_c_vision_patch *io, void *blas,
                                      void *stream) {
    (void)stage;
    (void)io;
    (void)blas;
    (void)stream;
    return 0;
}

static int32_t ifn_encoder_test_block(int32_t stage, const ifn_cuda_c_vision_block *io, void *blas,
                                      void *stream, int32_t head, int32_t first, int32_t count) {
    (void)blas;
    (void)stream;
    (void)head;
    (void)first;
    (void)count;
    if (stage == IFN_VB_PROJECT_Q) {
        if (ifn_encoder_test_qcount < 23)
            ifn_encoder_test_qweights[ifn_encoder_test_qcount] = io->weights[IFN_VB_Q_W];
        ++ifn_encoder_test_qcount;
    }
    return 0;
}

static int32_t ifn_encoder_test_project(int32_t stage, const ifn_cuda_c_vision_projector *io,
                                        void *blas, void *stream) {
    (void)blas;
    (void)stream;
    ++ifn_encoder_test_projectors;
    if (!io->input || !io->in_weight || !io->out_weight || !io->hidden || !io->activated ||
        !io->output || io->tokens != 1)
        return 700;
    return stage == ifn_encoder_test_fault ? 700 : 0;
}

typedef struct {
    unsigned boundary;
    bool requested, fail;
    size_t element_bytes;
} ifn_encoder_test_cancel;

static ifn_status ifn_encoder_test_trace(void *context, unsigned boundary, const void *data,
                                         size_t bytes) {
    ifn_encoder_test_cancel *c = context;
    if (!data ||
        bytes != (boundary <= 23 ? 5 * 1024 : (boundary == 27 ? 2304 : 4096)) * c->element_bytes)
        return IFN_FORMAT;
    if (boundary == c->boundary) {
        c->requested = true;
        if (c->fail)
            return IFN_IO;
    }
    return IFN_OK;
}

static bool ifn_encoder_test_poll(void *context) {
    return ((ifn_encoder_test_cancel *)context)->requested;
}

int main(int argc, char **argv) {
    IFN_CHECK(argc == 2);
    ifn_safetensors *file = NULL;
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    ifn_vision_patch_owner conversion = {0};
    conversion.profile = IFN_VISION_FP32;
    const unsigned char original[] = {0x80, 0x3f, 0x00, 0xc0, 0x01, 0x00};
    float lifted[3] = {0};
    IFN_CHECK(ifn_vision_weights_copy(&conversion, lifted, original, sizeof original) == IFN_OK);
    IFN_CHECK(lifted[0] == 1.0f && lifted[1] == -2.0f && lifted[2] == 0x1p-133f);
    const unsigned char nonfinite[] = {0x80, 0x7f};
    IFN_CHECK(ifn_vision_weights_copy(&conversion, lifted, nonfinite, sizeof nonfinite) ==
              IFN_FORMAT);
    for (unsigned profile_index = 0; profile_index < 2; ++profile_index) {
        ifn_vision_profile profile = profile_index ? IFN_VISION_FP32 : IFN_VISION_BF16;
        size_t element_bytes = profile_index ? sizeof(float) : 2;
        for (int fault = -1; fault < 3; ++fault) {
            ifn_mock_gpu_local_mock m;
            ifn_mock_gpu_local_reset(&m);
            ifn_vision_patch_backend backend = {0};
            backend.memory = ifn_mock_gpu_local_backend(&m);
            backend.profile = profile;
            backend.blas_create = ifn_encoder_test_blas;
            backend.blas_destroy = ifn_encoder_test_destroy;
            backend.stage = ifn_encoder_test_patch;
            backend.block_stage = ifn_encoder_test_block;
            ifn_vision_patch_owner *owner = NULL;
            IFN_CHECK(ifn_vision_patch_create_profile(
                          1, 0, NULL, &backend, profile_index ? IFN_VISION_BF16 : IFN_VISION_FP32,
                          &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            IFN_CHECK(ifn_vision_patch_create_profile(1, 0, NULL, &backend, profile, &owner) ==
                      IFN_OK);
            IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_UNSUPPORTED);
            IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !m.live);
            backend.projector_stage = ifn_encoder_test_project;
            IFN_CHECK(ifn_vision_patch_create_profile(
                          1, 0, NULL, &backend, profile_index ? IFN_VISION_BF16 : IFN_VISION_FP32,
                          &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            IFN_CHECK(ifn_vision_patch_create_profile(1, 0, NULL, &backend, profile, &owner) ==
                      IFN_OK);
            IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_OK);
            float pixels[4800] = {0};
            unsigned char features[2304 * 4];
            size_t feature_bytes = 2304 * element_bytes;
            IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                      IFN_INVALID_ARGUMENT);
            ifn_encoder_test_fault = fault;
            ifn_encoder_test_qcount = ifn_encoder_test_projectors = 0;
            ifn_status result =
                ifn_vision_encoder_run(owner, 1, 1, pixels, 4800, NULL, NULL, NULL, NULL);
            ifn_status expected = fault < 0 ? IFN_OK : IFN_GPU_ERROR;
            IFN_CHECK(result == expected);
            IFN_CHECK(ifn_encoder_test_qcount == 23 &&
                      ifn_encoder_test_projectors == (unsigned)(fault < 0 ? 3 : fault + 1));
            for (unsigned i = 0; i < 23; ++i)
                for (unsigned j = 0; j < i; ++j)
                    IFN_CHECK(ifn_encoder_test_qweights[i] != ifn_encoder_test_qweights[j]);
            if (fault < 0) {
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) == IFN_OK);
                unsigned char patch[5 * 1024 * 4];
                IFN_CHECK(ifn_vision_patch_read(owner, IFN_VISION_EMBEDDINGS, patch,
                                                5 * 1024 * element_bytes) == IFN_OK);
                const unsigned boundaries[] = {0, 1, 11, 23, 24, 25, 26, 27};
                for (unsigned i = 0; i < sizeof boundaries / sizeof boundaries[0]; ++i) {
                    ifn_encoder_test_cancel cancel = {boundaries[i], false, false, element_bytes};
                    IFN_CHECK(ifn_vision_encoder_run(
                                  owner, 1, 1, pixels, 4800, ifn_encoder_test_poll, &cancel,
                                  ifn_encoder_test_trace, &cancel) == IFN_CANCELLED &&
                              cancel.requested);
                    IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                              IFN_INVALID_ARGUMENT);
                }
                ifn_encoder_test_cancel trace = {25, false, true, element_bytes};
                IFN_CHECK(ifn_vision_encoder_run(owner, 1, 1, pixels, 4800, NULL, NULL,
                                                 ifn_encoder_test_trace, &trace) == IFN_IO);
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                          IFN_INVALID_ARGUMENT);
                IFN_CHECK(ifn_vision_encoder_run(owner, 1, 1, pixels, 4800, NULL, NULL, NULL,
                                                 NULL) == IFN_OK);
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) == IFN_OK);
                IFN_CHECK(ifn_vision_encoder_run(owner, 0, 1, pixels, 4800, NULL, NULL, NULL,
                                                 NULL) == IFN_INVALID_ARGUMENT);
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                          IFN_INVALID_ARGUMENT);
                size_t live = m.live, frees = m.calls[IFN_MOCK_GPU_LOCAL_FREE];
                m.fail_op = SYNC;
                m.persistent = true;
                IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_GPU_ERROR && owner &&
                          m.live == live && m.calls[IFN_MOCK_GPU_LOCAL_FREE] == frees);
            } else {
                IFN_CHECK(ifn_vision_encoder_read(owner, features, feature_bytes) ==
                          IFN_INVALID_ARGUMENT);
                ifn_encoder_test_fault = -1;
                IFN_CHECK(ifn_vision_encoder_run(owner, 1, 1, pixels, 4800, NULL, NULL, NULL,
                                                 NULL) == IFN_GPU_ERROR);
            }
            m.fail_op = -1;
            IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !owner && !m.live && !m.stream);
        }
    }
    ifn_safetensors_close(file);
    puts("complete vision owner: 23 distinct layers, projector faults, cancellation/trace recovery "
         "and retained retirement passed (mock GPU)");
    return 0;
}
