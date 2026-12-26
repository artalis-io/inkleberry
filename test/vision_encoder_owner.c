/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "engine_vision_internal.h"
#include "vision_features.h"
#include "engine_internal.h"
#include <math.h>
#include "mock_gpu.h"
#define IFN_CHECK IFN_MOCK_GPU_LOCAL_CHECK
static size_t ifn_encoder_test_width;
static int ifn_encoder_test_fault = -1;
static float *ifn_encoder_test_copy_target;

static int ifn_encoder_test_copy(void *context, void *to, const void *from, size_t bytes, int kind,
                                 void *stream) {
    int code = ifn_mock_gpu_local_copy(context, to, from, bytes, kind, stream);
    if (!code && kind == 1)
        memset(to, 0, bytes); /* Mock device pages are deliberately inaccessible. */
    if (!code && kind == 0 && ifn_encoder_test_copy_target &&
        to == ifn_encoder_test_copy_target + 2304)
        memcpy(to, from, bytes);
    return code;
}

void ifn_ar_check(ifn_session *s, int code, const char *operation) {
    (void)operation;
    if (code && s->status == IFN_OK)
        s->status = IFN_GPU_ERROR;
}

static void *ifn_encoder_test_no_memory(void *context, size_t bytes) {
    (void)context;
    (void)bytes;
    return NULL;
}

static bool ifn_encoder_test_always_cancel(void *context) {
    (void)context;
    return true;
}

static unsigned ifn_encoder_test_qcount, ifn_encoder_test_projectors;

static bool ifn_encoder_test_cancel_at_layer(void *context) {
    return ifn_encoder_test_qcount >= *(const unsigned *)context;
}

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
        !io->output || io->tokens != 1 || (size_t)io->output_width != ifn_encoder_test_width)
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
        bytes != (boundary <= 23 ? 5 * 1024 : (boundary == 27 ? ifn_encoder_test_width : 4096)) *
                     c->element_bytes)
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
    bool small_model = argc == 3 && !strcmp(argv[2], "--small");
    IFN_CHECK(argc == 2 || small_model);
    ifn_encoder_test_width = small_model ? 4608 : 2304;
    ifn_vision_geometry geometry = {ifn_encoder_test_width};
    ifn_safetensors *file = NULL;
    IFN_CHECK(ifn_safetensors_open(argv[1], NULL, &file) == IFN_OK);
    ifn_vision_patch_owner conversion = {0};
    conversion.profile = IFN_VISION_FP32;
    const unsigned char original[] = {0x80, 0x3f, 0x00, 0xc0, 0x01, 0x00};
    float lifted[3] = {0};
    IFN_CHECK(ifn_vision_weights_copy(&conversion, lifted, original, sizeof original) == IFN_OK);
    IFN_CHECK(lifted[0] == 1.0f && lifted[1] == -2.0f && lifted[2] == 0x1p-133f);
    float round_values[4];
    const uint32_t round_bits[] = {0x3f808000u, 0x3f818000u, 0xbf808000u, 0x80000000u};
    const uint32_t round_expected[] = {0x3f800000u, 0x3f820000u, 0xbf800000u, 0x80000000u};
    memcpy(round_values, round_bits, sizeof round_bits);
    IFN_CHECK(ifn_vision_bf16_features(round_values, 4) == IFN_OK);
    IFN_CHECK(!memcmp(round_values, round_expected, sizeof round_expected));
    round_values[0] = NAN;
    IFN_CHECK(ifn_vision_bf16_features(round_values, 4) == IFN_FORMAT);
    const unsigned char nonfinite[] = {0x80, 0x7f};
    IFN_CHECK(ifn_vision_weights_copy(&conversion, lifted, nonfinite, sizeof nonfinite) ==
              IFN_FORMAT);
    for (unsigned profile_index = small_model ? 1u : 0u; profile_index < 2; ++profile_index) {
        ifn_vision_profile profile = profile_index ? IFN_VISION_FP32 : IFN_VISION_BF16;
        size_t element_bytes = profile_index ? sizeof(float) : 2;
        for (int fault = -1; fault < 3; ++fault) {
            ifn_mock_gpu_local_mock m;
            ifn_mock_gpu_local_reset(&m);
            ifn_vision_patch_backend backend = {0};
            backend.memory = ifn_mock_gpu_local_backend(&m).device;
            backend.memory.copy = ifn_encoder_test_copy;
            backend.profile = profile;
            backend.blas_create = ifn_encoder_test_blas;
            backend.blas_destroy = ifn_encoder_test_destroy;
            backend.stage = ifn_encoder_test_patch;
            backend.block_stage = ifn_encoder_test_block;
            ifn_vision_patch_owner *owner = NULL;
            IFN_CHECK(ifn_vision_patch_create_geometry((ifn_vision_geometry){2305}, 1, 0, NULL,
                                                       &backend, profile,
                                                       &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            IFN_CHECK(ifn_vision_patch_create_geometry((ifn_vision_geometry){4608},
                                                       profile_index ? 513 : 1, 0, NULL, &backend,
                                                       profile, &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            if (small_model) {
                IFN_CHECK(ifn_vision_patch_create_profile(1, 0, NULL, &backend, profile, &owner) ==
                          IFN_OK);
                IFN_CHECK(ifn_vision_patch_prepare(owner, file) != IFN_OK && !m.live && !m.stream);
                IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK);
            }
            IFN_CHECK(ifn_vision_patch_create_profile(
                          1, 0, NULL, &backend, profile_index ? IFN_VISION_BF16 : IFN_VISION_FP32,
                          &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            IFN_CHECK(ifn_vision_patch_create_geometry(geometry, 1, 0, NULL, &backend, profile,
                                                       &owner) == IFN_OK);
            IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_UNSUPPORTED);
            IFN_CHECK(ifn_vision_patch_destroy(&owner) == IFN_OK && !m.live);
            backend.projector_stage = ifn_encoder_test_project;
            IFN_CHECK(ifn_vision_patch_create_profile(
                          1, 0, NULL, &backend, profile_index ? IFN_VISION_BF16 : IFN_VISION_FP32,
                          &owner) == IFN_INVALID_ARGUMENT &&
                      !owner);
            IFN_CHECK(ifn_vision_patch_create_geometry(geometry, 1, 0, NULL, &backend, profile,
                                                       &owner) == IFN_OK);
            IFN_CHECK(ifn_vision_patch_prepare(owner, file) == IFN_OK);
            IFN_CHECK(ifn_vision_encoder_prepare(owner, file, 64) == IFN_OK);
            if (profile == IFN_VISION_FP32) {
                size_t host = 0, device = 0, actual = 0;
                IFN_CHECK(ifn_vision_plan_encoder(geometry, 1, &host, &device) == IFN_OK);
                for (unsigned slot = 0; slot < 8; ++slot)
                    if (m.allocated[slot])
                        actual += m.sizes[slot];
                IFN_CHECK(device == actual && host > owner->encoder_feature_capacity);
            }
            float pixels[4800] = {0};
            unsigned char features[4608 * 4];
            size_t feature_bytes = geometry.width * element_bytes;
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
                if (small_model)
                    IFN_CHECK(ifn_vision_encoder_read(owner, features, 2304 * element_bytes) ==
                              IFN_INVALID_ARGUMENT);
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
                if (small_model) {
                    ifn_session session = {0};
                    ifn_vision_request request = {owner, 1, {{pixels, 1, 1, 4800, {1, 1, 0}}}};
                    const int32_t tokens[] = {40, IFN_VISION_PLACEHOLDER, 40};
                    ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, tokens, 3,
                                                          &options) == IFN_INVALID_ARGUMENT);
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) ==
                                  IFN_INVALID_ARGUMENT &&
                              !session.vision);
                } else if (profile == IFN_VISION_FP32) {
                    ifn_session session = {0};
                    session.device.backend = backend.memory;
                    session.allocator = owner->allocator;
                    session.stream = owner->stream;
                    atomic_init(&session.cancelled, false);
                    const int32_t tokens[] = {40, IFN_VISION_PLACEHOLDER, 40};
                    ifn_vision_request request = {owner, 1, {{pixels, 1, 1, 4800, {1, 1, 0}}}};
                    ifn_decode_options options = IFN_DECODE_OPTIONS_INIT;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, tokens, 3,
                                                          &options) == IFN_OK);
                    session.device.ordinal = 1;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, tokens, 3,
                                                          &options) == IFN_INVALID_ARGUMENT);
                    session.device.ordinal = 0;
                    session.config.use_graphs = 1;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, tokens, 3,
                                                          &options) == IFN_UNSUPPORTED);
                    session.config.use_graphs = 0;
                    request.images[0].span.first = 0;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, tokens, 3,
                                                          &options) == IFN_INVALID_ARGUMENT);
                    request.images[0].span.first = 1;
                    ifn_run_control control = {ifn_encoder_test_always_cancel, NULL, NULL};
                    session.request_control = &control;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_CANCELLED &&
                              !session.vision);
                    session.request_control = NULL;
                    session.allocator.allocate = ifn_encoder_test_no_memory;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_OUT_OF_MEMORY &&
                              !session.vision && !owner->poisoned);
                    session.allocator = owner->allocator;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_OK &&
                              session.vision);
                    float block[2 * 2304];
                    for (size_t j = 0; j < 2 * 2304; ++j)
                        block[j] = -7.0f;
                    ifn_encoder_test_copy_target = block;
                    ifn_vision_session_apply(&session, 0, 2, block);
                    ifn_encoder_test_copy_target = NULL;
                    IFN_CHECK(session.status == IFN_OK && ifn_vision_session_complete(&session));
                    IFN_CHECK(block[0] == -7.0f && block[2304] == 0.0f);
                    m.fail_op = SYNC;
                    m.persistent = true;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(session.vision && session.poisoned &&
                              session.status == IFN_GPU_ERROR);
                    m.fail_op = -1;
                    m.persistent = false;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(!session.vision);
                    session.status = IFN_OK;
                    session.poisoned = false;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_OK);
                    m.fail_op = IFN_MOCK_GPU_LOCAL_COPY;
                    m.fail_nth = m.calls[IFN_MOCK_GPU_LOCAL_COPY] + 1;
                    ifn_vision_session_apply(&session, 0, 2, block);
                    IFN_CHECK(session.status == IFN_GPU_ERROR && session.vision);
                    m.fail_op = SYNC;
                    m.persistent = true;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(session.vision && session.poisoned);
                    m.fail_op = -1;
                    m.persistent = false;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(!session.vision);
                    session.status = IFN_OK;
                    session.poisoned = false;
                    request.image_count = 2;
                    request.images[1] = (ifn_vision_request_image){pixels, 1, 1, 4800, {3, 1, 1}};
                    const int32_t paired[] = {40, IFN_VISION_PLACEHOLDER, 40,
                                              IFN_VISION_PLACEHOLDER};
                    /* Both one-cell encodes reuse the original one-cell workspace. */
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, paired, 4,
                                                          &options) == IFN_INVALID_ARGUMENT);
                    owner->max_tokens = 2;
                    IFN_CHECK(ifn_vision_session_validate(&session, &request, paired, 4,
                                                          &options) == IFN_OK);
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_OK);
                    block[2304] = -7.0f;
                    ifn_encoder_test_copy_target = block;
                    ifn_vision_session_apply(&session, 0, 2, block);
                    IFN_CHECK(!ifn_vision_session_complete(&session) && block[2304] == 0.0f);
                    block[2304] = -7.0f;
                    ifn_vision_session_apply(&session, 2, 2, block);
                    ifn_encoder_test_copy_target = NULL;
                    IFN_CHECK(ifn_vision_session_complete(&session) && block[2304] == 0.0f);
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(!session.vision);
                    unsigned cancel_at = ifn_encoder_test_qcount + IFN_VISION_LAYERS + 1;
                    ifn_run_control cancel_second = {.cancelled = ifn_encoder_test_cancel_at_layer,
                                                     .context = &cancel_at};
                    session.request_control = &cancel_second;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_CANCELLED &&
                              ifn_encoder_test_qcount >= cancel_at && !session.vision &&
                              !session.poisoned);
                    session.request_control = NULL;
                    IFN_CHECK(ifn_vision_session_begin(&session, &request) == IFN_OK);
                    float pair_block[4 * 2304];
                    pair_block[3 * 2304] = -7.0f;
                    ifn_encoder_test_copy_target = pair_block + 2 * 2304;
                    ifn_vision_session_apply(&session, 0, 4, pair_block);
                    ifn_encoder_test_copy_target = NULL;
                    IFN_CHECK(ifn_vision_session_complete(&session) &&
                              pair_block[3 * 2304] == 0.0f);
                    m.fail_op = SYNC;
                    m.persistent = true;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(session.vision && session.poisoned);
                    m.fail_op = -1;
                    m.persistent = false;
                    ifn_vision_session_retire(&session);
                    IFN_CHECK(!session.vision);
                    owner->max_tokens = 1;
                }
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
