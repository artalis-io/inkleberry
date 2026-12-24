/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_MINI_H
#define IFN_INFER_MINI_H
#include "infer_internal.h"

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
/* Only Mini's model table receives this owner. The checkpoint must survive
 * a failed upload until device cleanup succeeds, including close retries. */
typedef struct {
    ifn_infer_model base;
    ifn_weight_config weights_config;
    ifn_gpu_weights *weights;
    ifn_tokenizer *tokenizer;
    bool verify_artifacts;
    char artifact_fingerprint[65];
    size_t vision_tokens, vision_images;
    struct ifn_vision_patch_owner *vision;
    ifn_inkling_checkpoint *checkpoint;
    const char *profile;
    unsigned char expected_sha256[3][32];
    char device_id[11];
} ifn_infer_mini_model;

typedef struct {
    ifn_infer_session base;
    ifn_session_config config;
    ifn_session *native;
    unsigned char cache_scope[64];
    size_t cache_scope_bytes;
} ifn_infer_mini_session;

typedef struct {
    ifn_infer_inkling_request input;
    bool has_image;
    ifn_vision_request vision;
} ifn_infer_mini_request;

static inline ifn_infer_mini_session *ifn_infer_mini_lane(ifn_infer_session *session) {
    return (ifn_infer_mini_session *)session;
}

static inline ifn_infer_mini_model *ifn_infer_mini_owner(ifn_infer_model *model) {
    return (ifn_infer_mini_model *)model;
}

ifn_infer_inkling_policy ifn_infer_mini_policy(ifn_infer_session *);
#endif
#endif
