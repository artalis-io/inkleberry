/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "vision_model.h"
#include "inkling_geometry.h"
#include <stdio.h>
#include <string.h>

static ifn_status ifn_vision_spec(ifn_spec_fn visit, void *context, const char *prefix,
                                  const char *role, uint64_t rows, uint64_t cols) {
    ifn_inkling_spec s = {0};
    int n = snprintf(s.name, sizeof s.name, "%s%s", prefix, role);
    if (n < 0 || (size_t)n >= sizeof s.name)
        return IFN_LIMIT;
    s.dtype = IFN_BF16;
    s.rank = cols ? 2 : 1;
    s.shape[0] = rows;
    s.shape[1] = cols;
    return visit(context, &s);
}

#define IFN_VISION_SPEC(role, rows, cols)                                                          \
    do {                                                                                           \
        ifn_status status = ifn_vision_spec(visit, context, prefix, role, rows, cols);             \
        if (status != IFN_OK)                                                                      \
            return status;                                                                         \
    } while (0)

ifn_status ifn_vision_visit_specs(ifn_spec_fn visit, void *context) {
    if (!visit)
        return IFN_INVALID_ARGUMENT;
    const char *prefix = "model.visual.backbone.";
    IFN_VISION_SPEC("embeddings.class_embedding", IFN_VISION_HIDDEN, 0);
    IFN_VISION_SPEC("embeddings.cls_position_embedding", IFN_VISION_HIDDEN, 0);
    IFN_VISION_SPEC("embeddings.patch_embedding.weight", IFN_VISION_HIDDEN, 1200);
    IFN_VISION_SPEC("embeddings.position_embedding", 32 * 32, IFN_VISION_HIDDEN);
    IFN_VISION_SPEC("ln_pre.weight", IFN_VISION_HIDDEN, 0);
    IFN_VISION_SPEC("ln_pre.bias", IFN_VISION_HIDDEN, 0);
    for (unsigned layer = 0; layer < IFN_VISION_LAYERS; ++layer) {
        char name[64];
        int n = snprintf(name, sizeof name, "model.visual.backbone.layers.%u.", layer);
        if (n < 0 || (size_t)n >= sizeof name)
            return IFN_LIMIT;
        prefix = name;
        IFN_VISION_SPEC("ln_1.weight", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("ln_1.bias", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("ln_2.weight", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("ln_2.bias", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("ls_1.gamma", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("ls_2.gamma", IFN_VISION_HIDDEN, 0);
        IFN_VISION_SPEC("mlp.c_fc.weight", IFN_VISION_MLP, IFN_VISION_HIDDEN);
        IFN_VISION_SPEC("mlp.c_fc.bias", IFN_VISION_MLP, 0);
        IFN_VISION_SPEC("mlp.c_proj.weight", IFN_VISION_HIDDEN, IFN_VISION_MLP);
        IFN_VISION_SPEC("mlp.c_proj.bias", IFN_VISION_HIDDEN, 0);
        static const char *const projections[] = {"q_proj", "k_proj", "v_proj", "out_proj"};
        for (size_t j = 0; j < 4; ++j) {
            char role[48];
            (void)snprintf(role, sizeof role, "self_attn.%s.weight", projections[j]);
            IFN_VISION_SPEC(role, IFN_VISION_HIDDEN, IFN_VISION_HIDDEN);
            (void)snprintf(role, sizeof role, "self_attn.%s.bias", projections[j]);
            IFN_VISION_SPEC(role, IFN_VISION_HIDDEN, 0);
        }
    }
    prefix = "model.visual.";
    IFN_VISION_SPEC("proj_in.weight", IFN_VISION_MLP, 4 * IFN_VISION_HIDDEN);
    IFN_VISION_SPEC("proj_out.weight", IFN_INKLING_HIDDEN, IFN_VISION_MLP);
    return IFN_OK;
}

typedef struct {
    const ifn_safetensors *file;
    ifn_vision_weights weights;
    size_t count;
} ifn_vision_binding;

static ifn_status ifn_vision_bind(void *context, const ifn_inkling_spec *s) {
    ifn_vision_binding *b = context;
    const ifn_tensor_info *t = NULL;
    ifn_status status = ifn_safetensors_find(b->file, s->name, strlen(s->name), &t);
    if (status != IFN_OK || ifn_inkling_check_descriptor(t, s) != IFN_OK)
        return ifn_error(IFN_FORMAT, s->name);
    if (b->count >= IFN_VISION_TENSORS || t->bytes > SIZE_MAX ||
        !ifn_size_add(b->weights.bytes, (size_t)t->bytes, &b->weights.bytes))
        return IFN_LIMIT;
    b->weights.tensors[b->count++] = t;
    return IFN_OK;
}

ifn_status ifn_vision_bind_weights(const ifn_safetensors *file, ifn_vision_weights *out) {
    if (!file || !out)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_binding b = {0};
    b.file = file;
    ifn_status status = ifn_vision_visit_specs(ifn_vision_bind, &b);
    if (status != IFN_OK)
        return status;
    size_t count = 0;
    for (size_t i = 0; i < ifn_safetensors_count(file); ++i) {
        const ifn_tensor_info *t = NULL;
        status = ifn_safetensors_at(file, i, &t);
        if (status != IFN_OK)
            return status;
        if (!strncmp(t->name, "model.visual.", 13))
            ++count;
    }
    if (count != IFN_VISION_TENSORS || b.count != IFN_VISION_TENSORS)
        return ifn_error(IFN_FORMAT, "unexpected visual tensor roles");
    *out = b.weights;
    return IFN_OK;
}

ifn_status ifn_vision_plan_workspace(size_t tokens, size_t query_rows, ifn_vision_workspace *out) {
    if (!tokens || !query_rows || !out)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_workspace p = {0};
    if (!ifn_size_mul(tokens, 4, &p.positions) || !ifn_size_add(p.positions, 1, &p.positions))
        return IFN_LIMIT;
    p.query_rows = query_rows < p.positions ? query_rows : p.positions;
    /* Hidden: residual, normalized, attention output, projection output.
     * QKV: three complete BF16 sequences. MLP: complete BF16 expanded sequence.
     * Scores: one head's query tile in FP32, reused across heads/layers. */
    size_t scores;
    if (!ifn_size_mul(p.positions, 4 * IFN_VISION_HIDDEN * 2, &p.hidden_bytes) ||
        !ifn_size_mul(p.positions, 3 * IFN_VISION_HIDDEN * 2, &p.qkv_bytes) ||
        !ifn_size_mul(p.positions, IFN_VISION_MLP * 2, &p.mlp_bytes) ||
        !ifn_size_mul(p.query_rows, p.positions, &scores) ||
        !ifn_size_mul(scores, sizeof(float), &p.score_bytes) ||
        !ifn_size_mul(tokens, 4 * IFN_VISION_HIDDEN * 2, &p.merged_bytes) ||
        !ifn_size_mul(tokens, IFN_VISION_MLP * 2, &p.projector_bytes) ||
        !ifn_size_mul(tokens, IFN_INKLING_HIDDEN * 2, &p.feature_bytes))
        return IFN_LIMIT;
    const size_t buffers[] = {p.hidden_bytes, p.qkv_bytes,       p.mlp_bytes,    p.score_bytes,
                              p.merged_bytes, p.projector_bytes, p.feature_bytes};
    for (size_t i = 0; i < sizeof buffers / sizeof buffers[0]; ++i) {
        size_t aligned;
        if (!ifn_size_align(buffers[i], 256, &aligned) ||
            !ifn_size_add(p.total_bytes, aligned, &p.total_bytes))
            return IFN_LIMIT;
    }
    *out = p;
    return IFN_OK;
}
