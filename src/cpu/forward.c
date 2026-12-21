/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "forward.h"
#include "weight_decode.h"
#include "weights.h"
#include "inkling.h"
#include "mini_geometry.h"

ifn_status ifn_cpu_text_bind(const ifn_inkling_checkpoint *checkpoint, ifn_cpu_text_weights *out) {
    if (!checkpoint || !out)
        return IFN_INVALID_ARGUMENT;
    ifn_cpu_text_weights view;
    const char *names[] = {"model.llm.embed.weight", "model.llm.embed_norm.weight",
                           "model.llm.norm.weight", "model.llm.unembed.weight"};
    const uint8_t **slots[] = {&view.embed, &view.embed_norm, &view.final_norm, &view.unembed};
    const size_t row_bytes = 2 * IFN_INKLING_HIDDEN;
    const size_t table_bytes = row_bytes * IFN_INKLING_VOCAB_PADDED;
    const ifn_safetensors *file = ifn_inkling_main_file(checkpoint);
    for (size_t i = 0; i < sizeof names / sizeof names[0]; ++i) {
        const void *data;
        size_t bytes;
        ifn_status status = ifn_safetensors_named_data(file, names[i], &data, &bytes);
        if (status)
            return status;
        if (bytes != (i == 0 || i == 3 ? table_bytes : row_bytes))
            return IFN_FORMAT;
        *slots[i] = data;
    }
    *out = view;
    return IFN_OK;
}

ifn_status ifn_cpu_text_embed(const ifn_cpu_text_weights *weights, uint32_t token, float *hidden) {
    if (!weights || !weights->embed || !weights->embed_norm || !hidden ||
        token >= IFN_INKLING_VOCAB)
        return IFN_INVALID_ARGUMENT;
    const uint8_t *row = weights->embed + (size_t)token * (2 * IFN_INKLING_HIDDEN);
    for (size_t i = 0; i < IFN_INKLING_HIDDEN; ++i) {
        ifn_status status = ifn_cpu_decode_bf16(row + 2 * i, hidden + i);
        if (status)
            return status;
    }
    return ifn_cpu_rmsnorm(hidden, weights->embed_norm, IFN_INKLING_HIDDEN, hidden);
}

ifn_status ifn_cpu_text_readout(ifn_cpu_bf16_dot_fn dot, const ifn_cpu_text_weights *weights,
                                const float *hidden, float *scratch, float *logits) {
    if (!weights || !weights->final_norm || !weights->unembed || !logits)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_cpu_rmsnorm(hidden, weights->final_norm, IFN_INKLING_HIDDEN, scratch);
    if (status)
        return status;
    const size_t row_bytes = 2 * IFN_INKLING_HIDDEN;
    for (size_t i = 0; i < IFN_INKLING_VOCAB; ++i) {
        status = dot(weights->unembed + i * row_bytes, row_bytes, scratch, IFN_INKLING_HIDDEN,
                     logits + i);
        if (status)
            return status;
    }
    return IFN_OK;
}
