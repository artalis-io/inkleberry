/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "forward.h"
#include "weight_decode.h"
#include "weights.h"
#include "inkling.h"
#include "inkling_geometry.h"

#include <math.h>
#include <string.h>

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

ifn_status ifn_cpu_rmsnorm(const float *input, const uint8_t *gain, size_t count, float *out) {
    if (!input || !out || !count || count > SIZE_MAX / 2)
        return IFN_INVALID_ARGUMENT;
    float squares = 0.0f;
    for (size_t i = 0; i < count; ++i)
        squares += input[i] * input[i];
    if (!isfinite(squares))
        return IFN_FORMAT;
    float scale = 1.0f / sqrtf(squares / (float)count + 1e-6f);
    for (size_t i = 0; i < count; ++i) {
        float weight = 1.0f;
        if (gain && ifn_cpu_decode_bf16(gain + 2 * i, &weight) != IFN_OK)
            return IFN_FORMAT;
        float value = (input[i] * scale) * weight;
        if (!isfinite(value))
            return IFN_FORMAT;
        out[i] = value;
    }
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

ifn_status ifn_cpu_text_readout(const ifn_cpu_text_weights *weights, const float *hidden,
                                float *scratch, float *logits) {
    if (!weights || !weights->final_norm || !weights->unembed || !logits)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_cpu_rmsnorm(hidden, weights->final_norm, IFN_INKLING_HIDDEN, scratch);
    if (status)
        return status;
    const size_t row_bytes = 2 * IFN_INKLING_HIDDEN;
    for (size_t i = 0; i < IFN_INKLING_VOCAB; ++i) {
        status = ifn_cpu_bf16_dot(weights->unembed + i * row_bytes, row_bytes, scratch,
                                  IFN_INKLING_HIDDEN, logits + i);
        if (status)
            return status;
    }
    return IFN_OK;
}

ifn_status ifn_cpu_static_conv(const uint8_t *taps, size_t tap_bytes, float *history,
                               size_t history_count, const float *input, size_t width,
                               size_t position, float *out) {
    if (!taps || !history || !input || !out || !width || width > SIZE_MAX / 8 ||
        tap_bytes != 8 * width || history_count < 3 * width)
        return IFN_INVALID_ARGUMENT;
    for (size_t c = 0; c < width; ++c) {
        float sum = 0.0f;
        for (size_t tap = 0; tap < 4; ++tap) {
            float weight;
            ifn_status status = ifn_cpu_decode_bf16(taps + 8 * c + 2 * tap, &weight);
            if (status)
                return status;
            size_t lag = 3 - tap;
            float value = !lag              ? input[c]
                          : position >= lag ? history[((position - lag) % 3) * width + c]
                                            : 0.0f;
            sum += weight * value;
        }
        float value = (sum + input[c]) * 0.44721359549995794f;
        if (!isfinite(value))
            return IFN_FORMAT;
        out[c] = value;
    }
    memcpy(history + (position % 3) * width, input, width * sizeof *input);
    return IFN_OK;
}
