/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "weights.h"
#include "weight_decode.h"
#include "inkling.h"
#include "mini_quant.h"

#include <math.h>
#include <stdio.h>

static ifn_status ifn_cpu_expert_tensor(const ifn_safetensors *file, const char *stem,
                                        const char *suffix, size_t expected, const uint8_t **out) {
    char name[128];
    int written = snprintf(name, sizeof name, "%s%s", stem, suffix);
    if (written < 0 || (size_t)written >= sizeof name)
        return IFN_LIMIT;
    const void *data;
    size_t bytes;
    ifn_status status = ifn_safetensors_named_data(file, name, &data, &bytes);
    if (status)
        return status;
    if (bytes != expected)
        return IFN_FORMAT;
    *out = data;
    return IFN_OK;
}

ifn_status ifn_cpu_expert_bind(const ifn_inkling_checkpoint *checkpoint, unsigned layer,
                               ifn_cpu_expert_bank bank, ifn_cpu_expert_view *out) {
    if (!checkpoint || !out || layer >= IFN_INKLING_LAYERS ||
        (bank != IFN_CPU_EXPERT_W13 && bank != IFN_CPU_EXPERT_W2))
        return IFN_INVALID_ARGUMENT;
    ifn_cpu_expert_view view = {0};
    view.nvfp4 = IFN_MINI_NVFP4_LAYER(layer);
    view.experts = IFN_INKLING_EXPERTS;
    view.rows = bank == IFN_CPU_EXPERT_W13 ? 2 * IFN_INKLING_INTERMEDIATE : IFN_INKLING_HIDDEN;
    view.columns = bank == IFN_CPU_EXPERT_W13 ? IFN_INKLING_HIDDEN : IFN_INKLING_INTERMEDIATE;
    size_t width = view.nvfp4 ? IFN_CPU_NVFP4_BLOCK : IFN_CPU_MXFP8_BLOCK;
    size_t elements;
    if (!ifn_size_mul(view.experts, view.rows, &elements) ||
        !ifn_size_mul(elements, view.columns, &elements))
        return IFN_LIMIT;
    char stem[96];
    int written = snprintf(stem, sizeof stem, "model.llm.layers.%u.mlp.experts.%s_weight", layer,
                           bank == IFN_CPU_EXPERT_W13 ? "w13" : "w2");
    if (written < 0 || (size_t)written >= sizeof stem)
        return IFN_LIMIT;

    view.weight_bytes = view.nvfp4 ? elements / IFN_NVFP4_VALUES_PER_BYTE : elements;
    view.scale_bytes = elements / width;
    const ifn_safetensors *file = ifn_inkling_main_file(checkpoint);
    ifn_status status = ifn_cpu_expert_tensor(file, stem, "", view.weight_bytes, &view.weights);
    if (!status)
        status = ifn_cpu_expert_tensor(file, stem, "_scale", view.scale_bytes, &view.scales);
    if (!status && view.nvfp4) {
        const uint8_t *denominator = NULL;
        view.amax_bytes = view.experts * 4;
        status = ifn_cpu_expert_tensor(file, stem, "_amax", view.amax_bytes, &view.amax);
        if (!status)
            status = ifn_cpu_expert_tensor(file, stem, "_outer_scale_denominator", 4, &denominator);
        if (!status)
            status = ifn_cpu_decode_f32(denominator, &view.denominator);
        if (!status && view.denominator <= 0.0f)
            status = IFN_FORMAT;
    }
    if (!status)
        *out = view;
    return status;
}

ifn_status ifn_cpu_expert_dot_profile(ifn_cpu_nvfp4_fn decode, const ifn_cpu_expert_view *view,
                                      size_t expert, size_t row, const float *input, size_t count,
                                      float *out) {
    if (!view || !view->weights || !view->scales || !input || !out || !count ||
        count != view->columns || expert >= view->experts || row >= view->rows)
        return IFN_INVALID_ARGUMENT;
    size_t width = view->nvfp4 ? IFN_CPU_NVFP4_BLOCK : IFN_CPU_MXFP8_BLOCK;
    if (count % width)
        return IFN_INVALID_ARGUMENT;
    size_t index, last;
    if (!ifn_size_mul(expert, view->rows, &index) || !ifn_size_add(index, row, &index) ||
        !ifn_size_add(index, 1, &last) || !ifn_size_mul(last, count, &last))
        return IFN_LIMIT;
    if ((view->nvfp4 ? last / 2 : last) > view->weight_bytes || last / width > view->scale_bytes)
        return IFN_FORMAT;
    size_t first = last - count;
    const uint8_t *scales = view->scales + first / width;
    const uint8_t *weights = view->weights + (view->nvfp4 ? first / 2 : first);
    float outer = 1.0f;
    if (view->nvfp4) {
        if (!view->amax || expert >= view->amax_bytes / 4)
            return IFN_FORMAT;
        float amax;
        ifn_status status = ifn_cpu_decode_f32(view->amax + expert * 4, &amax);
        if (!status)
            status = ifn_cpu_nvfp4_outer_scale(amax, view->denominator, &outer);
        if (status)
            return status;
    }
    float sum = 0.0f;
    for (size_t i = 0; i < count; i += width) {
        float decoded[IFN_CPU_MXFP8_BLOCK];
        ifn_status status = view->nvfp4
                                ? decode(weights + i / 2, scales[i / width], outer, decoded)
                                : ifn_cpu_decode_mxfp8(weights + i, scales[i / width], decoded);
        if (status)
            return status;
        for (size_t j = 0; j < width; ++j)
            sum += input[i + j] * decoded[j];
    }
    if (!isfinite(sum))
        return IFN_FORMAT;
    *out = sum;
    return IFN_OK;
}

ifn_status ifn_cpu_expert_dot(const ifn_cpu_expert_view *view, size_t expert, size_t row,
                              const float *input, size_t count, float *out) {
    return ifn_cpu_expert_dot_profile(ifn_cpu_decode_nvfp4, view, expert, row, input, count, out);
}

ifn_status ifn_cpu_bf16_dot(const uint8_t *weights, size_t bytes, const float *input, size_t count,
                            float *out) {
    if (!weights || !input || !out || !count || bytes % 2 || bytes / 2 != count)
        return IFN_INVALID_ARGUMENT;
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float value;
        ifn_status status = ifn_cpu_decode_bf16(weights + 2 * i, &value);
        if (status)
            return status;
        sum += input[i] * value;
    }
    if (!isfinite(sum))
        return IFN_FORMAT;
    *out = sum;
    return IFN_OK;
}
