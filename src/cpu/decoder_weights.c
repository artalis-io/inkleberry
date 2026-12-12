/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "decoder.h"
#include "inkling.h"
#include <stdio.h>

static ifn_status ifn_cpu_load(const ifn_safetensors *file, const char *prefix, const char *suffix,
                               const uint8_t **out) {
    char name[128];
    int length = snprintf(name, sizeof name, "%s%s", prefix, suffix);
    if (length < 0 || (size_t)length >= sizeof name)
        return IFN_LIMIT;
    const void *value;
    size_t bytes;
    ifn_status status = ifn_safetensors_named_data(file, name, &value, &bytes);
    if (!status)
        *out = value;
    return status;
}

static ifn_status ifn_cpu_layer_bind(const ifn_inkling_checkpoint *checkpoint, unsigned index,
                                     ifn_cpu_layer *layer) {
    const ifn_safetensors *file = ifn_inkling_main_file(checkpoint);
    char prefix[64];
    (void)snprintf(prefix, sizeof prefix, "model.llm.layers.%u.", index);
    bool global = (index + 1) % IFN_INKLING_BLOCK_LAYERS == 0;

    struct {
        const char *name;
        const uint8_t **out;
    } specs[] = {
        {"attn.wq_du.weight", &layer->q},
        {"attn.wk_dv.weight", &layer->k},
        {"attn.wv_dv.weight", &layer->v},
        {"attn.wr_du.weight", &layer->relative},
        {"attn.gate_attn.weight", &layer->gate},
        {"attn.attn_sink_proj.weight", &layer->sink},
        {"attn.wo_ud.weight", &layer->o},
        {"attn.q_l2_clip.scale", &layer->q_scale},
        {"attn.rel_l2_clip.scale", &layer->rel_scale},
        {"attn.rel_logits_proj.proj", &layer->bias_table},
        {"mlp_norm.weight", &layer->mlp_norm},
        {"attn_sconv.weight", &layer->attn_taps},
        {"mlp_sconv.weight", &layer->mlp_taps},
        {"mlp.gate.weight", &layer->router},
        {"mlp.gate.bias", &layer->router_bias},
        {global ? "attn.k_sconv.static_w" : "attn.k_sconv.weight", &layer->key_taps},
        {global ? "attn.v_sconv.static_w" : "attn.v_sconv.weight", &layer->value_taps},
        {global ? "q_input_norm.weight" : "attn_norm.weight", &layer->norm[0]},
    };

    for (size_t i = 0; i < sizeof specs / sizeof specs[0]; ++i) {
        ifn_status status = ifn_cpu_load(file, prefix, specs[i].name, specs[i].out);
        if (status)
            return status;
    }
    layer->norm[1] = layer->norm[2] = layer->norm[0];
    if (global) {
        ifn_status status = ifn_cpu_load(file, prefix, "k_input_norm.weight", &layer->norm[1]);
        if (!status)
            status = ifn_cpu_load(file, prefix, "v_input_norm.weight", &layer->norm[2]);
        if (!status)
            status = ifn_cpu_load(file, prefix, "attn.k_sconv.weight_proj", &layer->key_dynamic);
        if (!status)
            status = ifn_cpu_load(file, prefix, "attn.v_sconv.weight_proj", &layer->value_dynamic);
        if (status)
            return status;
    }
    if (index) {
        char query[80];
        (void)snprintf(query, sizeof query, "attn_res.attn_queries.%u", index - 1);
        ifn_status status = ifn_cpu_load(file, "model.llm.", query, &layer->attn_query);
        if (status)
            return status;
    }
    char query[80];
    (void)snprintf(query, sizeof query, "attn_res.mlp_queries.%u", index);
    ifn_status status = ifn_cpu_load(file, "model.llm.", query, &layer->mlp_query);
    if (!status)
        status = ifn_cpu_expert_bind(checkpoint, index, IFN_CPU_EXPERT_W13, &layer->w13);
    if (!status)
        status = ifn_cpu_expert_bind(checkpoint, index, IFN_CPU_EXPERT_W2, &layer->w2);
    if (status)
        return status;
    if (index < IFN_INKLING_LOOP_START || index >= IFN_INKLING_LOOP_END)
        return IFN_OK;
    const char *parts[] = {"attn", "k", "v", "mlp"};
    for (size_t i = 0; i < 4; ++i) {
        char controller[100];
        (void)snprintf(controller, sizeof controller, "%scontrollers.%s.", prefix, parts[i]);
        ifn_cpu_controller *ctrl = &layer->controllers[i];
        status = ifn_cpu_load(file, controller, "down_weight", &ctrl->down);
        if (!status)
            status = ifn_cpu_load(file, controller, "forget_weight", &ctrl->forget);
        if (!status)
            status = ifn_cpu_load(file, controller, "gain_weight", &ctrl->gain);
        if (status)
            return status;
    }
    return IFN_OK;
}

ifn_status ifn_cpu_model_bind(const ifn_inkling_checkpoint *checkpoint, ifn_cpu_model *out) {
    if (!checkpoint || !out)
        return IFN_INVALID_ARGUMENT;
    ifn_cpu_model model = {0};
    ifn_status status = ifn_cpu_text_bind(checkpoint, &model.text);
    const ifn_safetensors *file = ifn_inkling_main_file(checkpoint);
    if (!status)
        status = ifn_cpu_load(file, "model.llm.", "attn_res.output_query", &model.output_query);
    if (!status)
        status = ifn_cpu_load(file, "model.llm.", "middle_cycle_cross_pass_queries", &model.cross);
    if (!status)
        status =
            ifn_cpu_load(file, "model.llm.", "middle_cycle_cross_pass_kv_queries", &model.cross_kv);
    for (unsigned i = 0; !status && i < IFN_INKLING_LAYERS; ++i)
        status = ifn_cpu_layer_bind(checkpoint, i, &model.layers[i]);
    if (!status)
        *out = model;
    return status;
}
