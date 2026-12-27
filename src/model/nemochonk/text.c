/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "text.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *role;
    size_t rows, cols;
    const uint8_t **out;
} ifn_nano_role;

static ifn_status ifn_nano_roles(const ifn_nano_checkpoint *owner, size_t layer,
                                 const ifn_nano_role *roles, size_t count) {
    for (size_t i = 0; i < count; i++) {
        const ifn_nano_role *r = &roles[i];
        char key[160];
        int n = layer == SIZE_MAX ? snprintf(key, sizeof key, "%s", r->role)
                                  : snprintf(key, sizeof key, "layers.%zu.%s", layer, r->role);
        if (n < 0 || (size_t)n >= sizeof key)
            return IFN_LIMIT;
        uint64_t shape[] = {r->rows, r->cols};
        ifn_tensor_binding view;
        ifn_status status =
            ifn_tensor_bind(owner->shards, 4, key, IFN_BF16, r->cols ? 2 : 1, shape, &view);
        if (status)
            return status;
        *r->out = view.data;
    }
    return IFN_OK;
}

static ifn_status ifn_nano_matrix(const ifn_nano_checkpoint *owner, size_t layer,
                                  const char *prefix, size_t rows, size_t cols,
                                  ifn_nano_scaled *out) {
    ifn_tensor_binding views[2];
    for (size_t i = 0; i < 2; i++) {
        char key[160];
        int n = snprintf(key, sizeof key, "layers.%zu.%s.%s", layer, prefix,
                         i ? "qscale_weight" : "weight");
        if (n < 0 || (size_t)n >= sizeof key)
            return IFN_LIMIT;
        uint64_t shape[] = {rows, i ? cols / 32 : cols};
        ifn_status status =
            ifn_tensor_bind(owner->shards, 4, key, i ? IFN_F32 : IFN_BF16, 2, shape, views + i);
        if (status)
            return status;
    }
    *out = (ifn_nano_scaled){views[0].data, views[1].data, rows, cols};
    return IFN_OK;
}

static ifn_status ifn_nano_connections(const ifn_nano_checkpoint *owner, size_t layer, bool feed,
                                       ifn_nano_connection *c) {
    const ifn_nano_role roles[] = {
        {feed ? "ffn_norm.weight" : "attention_norm.weight", 3072, 0, &c->norm},
        {feed ? "ffn_connection.reader.read_logit" : "attention_connection.reader.read_logit", 3, 0,
         &c->read},
        {feed ? "ffn_connection.writer.write_logit" : "attention_connection.writer.write_logit", 3,
         0, &c->write},
        {feed ? "ffn_connection.writer.discount.retention_logit"
              : "attention_connection.writer.discount.retention_logit",
         3, 0, &c->retention}};
    return ifn_nano_roles(owner, layer, roles, sizeof roles / sizeof *roles);
}

static ifn_status ifn_nano_bind_sparse(const ifn_nano_checkpoint *owner, size_t layer,
                                       ifn_nano_attention *a) {
    const ifn_nano_role roles[] = {{"attention.indexer.wk.weight", 128, 3072, &a->ik},
                                   {"attention.indexer.weights_proj.weight", 4, 3072, &a->coeff},
                                   {"attention.indexer.q_input_norm.weight", 3072, 0, &a->q_gain},
                                   {"attention.indexer.q_input_norm.bias", 3072, 0, &a->q_bias},
                                   {"attention.indexer.k_norm.weight", 128, 0, &a->k_gain},
                                   {"attention.indexer.k_norm.bias", 128, 0, &a->k_bias}};
    ifn_status status = ifn_nano_roles(owner, layer, roles, sizeof roles / sizeof *roles);
    if (!status)
        status = ifn_nano_matrix(owner, layer, "attention.wq", 4096, 3072, &a->q);
    if (!status)
        status = ifn_nano_matrix(owner, layer, "attention.wk", 256, 3072, &a->k);
    if (!status)
        status = ifn_nano_matrix(owner, layer, "attention.wv", 256, 3072, &a->v);
    if (!status)
        status = ifn_nano_matrix(owner, layer, "attention.wo", 3072, 4096, &a->o);
    if (!status)
        status = ifn_nano_matrix(owner, layer, "attention.indexer.wq_b", 512, 3072, &a->iq);
    return status;
}

static ifn_status ifn_nano_bind_router(const ifn_nano_checkpoint *owner, size_t layer,
                                       ifn_nano_router *r) {
    const ifn_nano_role roles[] = {{"shortcut_moe_reader.read_logit", 3, 0, &r->shortcut.read},
                                   {"shortcut_moe_pre_norm.weight", 3072, 0, &r->shortcut.norm},
                                   {"gate.weight", 512, 3072, &r->gate},
                                   {"routed_expert_down_proj.weight", 768, 3072, &r->down},
                                   {"routed_expert_norm.weight", 768, 0, &r->norm},
                                   {"routed_expert_up_proj.weight", 3072, 768, &r->up}};
    ifn_status status = ifn_nano_roles(owner, layer, roles, sizeof roles / sizeof *roles);
    if (status)
        return status;
    char key[64];
    int n = snprintf(key, sizeof key, "layers.%zu.router_biases", layer);
    if (n < 0 || (size_t)n >= sizeof key)
        return IFN_LIMIT;
    ifn_tensor_binding bias;
    uint64_t width = 512;
    status = ifn_tensor_bind(owner->shards, 4, key, IFN_F32, 1, &width, &bias);
    if (!status)
        r->bias = bias.data;
    return status;
}

static ifn_status ifn_nano_bind_block(const ifn_nano_checkpoint *owner, size_t layer,
                                      ifn_nano_block *b) {
    const char *pattern = owner->config.pattern;
    b->layer = layer;
    b->mixer = pattern[layer];
    ifn_status status = ifn_nano_connections(owner, layer, false, &b->attention);
    if (status)
        return status;
    status = b->mixer == 'M' ? ifn_nano_bind_gdp(owner->shards, 4, layer, &b->gdp)
                             : ifn_nano_bind_sparse(owner, layer, &b->sparse);
    if (status)
        return status;
    char next = pattern[layer + 1];
    if (next != 'E' && next != '-')
        return IFN_OK;
    b->ffn = next;
    bool moe = next == 'E';
    size_t index = moe ? layer : layer + 1;
    size_t hidden = moe ? 4096 : 12288;
    status = ifn_nano_connections(owner, index, true, &b->feed);
    if (!status && moe)
        status = ifn_nano_bind_router(owner, index, &b->router);
    if (!status)
        status = ifn_nano_matrix(owner, index, moe ? "shared_experts.w1" : "ffn.ffn.w1", hidden,
                                 3072, &b->w1);
    if (!status)
        status = ifn_nano_matrix(owner, index, moe ? "shared_experts.w2" : "ffn.ffn.w2", 3072,
                                 hidden, &b->w2);
    return status;
}

ifn_status ifn_nano_bind_text(const ifn_nano_checkpoint *owner, ifn_nano_text *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_nano_text){0};
    if (!owner || !owner->config.pattern)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_config config;
    if (ifn_nano_configure(owner->config.context, 1, &config) ||
        strcmp(config.pattern, owner->config.pattern))
        return IFN_FORMAT;
    const ifn_nano_role global[] = {{"tok_embeddings.weight", 262144, 3072, &out->embedding},
                                    {"output.weight", 262144, 3072, &out->output},
                                    {"wide_residual_readout.read_logit", 3, 0, &out->readout.read},
                                    {"norm.weight", 3072, 0, &out->readout.norm}};
    ifn_status status = ifn_nano_roles(owner, SIZE_MAX, global, sizeof global / sizeof *global);
    size_t count = 0;
    for (size_t i = 0; !status && config.pattern[i]; i++) {
        if (config.pattern[i] != 'M' && config.pattern[i] != '*')
            continue;
        if (count >= sizeof out->blocks / sizeof *out->blocks) {
            status = IFN_LIMIT;
            break;
        }
        status = ifn_nano_bind_block(owner, i, &out->blocks[count++]);
    }
    if (!status && count != sizeof out->blocks / sizeof *out->blocks)
        status = IFN_FORMAT;
    if (status)
        *out = (ifn_nano_text){0};
    else
        out->owner = owner;
    return status;
}
