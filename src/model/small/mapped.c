/* SPDX-License-Identifier: Apache-2.0 */
#include "mapped.h"
#include "quant.h"
#include "internal.h"
#include "expert_storage.h"
#include "tensor_binding.h"
#include "small_checkpoint.h"
#include "sha256.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *name;
    ifn_dtype dtype;
    uint64_t shape[3];
} ifn_small_role;

static const uint8_t *ifn_small_named(const ifn_small_mapped *m, int layer, ifn_small_role role) {
    char key[192];
    int n = layer < 0 ? snprintf(key, sizeof key, "model.llm.%s", role.name)
                      : snprintf(key, sizeof key, "model.llm.layers.%d.%s", layer, role.name);
    if (n < 1 || (size_t)n >= sizeof key)
        return NULL;
    uint32_t rank = role.shape[2] ? 3 : role.shape[1] ? 2 : 1;
    ifn_tensor_binding binding;
    if (ifn_tensor_bind(m->shard, IFN_SMALL_MODEL_SHARDS, key, role.dtype, rank, role.shape,
                        &binding) != IFN_OK)
        return NULL;
    return binding.data;
}

static bool ifn_layer_map(ifn_small_mapped *m, int l) {
    const bool dyn = IFN_SMALL_GLOBAL_LAYER(l);
    const size_t hidden = IFN_SMALL_MODEL_HIDDEN, kv = IFN_SMALL_MODEL_KV;
    const size_t heads = IFN_SMALL_MODEL_HEADS, query_width = heads * IFN_SMALL_MODEL_HEAD;
    char query[80], mlp[80];
    snprintf(query, sizeof query, "attn_res.attn_queries.%d", l - 1);
    snprintf(mlp, sizeof mlp, "attn_res.mlp_queries.%d", l);
    /* Slot order belongs to the Small host. A null name denotes an absent
     * operand, never a fallback for a missing required tensor. */
    const ifn_small_role roles[] = {
        {"attn.wq_du.weight", IFN_BF16, {query_width, hidden}},
        {"attn.wk_dv.weight", IFN_BF16, {kv, hidden}},
        {"attn.wv_dv.weight", IFN_BF16, {kv, hidden}},
        {"attn.wr_du.weight", IFN_BF16, {heads * IFN_SMALL_MODEL_REL, hidden}},
        {"attn.gate_attn.weight", IFN_BF16, {query_width, hidden}},
        {"attn.attn_sink_proj.weight", IFN_BF16, {heads, hidden}},
        {"attn.wo_ud.weight", IFN_BF16, {hidden, query_width}},
        {"attn.q_l2_clip.scale", IFN_BF16, {heads, IFN_SMALL_MODEL_HEAD}},
        {"attn.rel_l2_clip.scale", IFN_BF16, {heads, IFN_SMALL_MODEL_REL}},
        {"attn.rel_logits_proj.proj", IFN_BF16, {IFN_SMALL_MODEL_REL, IFN_SMALL_MODEL_WINDOW}},
        {dyn ? "attn.k_sconv.static_w" : "attn.k_sconv.weight",
         IFN_BF16,
         {dyn ? 4 : kv, dyn ? kv : 1, dyn ? 0 : 4}},
        {dyn ? "attn.v_sconv.static_w" : "attn.v_sconv.weight",
         IFN_BF16,
         {dyn ? 4 : kv, dyn ? kv : 1, dyn ? 0 : 4}},
        {dyn ? "attn.k_sconv.weight_proj" : NULL, IFN_BF16, {32, hidden}},
        {dyn ? "attn.v_sconv.weight_proj" : NULL, IFN_BF16, {32, hidden}},
        {l ? query : NULL, IFN_F32, {dyn ? 3 : hidden, dyn ? hidden : 0}},
        {dyn ? "q_input_norm.weight" : "attn_norm.weight", IFN_BF16, {hidden}},
        {dyn ? "k_input_norm.weight" : NULL, IFN_BF16, {hidden}},
        {dyn ? "v_input_norm.weight" : NULL, IFN_BF16, {hidden}},
        {"attn_sconv.weight", IFN_BF16, {hidden, 1, 4}},
        {mlp, IFN_F32, {hidden}},
        {"mlp_norm.weight", IFN_BF16, {hidden}},
        {"mlp_sconv.weight", IFN_BF16, {hidden, 1, 4}},
        {"mlp.gate.weight", IFN_BF16, {IFN_SMALL_MODEL_EXPERTS, hidden}},
        {"mlp.gate.bias", IFN_F32, {IFN_SMALL_MODEL_EXPERTS}}};
    _Static_assert(sizeof roles / sizeof *roles == IFN_SMALL_MODEL_LAYER_WEIGHTS, "layer binding");
    for (int i = 0; i < IFN_SMALL_MODEL_LAYER_WEIGHTS; i++) {
        if (!roles[i].name)
            continue;
        m->layer[l][i] = ifn_small_named(m, i == 14 || i == 19 ? -1 : l, roles[i]);
        if (!m->layer[l][i])
            return false;
    }
    for (int bank = 0; bank < 2; bank++) {
        const bool nv = IFN_SMALL_NVFP4_LAYER(l);
        const size_t rows = bank ? hidden : 2 * IFN_SMALL_MODEL_INTERMEDIATE;
        const size_t cols = bank ? IFN_SMALL_MODEL_INTERMEDIATE : hidden;
        const size_t experts = IFN_SMALL_MODEL_EXPERTS;
        ifn_expert_storage storage;
        if (ifn_expert_storage_plan(nv ? IFN_STORAGE_NVFP4 : IFN_STORAGE_MXFP8, experts, rows, cols,
                                    &storage) != IFN_OK)
            return false;
        const ifn_small_role planes[] = {
            {"", storage.weights.dtype, {experts, rows, storage.weights.columns}},
            {"_scale", storage.scales.dtype, {experts, rows, storage.scales.columns}},
            {"_amax", IFN_F32, {experts}},
            {"_outer_scale_denominator", IFN_F32, {1}}};
        const size_t stride[] = {storage.weights.stride, storage.scales.stride};
        const uint8_t *data[4] = {0};
        for (int i = 0; i < (nv ? 4 : 2); i++) {
            char key[96];
            ifn_small_role role = planes[i];
            int n = snprintf(key, sizeof key, "mlp.experts.%s_weight%s", bank ? "w2" : "w13",
                             role.name);
            if (n < 1 || (size_t)n >= sizeof key)
                return false;
            role.name = key;
            data[i] = ifn_small_named(m, l, role);
            if (!data[i])
                return false;
        }
        for (int e = 0; e < IFN_SMALL_MODEL_EXPERTS; e++) {
            ifn_small_source *s = &m->expert[l][e];
            for (int i = 0; i < 2; i++) {
                s->part[2 * bank + i] = data[i] + stride[i] * e;
                s->bytes[2 * bank + i] = stride[i];
            }
            if (nv) {
                float a, d;
                memcpy(&a, data[2] + 4 * e, 4);
                memcpy(&d, data[3], 4);
                if (!(d > 0))
                    return false;
                s->scale[bank] = (float)((double)a / d);
            }
        }
    }
    return true;
}

void ifn_small_unmap(ifn_small_mapped *m) {
    for (int i = IFN_SMALL_MODEL_SHARDS - 1; i >= 0; i--)
        ifn_safetensors_close(m->shard[i]);
    memset(m, 0, sizeof *m);
}

static ifn_status ifn_map_one(const char *dir, const ifn_small_pin *pin, const ifn_options *o,
                              ifn_safetensors **out) {
    char path[4096], hex[65];
    unsigned char hash[32];
    int n = snprintf(path, sizeof path, "%s/%s", dir, pin->name);
    if (n < 0 || (size_t)n >= sizeof path)
        return IFN_LIMIT;
    ifn_status st = ifn_safetensors_open(path, o, out);
    if (st)
        return st;
    st = ifn_safetensors_sha256(*out, hash);
    if (st)
        return st;
    ifn_sha256_hex(hash, hex);
    return strcmp(hex, pin->digest) ? IFN_FORMAT : IFN_OK;
}

ifn_status ifn_small_map(ifn_small_mapped *m, const char *dir, const ifn_options *o) {
    if (!m || !dir || !*dir)
        return IFN_INVALID_ARGUMENT;
    memset(m, 0, sizeof *m);
    size_t n;
    const ifn_small_pin *pin = ifn_small_checkpoint_pins(&n);
    if (n != IFN_SMALL_MODEL_SHARDS + 4)
        return IFN_FORMAT;
    for (int i = 0; i < 4; i++) {
        ifn_small_inventory inventory;
        ifn_status st = ifn_small_verify_file(dir, pin + i, o, &inventory);
        if (st)
            return st;
    }
    ifn_status result[IFN_SMALL_MODEL_SHARDS];
    /* Each shard owns its descriptor. Custom allocators need not be thread-safe. */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(16) if (!o)
#endif
    for (int i = 0; i < IFN_SMALL_MODEL_SHARDS; i++)
        result[i] = ifn_map_one(dir, pin + 4 + i, o, &m->shard[i]);
    for (int i = 0; i < IFN_SMALL_MODEL_SHARDS; i++)
        if (result[i]) {
            ifn_small_unmap(m);
            return result[i];
        }
    const size_t hidden = IFN_SMALL_MODEL_HIDDEN, vocab = IFN_SMALL_MODEL_VOCAB_PADDED;
    m->embed = ifn_small_named(m, -1, (ifn_small_role){"embed.weight", IFN_BF16, {vocab, hidden}});
    m->norm = ifn_small_named(m, -1, (ifn_small_role){"embed_norm.weight", IFN_BF16, {hidden}});
    m->query = ifn_small_named(m, -1, (ifn_small_role){"attn_res.output_query", IFN_F32, {hidden}});
    m->final = ifn_small_named(m, -1, (ifn_small_role){"norm.weight", IFN_BF16, {hidden}});
    m->head = ifn_small_named(m, -1, (ifn_small_role){"unembed.weight", IFN_BF16, {vocab, hidden}});
    bool ok = m->embed && m->norm && m->query && m->final && m->head;
    for (int i = 0; i < IFN_SMALL_MODEL_LAYERS && ok; i++)
        ok = ifn_layer_map(m, i);
    if (!ok)
        ifn_small_unmap(m);
    return ok ? IFN_OK : IFN_FORMAT;
}
