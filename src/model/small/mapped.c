/* SPDX-License-Identifier: Apache-2.0 */
#include "mapped.h"
#include "quant.h"
#include "internal.h"
#include "small_checkpoint.h"
#include "sha256.h"
#include <stdio.h>
#include <string.h>

static const uint8_t *ifn_named(ifn_small_mapped *m, int layer, const char *name, size_t expected) {
    char key[192];
    int n = layer < 0 ? snprintf(key, sizeof key, "model.llm.%s", name)
                      : snprintf(key, sizeof key, "model.llm.layers.%d.%s", layer, name);
    if (n < 1 || (size_t)n >= sizeof key)
        return NULL;
    for (int i = 0; i < IFN_SMALL_MODEL_SHARDS; i++) {
        const void *address;
        size_t bytes;
        if (!ifn_safetensors_named_data(m->shard[i], key, &address, &bytes))
            return !expected || bytes == expected ? address : NULL;
    }
    return NULL;
}

static bool ifn_layer_map(ifn_small_mapped *m, int l) {
    bool dyn = l % IFN_SMALL_MODEL_BLOCK == IFN_SMALL_MODEL_BLOCK - 1;
    char query[80], mlp[80];
    snprintf(query, sizeof query, "attn_res.attn_queries.%d", l - 1);
    snprintf(mlp, sizeof mlp, "attn_res.mlp_queries.%d", l);
    const char *names[] = {"attn.wq_du.weight",
                           "attn.wk_dv.weight",
                           "attn.wv_dv.weight",
                           "attn.wr_du.weight",
                           "attn.gate_attn.weight",
                           "attn.attn_sink_proj.weight",
                           "attn.wo_ud.weight",
                           "attn.q_l2_clip.scale",
                           "attn.rel_l2_clip.scale",
                           "attn.rel_logits_proj.proj",
                           dyn ? "attn.k_sconv.static_w" : "attn.k_sconv.weight",
                           dyn ? "attn.v_sconv.static_w" : "attn.v_sconv.weight",
                           dyn ? "attn.k_sconv.weight_proj" : NULL,
                           dyn ? "attn.v_sconv.weight_proj" : NULL,
                           l ? query : NULL,
                           dyn ? "q_input_norm.weight" : "attn_norm.weight",
                           dyn ? "k_input_norm.weight" : NULL,
                           dyn ? "v_input_norm.weight" : NULL,
                           "attn_sconv.weight",
                           mlp,
                           "mlp_norm.weight",
                           "mlp_sconv.weight",
                           "mlp.gate.weight",
                           "mlp.gate.bias"};
    _Static_assert(sizeof names / sizeof *names == IFN_SMALL_MODEL_LAYER_WEIGHTS, "layer binding");
    for (int i = 0; i < IFN_SMALL_MODEL_LAYER_WEIGHTS; i++) {
        if (names[i] && !(m->layer[l][i] = ifn_named(m, i == 14 || i == 19 ? -1 : l, names[i], 0)))
            return false;
    }
    for (int bank = 0; bank < 2; bank++) {
        const char *suffix[] = {"", "_scale", "_amax", "_outer_scale_denominator"};
        const uint8_t *data[4];
        bool nv = IFN_SMALL_NVFP4_LAYER(l);
        size_t elements = (size_t)IFN_SMALL_MODEL_HIDDEN *
                          (bank ? IFN_SMALL_MODEL_INTERMEDIATE : 2 * IFN_SMALL_MODEL_INTERMEDIATE);
        size_t stride[] = {elements / (nv ? IFN_NVFP4_VALUES_PER_BYTE : 1),
                           elements / (nv ? IFN_NVFP4_BLOCK_VALUES : IFN_MXFP8_BLOCK_VALUES), 4, 4};
        for (int i = 0; i < (nv ? 4 : 2); i++) {
            char key[96];
            snprintf(key, sizeof key, "mlp.experts.%s_weight%s", bank ? "w2" : "w13", suffix[i]);
            data[i] = ifn_named(m, l, key, stride[i] * (i == 3 ? 1 : IFN_SMALL_MODEL_EXPERTS));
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
    m->embed = ifn_named(m, -1, "embed.weight", 0);
    m->norm = ifn_named(m, -1, "embed_norm.weight", 0);
    m->query = ifn_named(m, -1, "attn_res.output_query", 0);
    m->final = ifn_named(m, -1, "norm.weight", 0);
    m->head = ifn_named(m, -1, "unembed.weight", 0);
    bool ok = m->embed && m->norm && m->query && m->final && m->head;
    for (int i = 0; i < IFN_SMALL_MODEL_LAYERS && ok; i++)
        ok = ifn_layer_map(m, i);
    if (!ok)
        ifn_small_unmap(m);
    return ok ? IFN_OK : IFN_FORMAT;
}
