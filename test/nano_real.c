/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private host-only probe. Binary stdout is consumed by nano_real.py. */
#include "cpu/nemochonk/mixer.h"
#include "cpu/nemochonk/routed.h"
#include "cpu/nemochonk/sparse.h"
#include "cpu/mxfp8_encode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    ifn_nano_history lanes[2];
    ifn_nano_workspace mixer;
    ifn_nano_routed routed;
    float keys[2049 * 256], values[2049 * 256], index[2049 * 128];
    float q[4096], iq[512], coeff[4], scores[2049], out[4096];
    uint32_t ids[2048];
    float input[3072], logits[512], latent[768];
} ifn_nano_probe;

static bool ifn_write(const void *p, size_t n) {
    return fwrite(p, 1, n, stdout) == n;
}

static int ifn_trace_gdp(ifn_nano_checkpoint *owner, ifn_nano_probe *p) {
    ifn_nano_gdp g;
    if (ifn_nano_bind_gdp(owner->shards, 4, 0, &g))
        return 1;
    const size_t channels[] = {0, 31, 32, 1536, 3071, 0};
    ifn_nano_workspace *w = &p->mixer;
    for (size_t t = 0; t < 6; t++) {
        if (t == 5)
            memset(p->lanes, 0, sizeof p->lanes);
        ifn_nano_history *current = p->lanes + t % 2, *next = p->lanes + 1 - t % 2;
        memset(p->input, 0, sizeof p->input);
        p->input[channels[t]] = 1;
        if (ifn_nano_mixer(&g, ifn_cpu_bf16_dot, p->input, current, next, w, false))
            return 1;
        if (!ifn_write(w->projected, sizeof w->projected) || !ifn_write(w->conv, sizeof w->conv) ||
            !ifn_write(next->state, sizeof next->state) || !ifn_write(w->gated, sizeof w->gated) ||
            !ifn_write(w->output, sizeof w->output))
            return 1;
    }
    return 0;
}

static int ifn_trace_experts(ifn_nano_checkpoint *owner, ifn_nano_probe *p) {
    ifn_tensor_binding gate, down, bias;
    const uint64_t gate_shape[] = {512, 3072}, down_shape[] = {768, 3072};
    if (ifn_tensor_bind(owner->shards, 4, "layers.5.gate.weight", IFN_BF16, 2, gate_shape, &gate) ||
        ifn_tensor_bind(owner->shards, 4, "layers.5.routed_expert_down_proj.weight", IFN_BF16, 2,
                        down_shape, &down) ||
        ifn_tensor_bind(owner->shards, 4, "layers.5.router_biases", IFN_F32, 1, gate_shape, &bias))
        return 1;
    for (size_t i = 0; i < 3072; i++)
        p->input[i] = (float)((int)(i % 17) - 8) / 8;
    ifn_nano_routed *w = &p->routed;
    if (ifn_cpu_linear(ifn_cpu_bf16_dot, gate.data, 512, p->input, 3072, p->logits) ||
        ifn_cpu_linear(ifn_cpu_bf16_dot, down.data, 768, p->input, 3072, p->latent) ||
        ifn_nano_route(p->logits, bias.data, w))
        return 1;
    uint32_t ids[10];
    ifn_nano_expert views[10];
    for (size_t i = 0; i < 10; i++) {
        ids[i] = (uint32_t)w->chosen[i];
        if (ifn_nano_bind_expert(owner->shards, 4, 5, ids[i], views + i))
            return 1;
    }
    if (ifn_nano_reduce(views, p->latent, w))
        return 1;
    return !(ifn_write(p->logits, sizeof p->logits) && ifn_write(p->latent, sizeof p->latent) &&
             ifn_write(ids, sizeof ids) && ifn_write(w->weights, sizeof w->weights) &&
             ifn_write(w->individual, sizeof w->individual) && ifn_write(w->sum, sizeof w->sum));
}

/* Basis inputs at the projection boundaries. This isolates checkpoint
 * conversion and sparse arithmetic from indexer norms and cache casts. */
static int ifn_columns(ifn_nano_checkpoint *owner, const char *prefix, size_t rows, bool scaled,
                       size_t first, size_t count, float *out) {
    if (first % 32 || first >= 3072 || count > 3072 - first)
        return 1;
    char key[128];
    uint64_t shape[] = {rows, 3072};
    ifn_tensor_binding w, scales = {0};
    int n = snprintf(key, sizeof key, "%s.weight", prefix);
    if (n < 0 || (size_t)n >= sizeof key ||
        ifn_tensor_bind(owner->shards, 4, key, IFN_BF16, 2, shape, &w))
        return 1;
    if (scaled) {
        shape[1] = 96;
        n = snprintf(key, sizeof key, "%s.qscale_weight", prefix);
        if (n < 0 || (size_t)n >= sizeof key ||
            ifn_tensor_bind(owner->shards, 4, key, IFN_F32, 2, shape, &scales))
            return 1;
    }
    for (size_t r = 0; r < rows; r++) {
        for (size_t col = first; col < first + count; col += 32) {
            size_t block = 96 * r + col / 32;
            const uint8_t *src = w.data + 64 * block;
            float decoded[32];
            if (scaled) {
                uint8_t codes[32], scale;
                if (ifn_cpu_pack_mxfp8(src, scales.data + 4 * block, codes, &scale) ||
                    ifn_cpu_decode_mxfp8(codes, scale, decoded))
                    return 1;
            } else {
                for (size_t j = 0; j < 32; j++)
                    if (ifn_cpu_decode_bf16(src + 2 * j, decoded + j))
                        return 1;
            }
            for (size_t j = 0; j < 32 && col + j < first + count; j++)
                out[(col + j - first) * rows + r] = decoded[j];
        }
    }
    return !ifn_write(out, count * rows * sizeof *out);
}

static int ifn_trace_sparse(ifn_nano_checkpoint *owner, ifn_nano_probe *p) {
    if (ifn_columns(owner, "layers.5.attention.wk", 256, true, 0, 2049, p->keys) ||
        ifn_columns(owner, "layers.5.attention.wv", 256, true, 0, 2049, p->values) ||
        ifn_columns(owner, "layers.5.attention.indexer.wk", 128, false, 0, 2049, p->index) ||
        ifn_columns(owner, "layers.5.attention.wq", 4096, true, 2048, 1, p->q) ||
        ifn_columns(owner, "layers.5.attention.indexer.wq_b", 512, true, 2048, 1, p->iq) ||
        ifn_columns(owner, "layers.5.attention.indexer.weights_proj", 4, false, 2048, 1, p->coeff))
        return 1;
    if (ifn_nano_sparse(2049, p->index, p->iq, p->coeff, p->keys, p->values, p->q, p->scores,
                        p->ids, p->out))
        return 1;
    return !(ifn_write(p->ids, sizeof p->ids) && ifn_write(p->out, sizeof p->out));
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner;
    ifn_status status = ifn_nano_open(argv[1], 8192, NULL, &owner);
    if (status) {
        fprintf(stderr, "Nano admission failed (%u) %s\n", (unsigned)status, ifn_last_error());
        return 1;
    }
    ifn_nano_probe *probe = calloc(1, sizeof *probe);
    int failed = !probe || ifn_trace_gdp(&owner, probe) || ifn_trace_experts(&owner, probe) ||
                 ifn_trace_sparse(&owner, probe) || fflush(stdout);
    free(probe);
    ifn_nano_close(&owner);
    return failed;
}
