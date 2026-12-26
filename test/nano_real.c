/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private host-only probe. Binary stdout is consumed by nano_real.py. */
#include "cpu/nemochonk/mixer.h"
#include "cpu/nemochonk/routed.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    ifn_nano_history lanes[2];
    ifn_nano_workspace mixer;
    ifn_nano_routed routed;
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
                 fflush(stdout);
    free(probe);
    ifn_nano_close(&owner);
    return failed;
}
