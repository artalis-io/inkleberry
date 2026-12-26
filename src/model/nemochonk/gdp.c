/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "gdp.h"
#include <stdio.h>
#include <string.h>

ifn_status ifn_nano_bind_gdp(ifn_safetensors *const *shards, size_t count, size_t layer,
                             ifn_nano_gdp *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_nano_gdp){0};
    ifn_nano_config config;
    if (ifn_nano_configure(1, 1, &config) || layer >= strlen(config.pattern) ||
        config.pattern[layer] != 'M')
        return IFN_INVALID_ARGUMENT;
    ifn_nano_gdp g = {0};

    const struct {
        const char *name;
        uint64_t shape[2];
        const uint8_t **data;
    } roles[] = {
        {"wq.weight", {3072, 3072}, &g.q},         {"wk.weight", {9216, 3072}, &g.k},
        {"wv.weight", {4608, 3072}, &g.v},         {"wo_gate.weight", {1536, 3072}, &g.gate},
        {"w_decay.weight", {24, 3072}, &g.decay},  {"w_beta.weight", {72, 3072}, &g.beta},
        {"wo.weight", {3072, 1536}, &g.out},       {"q_conv1d.weight", {3072, 4}, &g.q_taps},
        {"k_conv1d.weight", {9216, 4}, &g.k_taps}, {"v_conv1d.weight", {4608, 4}, &g.v_taps},
        {"decay.A_log", {24, 0}, &g.a_log},        {"decay.dt_bias", {24, 0}, &g.dt},
        {"o_norm.weight", {1536, 0}, &g.gain}};

    for (size_t i = 0; i < sizeof roles / sizeof *roles; i++) {
        char key[128];
        int n = snprintf(key, sizeof key, "layers.%zu.attention.%s", layer, roles[i].name);
        if (n < 0 || (size_t)n >= sizeof key)
            return IFN_LIMIT;
        ifn_tensor_binding binding;
        ifn_status status = ifn_tensor_bind(shards, count, key, IFN_BF16, roles[i].shape[1] ? 2 : 1,
                                            roles[i].shape, &binding);
        if (status)
            return status;
        *roles[i].data = binding.data;
    }
    *out = g;
    return IFN_OK;
}
