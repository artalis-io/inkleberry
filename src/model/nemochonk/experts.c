/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "experts.h"
#include <stdio.h>
#include <string.h>

ifn_status ifn_nano_bind_expert(ifn_safetensors *const *shards, size_t count, size_t layer,
                                size_t id, ifn_nano_expert *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_nano_expert){0};
    ifn_nano_config config;
    if (ifn_nano_configure(1, 1, &config) || layer >= strlen(config.pattern) ||
        config.pattern[layer + 1] != 'E' || id >= 512)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_expert e = {0};

    const struct {
        const char *name;
        uint64_t shape[2];
        ifn_tensor_binding *binding;
    } roles[] = {{"w1.weight", {4096, 384}, &e.w1},
                 {"w1.weight_scale", {4096, 24}, &e.s1},
                 {"w2.weight", {768, 2048}, &e.w2},
                 {"w2.weight_scale", {768, 128}, &e.s2}};

    for (size_t i = 0; i < sizeof roles / sizeof *roles; i++) {
        char key[128];
        int n = snprintf(key, sizeof key, "layers.%zu.experts.%zu.%s", layer, id, roles[i].name);
        if (n < 0 || (size_t)n >= sizeof key)
            return IFN_LIMIT;
        ifn_status status =
            ifn_tensor_bind(shards, count, key, IFN_U8, 2, roles[i].shape, roles[i].binding);
        if (status)
            return status;
    }
    e.id = id;
    *out = e;
    return IFN_OK;
}
