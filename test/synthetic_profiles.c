/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../apps/serve/serve_tokenizer.h"
#include <string.h>

static void ifn_synthetic_io_close(void *context) {
    (void)context;
}

static ifn_status ifn_synthetic_open(const ifn_serve_options *options, const char *identity,
                                     ifn_serve_io *io) {
    (void)options;
    *io = (ifn_serve_io){0};
    if (!identity ||
        strcmp(identity, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"))
        return IFN_FORMAT;
    io->close = ifn_synthetic_io_close;
    return IFN_OK;
}

const ifn_serve_profile *ifn_serve_profiles(size_t *count) {
    static const ifn_serve_adapter adapter = {
        .format_id = "synthetic", .max_top_k = 262147, .open = ifn_synthetic_open};
    static const ifn_serve_model model = {
        .adapter = &adapter, .alias = "letter", .aggregate_id = "countdown"};
    static const ifn_serve_profile profile = {
        .name = "countdown", .model = &model, .latency = true, .max_context = 64};
    *count = 1;
    return &profile;
}
