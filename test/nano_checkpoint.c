/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/checkpoint.h"
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    ifn_nano_config config;
    if (ifn_nano_configure(0, 1, &config) != IFN_LIMIT ||
        ifn_nano_configure(8193, 1, &config) != IFN_LIMIT ||
        ifn_nano_configure(1, 2, &config) != IFN_LIMIT || config.pattern ||
        ifn_nano_configure(8192, 1, &config) || strlen(config.pattern) != 72 ||
        config.gdp_bytes != 25165824 || config.kv_bytes != 134217728 ||
        config.conv_bytes != 6488064 || config.index_bytes != 33554432 ||
        config.selection_bytes != 40960)
        return 1;
    if (!config.mapped_bytes || !config.tokenizer_digest || strlen(config.tokenizer_digest) != 64)
        return 1;
    ifn_nano_checkpoint owner;
    if (ifn_nano_open(".", 0, NULL, &owner) != IFN_LIMIT || owner.config.context ||
        ifn_nano_open("", 1, NULL, &owner) != IFN_INVALID_ARGUMENT)
        return 1;
    ifn_nano_close(&owner);
    if (argc == 1)
        return 0;
    if (argc != 2)
        return 1;
    ifn_status status = ifn_nano_open(argv[1], 8192, NULL, &owner);
    if (!status) {
        uint64_t mapped = 0;
        for (size_t i = 0; i < 4; i++)
            mapped += owner.maps[i].size;
        if (mapped != config.mapped_bytes)
            status = IFN_FORMAT;
    }
    if (!status)
        printf("Verified %s at %s\n", owner.config.repository, owner.config.revision);
    else
        fprintf(stderr, "Nano admission failed (%d)\n", (int)status);
    ifn_nano_close(&owner);
    return status != IFN_OK;
}
