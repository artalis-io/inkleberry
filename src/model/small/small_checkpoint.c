/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "small_checkpoint.h"
#include "file_map.h"
#include "internal.h"
#include <stdio.h>
#include <string.h>

const ifn_small_pin *ifn_small_checkpoint_pins(size_t *count) {
    static const ifn_small_pin pins[] = {
#include "small_checkpoint_pins.inc"
    };
    *count = sizeof pins / sizeof *pins;
    return pins;
}

/* Validate the same read-only bytes that were parsed. Callers must keep the
 * backing store immutable. A preflight receipt does not authorize later opens. */
ifn_status ifn_small_verify_file(const char *root, const ifn_small_pin *pin,
                                 const ifn_options *options, ifn_small_inventory *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_small_inventory){0};
    if (!pin || !root || !*root || !pin->bytes || pin->bytes > SIZE_MAX)
        return IFN_INVALID_ARGUMENT;
    char path[4096];
    int length = snprintf(path, sizeof path, "%s/%s", root, pin->name);
    if (length < 0 || (size_t)length >= sizeof path)
        return IFN_LIMIT;
    ifn_options allocator;
    ifn_status status = ifn_options_resolve(options, &allocator);
    if (status != IFN_OK)
        return status;
    ifn_file_map map;
    status = ifn_file_map_open(path, (size_t)pin->bytes, (size_t)pin->bytes, &allocator, &map);
    if (status != IFN_OK)
        return status;
    ifn_safetensors *file = NULL;
    if (pin->shard)
        status = ifn_safetensors_open_memory(map.data, map.size, &allocator, &file);
    unsigned char hash[32];
    char hex[65];
    if (status == IFN_OK) {
        if (!ifn_sha256_hash(map.data, map.size, hash))
            status = IFN_LIMIT;
        else {
            ifn_sha256_hex(hash, hex);
            if (strcmp(hex, pin->digest))
                status = IFN_FORMAT;
        }
    }
    if (status == IFN_OK && file) {
        out->mapped = map.size;
        out->tensors = ifn_safetensors_count(file);
        out->payload = ifn_safetensors_data_bytes(file);
    }
    ifn_safetensors_close(file);
    ifn_file_map_close(&map);
    return status;
}
