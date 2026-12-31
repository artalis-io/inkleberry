/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "checkpoint.h"
#include "internal.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    const char *name;
    uint64_t bytes;
    const char *digest;
    size_t prefix;
    const char *header;
} ifn_nano_pin;

#include "nano_pins.inc"

ifn_status ifn_nano_configure(size_t context, size_t batch, ifn_nano_config *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_nano_config){0};
    if (!context || context > 8192 || batch != 1)
        return IFN_LIMIT;
    uint64_t mapped = 0;
    for (size_t i = 3; i < 7; i++) {
        if (ifn_nano_files[i].bytes > UINT64_MAX - mapped)
            return IFN_LIMIT;
        mapped += ifn_nano_files[i].bytes;
    }
    *out = (ifn_nano_config){"mistralai/NemoChonk-Nano-95B-A7B-Preview",
                             IFN_NANO_REVISION,
                             IFN_NANO_PATTERN,
                             context,
                             32 * 24 * 64 * 128 * sizeof(float),
                             32 * 3 * (3072 + 9216 + 4608) * sizeof(float),
                             8 * context * 2 * 256 * sizeof(float),
                             8 * context * 128 * sizeof(float),
                             context * sizeof(float) +
                                 (context < 2048 ? context : 2048) * sizeof(uint32_t),
                             mapped,
                             ifn_nano_files[2].digest};
    return IFN_OK;
}

void ifn_nano_close(ifn_nano_checkpoint *owner) {
    if (!owner)
        return;
    for (size_t i = 0; i < 4; i++) {
        ifn_safetensors_close(owner->shards[i]);
        if (owner->maps[i].data)
            ifn_file_map_close(&owner->maps[i]);
    }
    *owner = (ifn_nano_checkpoint){0};
}

static ifn_status ifn_nano_digest(const unsigned char *data, size_t bytes, const char *expected) {
    unsigned char hash[32];
    char hex[65];
    if (!ifn_sha256_hash(data, bytes, hash))
        return IFN_LIMIT;
    ifn_sha256_hex(hash, hex);
    return strcmp(hex, expected) ? IFN_FORMAT : IFN_OK;
}

static ifn_status ifn_nano_map(const char *root, const ifn_nano_pin *pin,
                               const ifn_options *options, ifn_file_map *map) {
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/%s", root, pin->name);
    if (n < 0 || (size_t)n >= sizeof path || pin->bytes > SIZE_MAX || pin->prefix > pin->bytes)
        return IFN_LIMIT;
    return ifn_file_map_open(path, (size_t)pin->bytes, (size_t)pin->bytes, options, map);
}

ifn_status ifn_nano_open(const char *root, size_t context, const ifn_options *options,
                         ifn_nano_checkpoint *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_nano_checkpoint){0};
    if (!root || !*root)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_checkpoint candidate = {0};
    ifn_status status = ifn_nano_configure(context, 1, &candidate.config);
    ifn_options allocator;
    if (!status)
        status = ifn_options_resolve(options, &allocator);
    /* Exact metadata identity fixes topology, quantization and shard membership.
     * Reject every header mismatch before scanning any weight payload. */
    for (size_t i = 0; !status && i < 3; i++) {
        ifn_file_map map = {0};
        status = ifn_nano_map(root, &ifn_nano_files[i], &allocator, &map);
        if (!status) {
            status = ifn_nano_digest(map.data, map.size, ifn_nano_files[i].digest);
            ifn_file_map_close(&map);
        }
    }
    size_t tensors = 0;
    for (size_t i = 0; !status && i < 4; i++) {
        const ifn_nano_pin *pin = &ifn_nano_files[i + 3];
        ifn_file_map *map = &candidate.maps[i];
        status = ifn_nano_map(root, pin, &allocator, map);
        if (!status)
            status = ifn_nano_digest(map->data, pin->prefix, pin->header);
        if (!status)
            status = ifn_safetensors_open_ordered(map->data, map->size, &allocator,
                                                  &candidate.shards[i]);
        if (!status)
            tensors += ifn_safetensors_count(candidate.shards[i]);
    }
    if (!status && tensors != 60861)
        status = IFN_FORMAT;
    for (size_t i = 0; !status && i < 4; i++)
        status = ifn_nano_digest(candidate.maps[i].data, candidate.maps[i].size,
                                 ifn_nano_files[i + 3].digest);
    if (status)
        ifn_nano_close(&candidate);
    else
        *out = candidate;
    return status;
}

ifn_status ifn_nano_map_tekken(const char *root, const ifn_options *resolved, ifn_file_map *map) {
    if (!map)
        return IFN_INVALID_ARGUMENT;
    *map = (ifn_file_map){0};
    if (!root || !*root || !resolved)
        return IFN_INVALID_ARGUMENT;
    const ifn_nano_pin *pin = ifn_nano_files + 2;
    ifn_status status = ifn_nano_map(root, pin, resolved, map);
    if (status)
        return status;
    status = ifn_nano_digest(map->data, map->size, pin->digest);
    if (status)
        ifn_file_map_close(map);
    return status;
}
