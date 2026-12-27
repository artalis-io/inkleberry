/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "tekken.h"
#include "checkpoint.h"
#include "tokenizer.h"
#include "json.h"
#include <string.h>

/* Embed the existing byte vocabulary and decode implementation. No
 * ByteLevel merge table or public tokenizer handle escapes this adapter. */
struct ifn_nano_vocab {
    ifn_tokenizer table;
    ifn_token_entry entries[262144];
    uint32_t slots[524288];
    unsigned char bytes[2127923];
};

static bool ifn_nano_base64(const char *text, unsigned char *out, size_t room, size_t *size) {
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned bits = 0, used = 0;
    size_t n = 0, i = 0;
    while (text[i] && text[i] != '=') {
        const char *p = strchr(alphabet, text[i++]);
        if (!p)
            return false;
        bits = (bits << 6) | (unsigned)(p - alphabet);
        used += 6;
        if (used >= 8) {
            used -= 8;
            if (n >= room)
                return false;
            out[n++] = (unsigned char)(bits >> used);
        }
    }
    if (!n || used == 6 || (bits & ((1u << used) - 1u)) ||
        strcmp(text + i, used == 4   ? "=="
                         : used == 2 ? "="
                                     : ""))
        return false;
    *size = n;
    return true;
}

static bool ifn_nano_field(ifn_json *j, const char *key) {
    char name[32];
    return ifn_json_string(j, name, sizeof name) && !strcmp(name, key) && ifn_json_take(j, ':');
}

static bool ifn_nano_load_vocab(ifn_tokenizer *t, const ifn_file_map *map) {
    ifn_json j = {map->data, map->size, 0};
    if (!ifn_json_take(&j, '{') || !ifn_nano_field(&j, "config") || !ifn_json_skip(&j, 0) ||
        !ifn_json_take(&j, ',') || !ifn_nano_field(&j, "vocab") || !ifn_json_take(&j, '['))
        return false;
    for (size_t id = 1000; id < t->id_count; id++) {
        uint64_t rank;
        char encoded[1370];
        if ((id != 1000 && !ifn_json_take(&j, ',')) || !ifn_json_take(&j, '{') ||
            !ifn_nano_field(&j, "rank") || !ifn_json_u64(&j, &rank) || rank != id - 1000 ||
            !ifn_json_take(&j, ',') || !ifn_nano_field(&j, "token_bytes") ||
            !ifn_json_string(&j, encoded, sizeof encoded) || !ifn_json_take(&j, ',') ||
            !ifn_nano_field(&j, "token_str"))
            return false;
        /* Only after whole-file authentication. The display field can contain
         * escaped NUL, which the shared JSON text reader deliberately rejects.
         * The pinned file has exactly one display value per line. */
        const unsigned char *end = memchr(j.data + j.pos, '\n', j.size - j.pos);
        if (!end)
            return false;
        j.pos = (size_t)(end - j.data);
        if (!ifn_json_take(&j, '}'))
            return false;
        size_t n;
        unsigned char *piece = t->arena + t->arena_used;
        if (!ifn_nano_base64(encoded, piece, t->arena_size - t->arena_used, &n) ||
            ifn_vocab_lookup(t, piece, n) >= 0)
            return false;
        if (rank < 256 && (n != 1 || *piece != rank))
            return false;
        size_t slot = (size_t)ifn_token_hash(piece, n) & (t->vocab_slots - 1);
        while (t->vocab[slot])
            slot = (slot + 1) & (t->vocab_slots - 1);
        t->entries[id] = (ifn_token_entry){(uint32_t)t->arena_used, (uint32_t)n, true, false};
        t->vocab[slot] = (uint32_t)id + 1;
        t->arena_used += n;
    }
    return ifn_json_take(&j, ']') && t->arena_used == t->arena_size;
}

void ifn_nano_vocab_close(ifn_nano_vocab *v) {
    if (v)
        v->table.allocator.release(v->table.allocator.context, v);
}

ifn_status ifn_nano_vocab_open(const char *root, const ifn_options *options, ifn_nano_vocab **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    ifn_options allocator;
    ifn_status status = ifn_options_resolve(options, &allocator);
    if (status)
        return status;
    ifn_file_map map;
    status = ifn_nano_map_tekken(root, &allocator, &map);
    if (status)
        return status;
    ifn_nano_vocab *v = allocator.allocate(allocator.context, sizeof *v);
    if (!v)
        status = IFN_OUT_OF_MEMORY;
    else {
        memset(v, 0, sizeof *v);
        v->table.allocator = allocator;
        v->table.entries = v->entries;
        v->table.id_count = 262144;
        v->table.vocab = v->slots;
        v->table.vocab_slots = 524288;
        v->table.arena = v->bytes;
        v->table.arena_size = sizeof v->bytes;
        if (!ifn_nano_load_vocab(&v->table, &map)) {
            ifn_nano_vocab_close(v);
            status = IFN_FORMAT;
        } else
            *out = v;
    }
    ifn_file_map_close(&map);
    return status;
}

ifn_status ifn_nano_decode(const ifn_nano_vocab *v, uint32_t id, const void **out, size_t *size) {
    return ifn_tokenizer_decode(v ? &v->table : NULL, id < 262144 ? (int32_t)id : -1, 0, out, size);
}

int32_t ifn_nano_rank(const ifn_nano_vocab *v, const void *p, size_t n) {
    return v && p && n && n <= 1024 ? ifn_vocab_lookup(&v->table, p, n) : -1;
}

ifn_status ifn_nano_reply_push(ifn_nano_reply *reply, uint32_t id, bool *visible) {
    if (!visible)
        return IFN_INVALID_ARGUMENT;
    *visible = false;
    if (!reply)
        return IFN_INVALID_ARGUMENT;
    if (reply->failure)
        return reply->failure;
    if (reply->done)
        reply->failure = IFN_FORMAT;
    else if (reply->count >= 8192)
        reply->failure = IFN_LIMIT;
    else if (id == 2 && !reply->thinking)
        reply->done = true;
    else if (id == 34 && !reply->count)
        reply->thinking = true;
    else if (id == 35 && reply->thinking)
        reply->thinking = false;
    else if (id >= 262144 || id == 2 || id == 34 || id == 35)
        reply->failure = IFN_FORMAT;
    else if (id < 1000)
        reply->failure = IFN_UNSUPPORTED;
    else
        *visible = !reply->thinking;
    if (!reply->failure)
        ++reply->count;
    return reply->failure;
}

ifn_status ifn_nano_answer(const uint32_t *tokens, size_t count, size_t *start) {
    if (!start)
        return IFN_INVALID_ARGUMENT;
    *start = 0;
    if (!tokens || !count)
        return IFN_INVALID_ARGUMENT;
    if (count > 8192)
        return IFN_LIMIT;
    if (tokens[count - 1] != 2)
        return IFN_FORMAT;
    ifn_nano_reply reply = {0};
    size_t first = count - 1;
    for (size_t i = 0; i < count; ++i) {
        bool visible;
        ifn_status status = ifn_nano_reply_push(&reply, tokens[i], &visible);
        if (status)
            return status;
        if (visible && first == count - 1)
            first = i;
    }
    *start = first;
    return IFN_OK;
}
