/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "tekken.h"
#include "tokenizer.h"
#include <string.h>

enum { IFN_T_UPPER = 1, IFN_T_LOWER = 2, IFN_T_LETTER = 4, IFN_T_NUMBER = 8, IFN_T_SPACE = 16 };

static unsigned ifn_nano_class(uint32_t cp) {
    static const struct {
        uint32_t first, flags;
    } ranges[] = {

#include "tekken_classes.inc"
    };
    size_t lo = 0, hi = sizeof ranges / sizeof *ranges;
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp >= ranges[mid].first)
            lo = mid;
        else
            hi = mid;
    }
    return ranges[lo].flags;
}

static bool ifn_nano_newline(uint32_t c) {
    return c == 10 || c == 13;
}

/* Match the two case-sensitive branches, including the greedy overlap of
 * marks and uncased letters. Zero means neither branch matched. */
static size_t ifn_nano_word(const uint32_t *c, size_t n, size_t start) {
    size_t end = start, last = 0;
    while (end < n && (ifn_nano_class(c[end]) & IFN_T_UPPER)) {
        if (ifn_nano_class(c[end]) & IFN_T_LOWER)
            last = end + 1;
        end++;
    }
    if (end < n && (ifn_nano_class(c[end]) & IFN_T_LOWER)) {
        do {
            end++;
        } while (end < n && (ifn_nano_class(c[end]) & IFN_T_LOWER));
        return end;
    }
    if (last)
        return last;
    return end > start ? end : 0;
}

static bool ifn_nano_symbol(uint32_t c) {
    return !(ifn_nano_class(c) & (IFN_T_LETTER | IFN_T_NUMBER | IFN_T_SPACE));
}

static size_t ifn_nano_piece(const uint32_t *c, size_t n) {
    unsigned first = ifn_nano_class(c[0]);
    size_t prefix = !(first & (IFN_T_LETTER | IFN_T_NUMBER)) && !ifn_nano_newline(c[0]) ? 1 : 0;
    size_t word = ifn_nano_word(c, n, prefix);
    if (!word && prefix)
        word = ifn_nano_word(c, n, 0);
    if (word)
        return word;
    size_t end = c[0] == 32 ? 1 : 0;
    if (end < n && ifn_nano_symbol(c[end])) {
        do {
            end++;
        } while (end < n && ifn_nano_symbol(c[end]));
        while (end < n && (ifn_nano_newline(c[end]) || c[end] == '/'))
            end++;
        return end;
    }
    size_t line = 0;
    end = 0;
    while (end < n && (ifn_nano_class(c[end]) & IFN_T_SPACE)) {
        if (ifn_nano_newline(c[end]))
            line = end + 1;
        end++;
    }
    if (line)
        return line;
    return end < n && end > 1 ? end - 1 : end;
}

typedef struct {
    uint32_t *ids;
    size_t capacity, count;
} ifn_nano_sink;

static void ifn_nano_emit(ifn_nano_sink *sink, uint32_t id) {
    if (sink->count < sink->capacity)
        sink->ids[sink->count] = id;
    sink->count++;
}

/* Adjacent spans merge by the lowest byte rank, leftmost on ties. Bound
 * the quadratic scalar reference to 4096 bytes per regex match. */
static ifn_status ifn_nano_merge(const ifn_nano_vocab *v, const unsigned char *p, size_t n,
                                 int32_t *ends, ifn_nano_sink *sink) {
    if (!n || n > 4096)
        return IFN_LIMIT;
    int32_t whole = ifn_nano_rank(v, p, n);
    if (whole >= 0) {
        ifn_nano_emit(sink, (uint32_t)whole);
        return IFN_OK;
    }
    for (size_t i = 0; i <= n; i++)
        ends[i] = (int32_t)i;
    size_t parts = n;
    while (parts > 1) {
        int32_t best = INT32_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < parts; i++) {
            int32_t id = ifn_nano_rank(v, p + ends[i], (size_t)(ends[i + 2] - ends[i]));
            if (id >= 0 && id < best) {
                best = id;
                at = i + 1;
            }
        }
        if (!at)
            break;
        memmove(ends + at, ends + at + 1, (parts - at) * sizeof *ends);
        parts--;
    }
    for (size_t i = 0; i < parts; i++) {
        int32_t id = ifn_nano_rank(v, p + ends[i], (size_t)(ends[i + 1] - ends[i]));
        if (id < 0)
            return IFN_FORMAT;
        ifn_nano_emit(sink, (uint32_t)id);
    }
    return IFN_OK;
}

ifn_status ifn_nano_encode(const ifn_nano_vocab *v, ifn_tokenizer_scratch *s, const char *text,
                           size_t bytes, uint32_t *ids, size_t capacity, size_t *needed) {
    if (!needed)
        return IFN_INVALID_ARGUMENT;
    *needed = 0;
    if (!v || !s || (!text && bytes) || (!ids && capacity))
        return IFN_INVALID_ARGUMENT;
    if (bytes > 65536)
        return IFN_LIMIT;
    const unsigned char *raw = (const unsigned char *)text;
    size_t count = 0, pos = 0;
    while (pos < bytes) {
        s->offsets[count] = (uint32_t)pos;
        if (!ifn_utf8_next(raw, bytes, &pos, s->codepoints + count))
            return IFN_FORMAT;
        count++;
    }
    s->offsets[count] = (uint32_t)bytes;
    ifn_nano_sink sink = {ids, capacity, 0};
    size_t digits = 0;
    for (size_t i = 0; i < count;) {
        size_t length;
        if (ifn_nano_class(s->codepoints[i]) & IFN_T_NUMBER) {
            if (!digits)
                while (i + digits < count &&
                       (ifn_nano_class(s->codepoints[i + digits]) & IFN_T_NUMBER))
                    digits++;
            length = (digits - 1) % 3 + 1;
            digits -= length;
        } else
            length = ifn_nano_piece(s->codepoints + i, count - i);
        if (!length || length > count - i)
            return IFN_FORMAT;
        ifn_status status = ifn_nano_merge(v, raw + s->offsets[i],
                                           s->offsets[i + length] - s->offsets[i], s->bpe, &sink);
        if (status)
            return status;
        i += length;
    }
    *needed = sink.count;
    return sink.count > capacity ? IFN_BUFFER_TOO_SMALL : IFN_OK;
}

ifn_status ifn_nano_prompt(const ifn_nano_vocab *v, ifn_tokenizer_scratch *s, const char *text,
                           size_t bytes, uint32_t *ids, size_t capacity, size_t *needed) {
    if (!needed)
        return IFN_INVALID_ARGUMENT;
    *needed = 0;
    if (!ids && capacity)
        return IFN_INVALID_ARGUMENT;
    size_t n = 0;
    ifn_status status = ifn_nano_encode(v, s, text, bytes, capacity > 3 ? ids + 2 : NULL,
                                        capacity > 3 ? capacity - 3 : 0, &n);
    if (status && status != IFN_BUFFER_TOO_SMALL)
        return status;
    *needed = n + 3;
    if (*needed > capacity)
        return IFN_BUFFER_TOO_SMALL;
    ids[0] = 1;
    ids[1] = 3;
    ids[n + 2] = 4;
    return IFN_OK;
}
