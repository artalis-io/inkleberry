/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real stream entry points; private injection only for exhaustive guard inputs. */
#include "../src/model/stream.c"
#include <assert.h>
#include <stdio.h>

typedef struct {
    ifn_stream *stream;
    unsigned char bytes[256];
    size_t used;
    bool stop, reenter;
    unsigned rejected;
} ifn_stream_probe;

static unsigned ifn_stream_code(ifn_status rc) {
    return rc == IFN_OK                 ? 0
           : rc == IFN_BUSY             ? 1
           : rc == IFN_INVALID_ARGUMENT ? 2
           : rc == IFN_FORMAT           ? 3
                                        : 99;
}

static int ifn_stream_collect(void *ctx, uint32_t channel, const char *p, size_t n) {
    ifn_stream_probe *t = ctx;
    assert(channel == IFN_STREAM_CONTENT && n <= sizeof t->bytes - t->used);
    memcpy(t->bytes + t->used, p, n);
    t->used += n;
    if (t->reenter) {
        ifn_stream *same = t->stream;
        ifn_stream_info info = IFN_STREAM_INFO_INIT;
        t->rejected += ifn_stream_push_bytes(same, "X", 1) == IFN_BUSY;
        t->rejected += ifn_stream_finish(same, IFN_STREAM_LENGTH) == IFN_BUSY;
        t->rejected += ifn_stream_reset(same, ifn_stream_collect, t) == IFN_BUSY;
        t->rejected += ifn_stream_get_info(same, &info) == IFN_BUSY;
        t->rejected += ifn_stream_destroy(&same) == IFN_BUSY && same == t->stream;
    }
    return !t->stop;
}

static ifn_stream *ifn_stream_new(ifn_stream_probe *t, const ifn_text_span *stops, size_t count,
                                  bool replace) {
    ifn_stream_options o = IFN_STREAM_OPTIONS_INIT;
    o.parse_chat = 0;
    o.replace_invalid_utf8 = replace;
    o.stops = stops;
    o.stop_count = count;
    ifn_stream *s = NULL;
    assert(ifn_stream_create(NULL, &o, NULL, ifn_stream_collect, t, &s) == IFN_OK);
    t->stream = s;
    return s;
}

static void ifn_stream_guards(void) {
    printf("{\"domain\":[");
    for (unsigned k = 0; k < 420; k++)
        printf("%s%u", k ? "," : "", k);
    printf("],\"rows\":[");
    for (unsigned k = 0; k < 420; k++) {
        ifn_stream_probe t = {0};
        ifn_stream *s = ifn_stream_new(&t, NULL, 0, true);
        unsigned action = k % 5, kind = k / 5 % 3, error = k / 15 % 2, busy = k / 30 % 2,
                 reason = k / 60;
        s->busy = busy;
        s->input_kind = kind;
        s->info.finish_reason = reason;
        s->info.error_status = error ? IFN_FORMAT : IFN_OK;
        s->info.content_bytes = 17;
        s->info.reasoning_bytes = 11;
        s->info.tokens = 5;
        s->info.utf8_replacements = 3;
        ifn_status rc;
        ifn_stream_info info = IFN_STREAM_INFO_INIT;
        if (action == 0)
            rc = ifn_stream_push_bytes(s, NULL, 0);
        else if (action == 1)
            rc = ifn_stream_finish(s, IFN_STREAM_LENGTH);
        else if (action == 2)
            rc = ifn_stream_finish(s, 999);
        else if (action == 3)
            rc = ifn_stream_reset(s, ifn_stream_collect, &t);
        else
            rc = ifn_stream_get_info(s, &info);
        unsigned zero = !s->info.content_bytes && !s->info.reasoning_bytes && !s->info.tokens &&
                        !s->info.utf8_replacements;
        printf("%s[%u,%u,%u,%u,%u,%u]", k ? "," : "", k, ifn_stream_code(rc), s->info.finish_reason,
               !!s->info.error_status, s->input_kind, zero);
        s->busy = false;
        assert(ifn_stream_destroy(&s) == IFN_OK);
    }
    printf("],\"cases\":[");
    for (unsigned f = 0; f < 9; f++)
        for (unsigned chunk = 1; chunk <= 4; chunk++)
            for (unsigned end = 0; end < 2; end++) {
                static const unsigned char *const texts[] = {
                    (const unsigned char *)"ab",       (const unsigned char *)"abX",
                    (const unsigned char *)"ab",       (const unsigned char *)"\xf0\x9f\x98\x80Z",
                    (const unsigned char *)"\xe2\x82", (const unsigned char *)"\xc3\xa9Q",
                    (const unsigned char *)"abc",      (const unsigned char *)"ab",
                    (const unsigned char *)"\xe2\x82"};
                ifn_text_span stops[] = {{"abc", 3}, {"b", 1}};
                size_t count = f == 0 || f == 1 || f == 6 ? 2 : f == 2 || f == 7 ? 1 : 0;
                if (f == 3) {
                    stops[0] = (ifn_text_span){"\xf0\x9f\x98\x80Z", 5};
                    count = 1;
                }
                ifn_stream_probe t = {0};
                ifn_stream *s = ifn_stream_new(&t, stops, count, true);
                size_t n = strlen((const char *)texts[f]);
                for (size_t at = 0; at < n; at += chunk) {
                    size_t take = n - at < chunk ? n - at : chunk;
                    (void)ifn_stream_push_bytes(s, texts[f] + at, take);
                }
                if (f >= 7) {
                    (void)ifn_stream_reset(s, ifn_stream_collect, &t);
                    t.used = 0;
                    (void)ifn_stream_push_bytes(s, "Z", 1);
                }
                (void)ifn_stream_finish(s, end ? IFN_STREAM_CANCELLED : IFN_STREAM_LENGTH);
                size_t once = t.used;
                (void)ifn_stream_finish(s, end ? IFN_STREAM_LENGTH : IFN_STREAM_CANCELLED);
                (void)ifn_stream_push_bytes(s, "BAD", 3);
                unsigned key = f * 8 + (chunk - 1) * 2 + end;
                printf("%s[%u,%u,%llu,%u", key ? "," : "", key, s->info.finish_reason,
                       (unsigned long long)s->info.utf8_replacements, t.used == once);
                for (size_t i = 0; i < t.used; i++)
                    printf(",%u", t.bytes[i]);
                printf("]");
                assert(ifn_stream_destroy(&s) == IFN_OK);
            }
    printf("]}\n");
}

static void ifn_stream_lifecycle(void) {
    ifn_stream_probe t = {0};
    ifn_stream *s = ifn_stream_new(&t, NULL, 0, true);
    t.stop = t.reenter = true;
    assert(ifn_stream_push_bytes(s, "abc", 3) == IFN_OK && t.used == 3 && t.rejected == 5);
    assert(s->info.finish_reason == IFN_STREAM_CALLBACK && s->info.content_bytes == 3);
    assert(ifn_stream_finish(s, IFN_STREAM_LENGTH) == IFN_OK && t.used == 3 &&
           s->info.finish_reason == IFN_STREAM_CALLBACK);
    assert(ifn_stream_reset(s, ifn_stream_collect, &t) == IFN_OK);
    t.stop = t.reenter = false;
    t.used = 0;
    assert(ifn_stream_push_bytes(s, "new", 3) == IFN_OK && t.used == 3 &&
           s->info.content_bytes == 3);
    assert(ifn_stream_destroy(&s) == IFN_OK);
    memset(&t, 0, sizeof t);
    s = ifn_stream_new(&t, NULL, 0, false);
    assert(ifn_stream_push_bytes(s, "\xe2\x82", 2) == IFN_OK && !t.used);
    assert(ifn_stream_finish(s, IFN_STREAM_CANCELLED) == IFN_FORMAT && !t.used);
    assert(ifn_stream_push_bytes(s, "x", 1) == IFN_FORMAT && !t.used);
    assert(ifn_stream_finish(s, IFN_STREAM_LENGTH) == IFN_FORMAT &&
           s->info.finish_reason == IFN_STREAM_ERROR);
    assert(ifn_stream_reset(s, ifn_stream_collect, &t) == IFN_OK);
    assert(ifn_stream_push_bytes(s, "x", 1) == IFN_OK && t.used == 1);
    s->info.content_bytes = UINT64_MAX;
    assert(ifn_stream_push_bytes(s, "y", 1) == IFN_LIMIT && t.used == 1 &&
           s->info.content_bytes == UINT64_MAX);
    assert(ifn_stream_destroy(&s) == IFN_OK);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_stream_guards();
        return 0;
    }
    ifn_stream_lifecycle();
    puts("Stream callback ownership, sticky error/reset and byte-budget schedules passed");
    return 0;
}
