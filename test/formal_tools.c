/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public tool v-table; private injection only for exhaustive guard boundaries. */
#include "tools_codec.h"
#include "../src/serving/tools/inkling.c"
#include <assert.h>
#include <stdlib.h>

static unsigned ifn_tools_live;

static void *ifn_tools_alloc(void *context, size_t bytes) {
    (void)context;
    void *p = malloc(bytes);
    assert(p);
    ifn_tools_live++;
    return p;
}

static void ifn_tools_free(void *context, void *p) {
    (void)context;
    assert(p && ifn_tools_live);
    ifn_tools_live--;
    free(p);
}

static ifn_tool_turn *ifn_tools_new(void) {
    const char *body =
        "{\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"calculator\",\"parameters\":{"
        "\"type\":\"object\"}}}],\"messages\":[{\"role\":\"user\",\"content\":\"test\"}]}";
    ifn_tool_codec codec = ifn_tool_test_codec();
    const ifn_tool_api *a = ifn_inkling_tools_api();
    ifn_tool_turn *t = NULL;
    size_t owned = 0;
    assert(!a->create(&codec, (ifn_infer_allocator){NULL, ifn_tools_alloc, ifn_tools_free},
                      (ifn_infer_bytes){body, strlen(body)}, 0, &t, &owned));
    assert(owned && !a->prepare(t));
    return t;
}

static unsigned ifn_tools_code(ifn_status rc) {
    return rc == IFN_OK ? 0 : rc == IFN_FORMAT ? 1 : rc == IFN_LIMIT ? 2 : 99;
}

static void ifn_tools_hex(ifn_infer_bytes bytes) {
    printf("\"");
    for (size_t i = 0; i < bytes.bytes; i++)
        printf("%02x", ((const unsigned char *)bytes.data)[i]);
    printf("\"");
}

static void ifn_tools_roundtrip_export(void) {
    const ifn_tool_api *a = ifn_inkling_tools_api();
    ifn_tool_turn *t = ifn_tools_new();
    ifn_status rc = IFN_OK;
    bool comma = false;
    printf("{\"deltas\":[");
    for (unsigned call = 0; call < 2 && !rc; call++) {
        char value[520], body[1024];
        if (!call) {
            memset(value, 'x', 505);
            memcpy(value + 505, "\xf0\x9f\x9a\x9a", 4);
            value[509] = 0;
        } else
            strcpy(value, "second");
        snprintf(body, sizeof body, "{\"name\":\"calculator\",\"args\":{\"v\":\"%s\"}}", value);
        rc = a->push(t, IFN_TOOL_MODEL);
        for (const char *p = "calculator"; *p && !rc; p++)
            rc = a->push(t, (unsigned char)*p);
        if (!rc)
            rc = a->push(t, IFN_TOOL_INVOKE);
        for (const unsigned char *p = (const unsigned char *)body; *p && !rc; p++)
            rc = a->push(t, *p);
        if (!rc)
            rc = a->push(t, IFN_TOOL_END);
        for (unsigned guard = 0; !rc; guard++) {
            if (guard == 64) {
                rc = IFN_LIMIT;
                break;
            }
            ifn_infer_bytes delta = {0};
            rc = a->next(t, 42, &delta);
            if (rc || !delta.bytes)
                break;
            printf("%s", comma ? "," : "");
            comma = true;
            ifn_tools_hex(delta);
        }
    }
    if (!rc)
        rc = a->push(t, IFN_TOOL_EOS);
    if (!rc)
        rc = a->finish(t, IFN_FINISH_EOS_V1);
    ifn_infer_bytes message = {0};
    if (!rc)
        rc = a->message(t, 42, &message);
    printf("],\"status\":%u,\"message\":", ifn_tools_code(rc));
    ifn_tools_hex(message);
    printf("}");
    a->destroy(t);
}

static void ifn_tools_export(void) {
    const ifn_tool_api *a = ifn_inkling_tools_api();
    printf("{\"domain\":[");
    for (unsigned k = 0; k < 1152; k++)
        printf("%s%u", k ? "," : "", k);
    printf("],\"rows\":[");
    for (unsigned k = 0; k < 1152; k++) {
        ifn_tool_turn *t = ifn_tools_new();
        unsigned act = k % 4, state = k / 4 % 3, section = k / 12 % 3, flags = k / 36 % 8,
                 calls = k / 288 % 2, sections = k / 576;
        t->state = state;
        t->section = section == 0   ? IFN_TOOL_TEXT_TAG
                     : section == 1 ? IFN_TOOL_THINK
                                    : IFN_TOOL_INVOKE;
        t->failed = !!(flags & 1);
        t->ended = !!(flags & 2);
        t->pending = flags & 4 ? 1 : 0;
        t->call_count = calls;
        t->sections = sections;
        ifn_status rc = act == 0 ? a->push(t, IFN_TOOL_EOS)
                                 : a->finish(t, act == 1   ? IFN_FINISH_EOS_V1
                                                : act == 2 ? IFN_FINISH_OUTPUT_LIMIT_V1
                                                           : 999);
        printf("%s[%u,%u,%u,%u,%u,%u,%u,%u]", k ? "," : "", k, ifn_tools_code(rc), t->failed,
               t->ended, t->state, t->pending, t->call_count, t->sections);
        a->destroy(t);
    }
    printf("],\"fragments\":[");
    const size_t lengths[] = {8, 511, 512, 513, 516, 8191, 8192};
    for (unsigned k = 0; k < 63; k++) {
        ifn_tool_turn *t = ifn_tools_new();
        size_t total = lengths[k / 9];
        unsigned at = k / 3 % 3, kind = k % 3 + 1;
        t->pending = kind;
        t->call_count = 1;
        t->emit_reasoning = true;
        char *data = kind == 3 ? t->calls[0].args : t->body;
        memset(data, 'x', total);
        memcpy(data, "{\"v\":\"", 6);
        memcpy(data + total - 2, "\"}", 2);
        data[total] = 0;
        t->body_bytes = total;
        t->calls[0].bytes = total;
        strcpy(t->calls[0].name, "calculator");
        t->offset = at == 0 ? 0 : at == 1 ? total / 2 : total;
        ifn_infer_bytes delta = {0};
        ifn_status rc = a->next(t, 42, &delta);
        printf("%s{\"row\":[%u,%u,%zu,%u,%u,%u],\"hex\":", k ? "," : "", k, ifn_tools_code(rc),
               t->offset, t->pending, t->emitted_calls, !!delta.bytes);
        ifn_tools_hex(delta);
        printf("}");
        a->destroy(t);
    }
    printf("],\"ids\":[");
    for (unsigned k = 0; k < 48; k++) {
        ifn_tool_turn *t = ifn_tools_new();
        unsigned index = k % 8, h = (unsigned[]){0, 1, 64}[k / 8 % 3];
        uint64_t gen = k / 24 ? UINT64_MAX : 0;
        t->history_count = h;
        t->call_count = index + 1;
        t->sections = index + 1;
        t->emitted_calls = index;
        t->pending = 3;
        for (unsigned j = 0; j < h; j++)
            snprintf(t->history[j].id, sizeof t->history[j].id, "call_%" PRIu64 "_%u", gen, j);
        for (unsigned j = 0; j <= index; j++) {
            strcpy(t->calls[j].name, "calculator");
            strcpy(t->calls[j].args, "{}");
            t->calls[j].bytes = 2;
            if (j < index)
                snprintf(t->calls[j].id, sizeof t->calls[j].id, "call_%" PRIu64 "_%u", gen, h + j);
        }
        ifn_infer_bytes delta = {0}, message = {0};
        ifn_status rc = a->next(t, gen, &delta);
        /* Capture borrowed bytes before message uses other adapter scratch. */
        char copy[1024];
        assert(delta.bytes < sizeof copy);
        memcpy(copy, delta.data, (size_t)delta.bytes);
        ifn_infer_bytes saved = {copy, delta.bytes};
        if (!rc)
            rc = a->push(t, IFN_TOOL_EOS);
        if (!rc)
            rc = a->finish(t, IFN_FINISH_EOS_V1);
        if (!rc)
            rc = a->message(t, gen, &message);
        uint64_t observed = 0;
        unsigned serial = 999;
        int scanned = sscanf(t->calls[index].id, "call_%" SCNu64 "_%u", &observed, &serial);
        printf("%s{\"row\":[%u,%u,%u,%u,%u,%u],\"delta\":", k ? "," : "", k, ifn_tools_code(rc),
               serial, scanned == 2 && observed == gen, t->pending, t->emitted_calls);
        ifn_tools_hex(saved);
        printf(",\"message\":");
        ifn_tools_hex(message);
        printf("}");
        a->destroy(t);
    }
    printf("],\"roundtrip\":");
    ifn_tools_roundtrip_export();
    printf(",\"live\":%u}\n", ifn_tools_live);
}

/* A complete public two-call exchange. The existing protocol driver/oracle
 * supplies every truncated prefix, malformed JSON, Unicode and history cases. */
static void ifn_tools_drain(ifn_tool_turn *t, uint64_t gen, unsigned *fragments) {
    const ifn_tool_api *a = ifn_inkling_tools_api();
    for (unsigned guard = 0; guard < 64; guard++) {
        ifn_infer_bytes delta;
        assert(!a->next(t, gen, &delta));
        if (!delta.bytes)
            return;
        (*fragments)++;
    }
    assert(false);
}

static void ifn_tools_public(void) {
    const ifn_tool_api *a = ifn_inkling_tools_api();
    ifn_tool_turn *t = ifn_tools_new();
    unsigned fragments = 0;
    for (unsigned call = 0; call < 2; call++) {
        assert(!a->push(t, IFN_TOOL_MODEL));
        for (const char *p = "calculator"; *p; p++)
            assert(!a->push(t, (unsigned char)*p));
        assert(!a->push(t, IFN_TOOL_INVOKE));
        const char *json = "{\"name\":\"calculator\",\"args\":{\"v\":\"á 🚚\"}}";
        for (const unsigned char *p = (const unsigned char *)json; *p; p++)
            assert(!a->push(t, *p));
        assert(!a->push(t, IFN_TOOL_END));
        assert(a->push(t, IFN_TOOL_EOS) == IFN_FORMAT &&
               a->finish(t, IFN_FINISH_EOS_V1) == IFN_FORMAT);
        ifn_tools_drain(t, 42, &fragments);
    }
    assert(fragments == 2 && a->calls(t) == 2);
    assert(!a->push(t, IFN_TOOL_EOS) && !a->finish(t, IFN_FINISH_EOS_V1));
    ifn_infer_bytes message;
    assert(!a->message(t, 42, &message) && message.bytes);
    a->destroy(t);
    t = ifn_tools_new();
    assert(!a->push(t, IFN_TOOL_MODEL) && !a->push(t, IFN_TOOL_TEXT_TAG));
    for (const char *p = "partial"; *p; p++)
        assert(!a->push(t, *p));
    assert(!a->finish(t, IFN_FINISH_OUTPUT_LIMIT_V1));
    ifn_tools_drain(t, 42, &fragments);
    assert(!a->message(t, 42, &message));
    a->destroy(t);
    assert(!ifn_tools_live);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_tools_export();
        return 0;
    }
    ifn_tools_public();
    puts("Tool pending/drain/finish and public Unicode multi-call schedules passed");
    return 0;
}
