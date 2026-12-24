/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Inkling framing adapter, outside inference and all network implementations. */
#include <serving/ifn_tools_inkling.h>
#include <yyjson.h>
#include "../media/image.h"
#include "../../model/mini_geometry.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#define IFN_TOOL_PARTS 1024u
#define IFN_TOOL_TOKENS 65536u
#define IFN_TOOL_CALLS 8u
#define IFN_TOOL_ARGS 8192u
#define IFN_TOOL_TEXT 32768u
#define IFN_TOOL_FRAME 65536u

enum {
    IFN_TOOL_USER = 200000,
    IFN_TOOL_MODEL = 200001,
    IFN_TOOL_SYSTEM = 200002,
    IFN_TOOL_RESULT = 200003,
    IFN_TOOL_TEXT_TAG = 200004,
    IFN_TOOL_EOS = 200006,
    IFN_TOOL_THINK = 200008,
    IFN_TOOL_END = 200010,
    IFN_TOOL_XML = 200024,
    IFN_TOOL_INVOKE = 200049
};

typedef struct {
    const char *data;
    size_t bytes;
    uint32_t special;
} ifn_tool_part;

typedef struct {
    char name[65], id[65], args[IFN_TOOL_ARGS + 1];
    size_t bytes;
} ifn_tool_call;

struct ifn_tool_turn {
    ifn_infer_allocator allocator;
    ifn_tool_codec codec;
    ifn_infer_input_v1 input;
    yyjson_alc json;
    yyjson_doc *document;
    yyjson_val *root;
    size_t allocation, parts, token_count;
    ifn_tool_part part[IFN_TOOL_PARTS];
    int32_t tokens[IFN_TOOL_TOKENS];
    char names[32][65];
    unsigned names_count;

    struct {
        char id[129], name[65];
        bool done;
    } history[64];

    unsigned history_count;
    bool disabled, ended, failed, emit_reasoning;
    unsigned state, section, call_count, pending, emitted_calls, sections;
    size_t header_bytes, body_bytes, content_bytes, reasoning_bytes, offset;
    char header[65], body[IFN_TOOL_TEXT + 1], content[IFN_TOOL_TEXT + 1],
        reasoning[IFN_TOOL_TEXT + 1];
    ifn_tool_call calls[IFN_TOOL_CALLS];
    char frame[IFN_TOOL_FRAME], message[524288];
    unsigned char parse_pool[IFN_TOOL_TEXT * 12 + 1024];
    ifn_media_image *image_asset[2];
    ifn_status image_status;
    uint64_t image_limit;
    bool latest_image;
    size_t image_count, image_max, image_part[2];
    ifn_infer_bytes image_url[2];
    ifn_infer_image_v1 image[2];
    ifn_infer_image_span_v1 image_span[2];
    ifn_infer_image_input_v1 image_input;
    ifn_infer_extension_v1 image_extension;
    unsigned char pool[];
};

static bool ifn_tool_name(const char *s, size_t n) {
    if (!s || !n || n > 64)
        return false;
    for (size_t i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') ||
              (s[i] >= '0' && s[i] <= '9') || s[i] == '_' || s[i] == '-'))
            return false;
    return true;
}

static bool ifn_tool_keys(yyjson_val *v, const char *const *keys) {
    if (!yyjson_is_obj(v))
        return false;
    size_t i, n;
    yyjson_val *k, *x;
    yyjson_obj_foreach(v, i, n, k, x) {
        bool ok = false;
        for (unsigned j = 0; keys[j]; j++)
            if (yyjson_equals_str(k, keys[j]))
                ok = true;
        if (!ok)
            return false;
    }
    return true;
}

/* Duplicate keys and pathological nesting are invalid even in schema/arguments. */
static bool ifn_tool_unique(yyjson_val *v, unsigned depth) {
    if (depth > 32)
        return false;
    size_t i, n;
    yyjson_val *k, *x;
    if (yyjson_is_obj(v)) {
        if (yyjson_obj_size(v) > 128)
            return false;
        yyjson_obj_foreach(v, i, n, k, x) {
            size_t j, m;
            yyjson_val *other, *y;
            yyjson_obj_foreach(v, j, m, other,
                               y) if (j < i && yyjson_equals(other, k)) return false;
            if (!ifn_tool_unique(x, depth + 1))
                return false;
        }
    } else if (yyjson_is_arr(v)) {
        yyjson_arr_foreach(v, i, n, x) if (!ifn_tool_unique(x, depth + 1)) return false;
    }
    return true;
}

static bool ifn_tool_part_add(ifn_tool_turn *t, const char *s, size_t n, uint32_t special) {
    if (t->parts == IFN_TOOL_PARTS)
        return false;
    t->part[t->parts++] = (ifn_tool_part){s, n, special};
    return true;
}

static bool ifn_tool_tag(ifn_tool_turn *t, const char *s) {
    /* Only adapter-owned constants enter this function. Keep trusted controls
     * separate, and merge ordinary neighboring spans before BPE encoding. */
    while (*s) {
        const char *marker = strstr(s, "<|");
        if (!marker)
            return ifn_tool_part_add(t, s, strlen(s), 0);
        if (marker != s && !ifn_tool_part_add(t, s, (size_t)(marker - s), 0))
            return false;
        const char *end = strstr(marker, "|>");
        if (!end || !ifn_tool_part_add(t, marker, (size_t)(end + 2 - marker), 1))
            return false;
        s = end + 2;
    }
    return true;
}

static bool ifn_tool_string(ifn_tool_turn *t, yyjson_val *v) {
    return yyjson_is_str(v) && ifn_tool_part_add(t, yyjson_get_str(v), yyjson_get_len(v), 0);
}

static bool ifn_tool_text_message(ifn_tool_turn *t, const char *marker, const char *name,
                                  yyjson_val *text) {
    return ifn_tool_tag(t, marker) && (!name || ifn_tool_part_add(t, name, strlen(name), 0)) &&
           ifn_tool_tag(t, "<|content_text|>") && ifn_tool_string(t, text) &&
           ifn_tool_tag(t, "<|end_message|>");
}

static bool ifn_tool_image_part(ifn_tool_turn *t, const char *marker, const char *name,
                                yyjson_val *part) {
    if (!t->image_limit)
        return false;
    static const char *const image_keys[] = {"type", "image_url", NULL};
    static const char *const url_keys[] = {"url", "detail", NULL};
    yyjson_val *url = yyjson_obj_get(part, "image_url"), *value = yyjson_obj_get(url, "url"),
               *detail = yyjson_obj_get(url, "detail");
    if ((!t->latest_image && t->image_count == t->image_max) || !ifn_tool_keys(part, image_keys) ||
        !ifn_tool_keys(url, url_keys) || !yyjson_is_str(value) ||
        (detail && !yyjson_equals_str(detail, "auto")))
        return false;
    ifn_infer_bytes data = {yyjson_get_str(value), yyjson_get_len(value)};
    t->image_status = ifn_media_image_envelope(data);
    if (t->image_status)
        return false;
    if (t->latest_image && t->image_count) {
        static const char omitted[] = "[Earlier screenshot omitted]";
        static const char text_tag[] = "<|content_text|>";
        t->part[t->image_part[0] - 1] = (ifn_tool_part){text_tag, sizeof text_tag - 1, 1};
        t->part[t->image_part[0]] = (ifn_tool_part){omitted, sizeof omitted - 1, 0};
    }
    if (!ifn_tool_tag(t, marker) || (name && !ifn_tool_part_add(t, name, strlen(name), 0)) ||
        !ifn_tool_tag(t, "<|content_image|>"))
        return false;
    size_t index = t->latest_image && t->image_count ? 0 : t->image_count++;
    t->image_url[index] = data;
    t->image_part[index] = t->parts;
    return ifn_tool_part_add(t, NULL, 1, 2) && ifn_tool_tag(t, "<|end_message|>");
}

static bool ifn_tool_content(ifn_tool_turn *t, const char *marker, const char *name, yyjson_val *v,
                             bool image_role) {
    if (yyjson_is_str(v))
        return ifn_tool_text_message(t, marker, name, v);
    if (!yyjson_is_arr(v) || !yyjson_arr_size(v) || yyjson_arr_size(v) > 128)
        return false;
    /* The checkpoint template frames each text part as its own message.
     * Images and provider-specific metadata must fail, never disappear silently. */
    static const char *const keys[] = {"type", "text", NULL};
    for (size_t i = 0; i < yyjson_arr_size(v); i++) {
        yyjson_val *part = yyjson_arr_get(v, i);
        if (image_role && yyjson_equals_str(yyjson_obj_get(part, "type"), "image_url")) {
            if (!ifn_tool_image_part(t, marker, name, part))
                return false;
            continue;
        }
        if (!ifn_tool_keys(part, keys) ||
            !yyjson_equals_str(yyjson_obj_get(part, "type"), "text") ||
            !ifn_tool_text_message(t, marker, name, yyjson_obj_get(part, "text")))
            return false;
    }
    return true;
}

static int ifn_tool_key_compare(yyjson_val *a, yyjson_val *b) {
    size_t x = yyjson_get_len(a), y = yyjson_get_len(b), n = x < y ? x : y;
    int c = memcmp(yyjson_get_str(a), yyjson_get_str(b), n);
    return c ? c : x < y ? -1 : x > y ? 1 : 0;
}

static yyjson_mut_val *ifn_tool_sorted(yyjson_mut_doc *doc, yyjson_val *v, unsigned depth) {
    if (depth > 32)
        return NULL;
    size_t i, n;
    yyjson_val *key, *value;
    if (yyjson_is_obj(v)) {
        struct {
            yyjson_val *key, *value;
        } pairs[128];

        if (yyjson_obj_size(v) > 128)
            return NULL;
        size_t count = 0;
        yyjson_obj_foreach(v, i, n, key, value) {
            size_t at = count;
            while (at && ifn_tool_key_compare(pairs[at - 1].key, key) > 0) {
                pairs[at] = pairs[at - 1];
                at--;
            }
            pairs[at].key = key;
            pairs[at].value = value;
            count++;
        }
        yyjson_mut_val *out = yyjson_mut_obj(doc);
        if (!out)
            return NULL;
        for (i = 0; i < count; i++) {
            yyjson_mut_val *k = yyjson_val_mut_copy(doc, pairs[i].key),
                           *x = ifn_tool_sorted(doc, pairs[i].value, depth + 1);
            if (!k || !x || !yyjson_mut_obj_add(out, k, x))
                return NULL;
        }
        return out;
    }
    if (yyjson_is_arr(v)) {
        yyjson_mut_val *out = yyjson_mut_arr(doc);
        if (!out)
            return NULL;
        yyjson_arr_foreach(v, i, n, value) {
            yyjson_mut_val *x = ifn_tool_sorted(doc, value, depth + 1);
            if (!x || !yyjson_mut_arr_append(out, x))
                return NULL;
        }
        return out;
    }
    return yyjson_val_mut_copy(doc, v);
}

static char *ifn_tool_canonical(yyjson_val *v, yyjson_alc *alc, size_t *bytes) {
    yyjson_mut_doc *doc = yyjson_mut_doc_new(alc);
    if (!doc)
        return NULL;
    yyjson_mut_val *value = ifn_tool_sorted(doc, v, 0);
    char *s = value ? yyjson_mut_val_write_opts(value, 0, alc, bytes, NULL) : NULL;
    yyjson_mut_doc_free(doc);
    return s;
}

static bool ifn_tool_json(ifn_tool_turn *t, yyjson_val *v) {
    size_t n = 0;
    char *s = ifn_tool_canonical(v, &t->json, &n);
    return s && ifn_tool_part_add(t, s, n, 0);
}

static bool ifn_tool_declared(ifn_tool_turn *t, const char *name) {
    for (unsigned i = 0; i < t->names_count; i++)
        if (!strcmp(name, t->names[i]))
            return true;
    return false;
}

static bool ifn_tool_definition(ifn_tool_turn *t, yyjson_val *v) {
    static const char *const outer[] = {"type", "function", NULL};
    static const char *const inner[] = {"name", "description", "parameters", "strict", NULL};
    yyjson_val *fn = yyjson_obj_get(v, "function"), *name = yyjson_obj_get(fn, "name"),
               *description = yyjson_obj_get(fn, "description"),
               *schema = yyjson_obj_get(fn, "parameters"), *strict = yyjson_obj_get(fn, "strict");
    if (!ifn_tool_keys(v, outer) || !yyjson_equals_str(yyjson_obj_get(v, "type"), "function") ||
        !ifn_tool_keys(fn, inner) || !ifn_tool_name(yyjson_get_str(name), yyjson_get_len(name)) ||
        (description && !yyjson_is_str(description)) || (schema && !yyjson_is_obj(schema)) ||
        (strict && (!yyjson_is_bool(strict) || yyjson_get_bool(strict))) || t->names_count == 32 ||
        ifn_tool_declared(t, yyjson_get_str(name)))
        return false;
    strcpy(t->names[t->names_count++], yyjson_get_str(name));
    return ifn_tool_tag(t, "{\"description\":") &&
           (description ? ifn_tool_json(t, description) : ifn_tool_tag(t, "\"\"")) &&
           ifn_tool_tag(t, ",\"name\":") && ifn_tool_json(t, name) &&
           ifn_tool_tag(t, ",\"parameters\":") &&
           (schema ? ifn_tool_json(t, schema) : ifn_tool_tag(t, "{}")) &&
           ifn_tool_tag(t, ",\"type\":\"function\"}");
}

/* Only constant punctuation reaches tag(); it contains no protocol marker. */
static bool ifn_tool_history_call(ifn_tool_turn *t, yyjson_val *v) {
    static const char *const outer[] = {"id", "type", "function", NULL};
    static const char *const inner[] = {"name", "arguments", NULL};
    yyjson_val *fn = yyjson_obj_get(v, "function"), *name = yyjson_obj_get(fn, "name"),
               *args = yyjson_obj_get(fn, "arguments"), *id = yyjson_obj_get(v, "id");
    if (!ifn_tool_keys(v, outer) || !ifn_tool_keys(fn, inner) ||
        !yyjson_equals_str(yyjson_obj_get(v, "type"), "function") ||
        !ifn_tool_name(yyjson_get_str(name), yyjson_get_len(name)) ||
        !ifn_tool_declared(t, yyjson_get_str(name)) || !yyjson_is_str(id) || !yyjson_get_len(id) ||
        yyjson_get_len(id) > 128 || strlen(yyjson_get_str(id)) != yyjson_get_len(id) ||
        t->history_count == 64 || !yyjson_is_str(args))
        return false;
    for (unsigned i = 0; i < t->history_count; i++)
        if (!strcmp(t->history[i].id, yyjson_get_str(id)))
            return false;
    yyjson_doc *argdoc =
        yyjson_read_opts((char *)yyjson_get_str(args), yyjson_get_len(args), 0, &t->json, NULL);
    yyjson_val *object = argdoc ? yyjson_doc_get_root(argdoc) : NULL;
    if (!yyjson_is_obj(object) || !ifn_tool_unique(object, 0))
        return false;
    unsigned index = t->history_count++;
    strcpy(t->history[index].id, yyjson_get_str(id));
    strcpy(t->history[index].name, yyjson_get_str(name));
    return ifn_tool_tag(t, "<|message_model|>") && ifn_tool_string(t, name) &&
           ifn_tool_tag(t, "<|content_invoke_tool_json|>{\"name\":") && ifn_tool_json(t, name) &&
           ifn_tool_tag(t, ",\"args\":") && ifn_tool_json(t, object) &&
           ifn_tool_tag(t, "}<|end_message|>");
}

static bool ifn_tool_prompt(ifn_tool_turn *t) {
    yyjson_val *tools = yyjson_obj_get(t->root, "tools"),
               *choice = yyjson_obj_get(t->root, "tool_choice");
    if (!yyjson_is_arr(tools) || !yyjson_arr_size(tools) || yyjson_arr_size(tools) > 32 ||
        (choice && !yyjson_equals_str(choice, "auto") && !yyjson_equals_str(choice, "none")))
        return false;
    t->disabled = yyjson_equals_str(choice, "none");
    if (!t->disabled && !ifn_tool_tag(t, "<|message_system|>tool_declare<|content_xml|>["))
        return false;
    size_t start = t->parts;
    for (size_t i = 0; i < yyjson_arr_size(tools); i++) {
        if (i && !ifn_tool_tag(t, ","))
            return false;
        if (!ifn_tool_definition(t, yyjson_arr_get(tools, i)))
            return false;
    }
    if (t->disabled)
        t->parts = start;
    else if (!ifn_tool_tag(t, "]<|end_message|>"))
        return false;
    yyjson_val *messages = yyjson_obj_get(t->root, "messages");
    if (!yyjson_is_arr(messages) || !yyjson_arr_size(messages) || yyjson_arr_size(messages) > 64)
        return false;
    bool effort = false;
    for (size_t i = 0; i < yyjson_arr_size(messages); i++) {
        static const char *const keys[] = {
            "role", "content", "name", "tool_calls", "tool_call_id", "reasoning_content", NULL};
        yyjson_val *m = yyjson_arr_get(messages, i), *role = yyjson_obj_get(m, "role"),
                   *content = yyjson_obj_get(m, "content"),
                   *calls = yyjson_obj_get(m, "tool_calls"), *name = yyjson_obj_get(m, "name"),
                   *id = yyjson_obj_get(m, "tool_call_id");
        yyjson_val *reasoning = yyjson_obj_get(m, "reasoning_content");
        bool assistant = yyjson_equals_str(role, "assistant"),
             tool = yyjson_equals_str(role, "tool"),
             sys = yyjson_equals_str(role, "system") || yyjson_equals_str(role, "developer"),
             user = yyjson_equals_str(role, "user");
        if (!ifn_tool_keys(m, keys) || (!assistant && !tool && !sys && !user) ||
            (calls && !assistant) || (id && !tool) ||
            (name && !ifn_tool_name(yyjson_get_str(name), yyjson_get_len(name))))
            return false;
        if (reasoning && (!assistant || (!yyjson_is_null(reasoning) && !yyjson_is_str(reasoning))))
            return false;
        if (!sys && !effort) {
            if (!ifn_tool_tag(
                    t, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"))
                return false;
            effort = true;
        }
        if (!tool) {
            for (unsigned j = 0; j < t->history_count; j++)
                if (!t->history[j].done)
                    return false;
        }
        const char *marker = sys         ? "<|message_system|>"
                             : user      ? "<|message_user|>"
                             : assistant ? "<|message_model|>"
                                         : "<|message_tool|>";
        const char *toolname = NULL;
        if (tool) {
            if (!yyjson_is_str(id))
                return false;
            for (unsigned j = 0; j < t->history_count; j++)
                if (yyjson_equals_str(id, t->history[j].id)) {
                    if (t->history[j].done)
                        return false;
                    t->history[j].done = true;
                    toolname = t->history[j].name;
                }
            if (!toolname || (name && !yyjson_equals_str(name, toolname)))
                return false;
        }
        if (content && !yyjson_is_null(content) &&
            !(assistant && calls && yyjson_is_str(content) && !yyjson_get_len(content))) {
            if (!ifn_tool_content(t, marker, toolname ? toolname : yyjson_get_str(name), content,
                                  tool || (user && t->history_count)))
                return false;
        } else if (!assistant || !calls)
            return false;
        if (calls) {
            if (!yyjson_is_arr(calls) || !yyjson_arr_size(calls) ||
                yyjson_arr_size(calls) > IFN_TOOL_CALLS || name)
                return false;
            for (size_t j = 0; j < yyjson_arr_size(calls); j++)
                if (!ifn_tool_history_call(t, yyjson_arr_get(calls, j)))
                    return false;
        }
        if (assistant && !ifn_tool_tag(t, "<|content_model_end_sampling|>"))
            return false;
    }
    for (unsigned j = 0; j < t->history_count; j++)
        if (!t->history[j].done)
            return false;
    return effort ||
           ifn_tool_tag(
               t, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>");
}

static bool ifn_tool_image_prompt(ifn_tool_turn *t) {
    if (yyjson_obj_get(t->root, "tools") || yyjson_obj_get(t->root, "tool_choice"))
        return false;
    yyjson_val *messages = yyjson_obj_get(t->root, "messages");
    if (!yyjson_is_arr(messages) || yyjson_arr_size(messages) != 1)
        return false;
    yyjson_val *m = yyjson_arr_get(messages, 0);
    static const char *const keys[] = {"role", "content", NULL};
    if (!ifn_tool_keys(m, keys) || !yyjson_equals_str(yyjson_obj_get(m, "role"), "user"))
        return false;
    yyjson_val *content = yyjson_obj_get(m, "content");
    if (!yyjson_is_arr(content) || !yyjson_arr_size(content) || yyjson_arr_size(content) > 128)
        return false;
    if (!ifn_tool_tag(t,
                      "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"))
        return false;
    for (size_t i = 0; i < yyjson_arr_size(content); ++i) {
        yyjson_val *part = yyjson_arr_get(content, i), *type = yyjson_obj_get(part, "type");
        if (yyjson_equals_str(type, "text")) {
            static const char *const text_keys[] = {"type", "text", NULL};
            if (!ifn_tool_keys(part, text_keys) ||
                !ifn_tool_text_message(t, "<|message_user|>", NULL, yyjson_obj_get(part, "text")))
                return false;
        } else if (yyjson_equals_str(type, "image_url")) {
            if (!ifn_tool_image_part(t, "<|message_user|>", NULL, part))
                return false;
        } else
            return false;
    }
    return t->image_count != 0;
}

static void ifn_tool_destroy(ifn_tool_turn *t) {
    if (t) {
        for (size_t i = 0; i < t->image_count; ++i)
            ifn_media_image_close(t->image_asset[i]);
        t->allocator.release(t->allocator.context, t);
    }
}

static ifn_status ifn_tool_create_mode(const ifn_tool_codec *codec, ifn_infer_allocator a,
                                       ifn_infer_bytes body, uint32_t flags, uint64_t image_limit,
                                       bool latest_image, size_t image_max, ifn_tool_turn **out,
                                       size_t *owned) {
    if (!out || !owned)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    *owned = 0;
    if (!codec || !codec->encode || !codec->decode || !a.allocate || !a.release || !body.data ||
        !body.bytes || body.bytes > (image_limit ? 5u * 1024u * 1024u : 65536u) ||
        image_limit > IFN_INFER_VISION_MAX_CELLS)
        return IFN_INVALID_ARGUMENT;
    size_t parsed = yyjson_read_max_memory_usage((size_t)body.bytes, 0);
    if (!parsed || parsed > 64u * 1024u * 1024u)
        return IFN_LIMIT;
    size_t pool = image_limit ? parsed + 65536 : parsed * 2 + (size_t)body.bytes * 4 + 65536;
    ifn_tool_turn *t = a.allocate(a.context, sizeof *t + pool);
    if (!t)
        return IFN_OUT_OF_MEMORY;
    memset(t, 0, sizeof *t);
    t->allocator = a;
    t->image_limit = image_limit;
    t->latest_image = latest_image;
    t->image_max = image_max;
    t->codec = *codec;
    t->emit_reasoning = (flags & IFN_INFER_OUTPUT_REASONING) != 0;
    t->allocation = sizeof *t + pool;
    yyjson_alc_pool_init(&t->json, t->pool, pool);
    t->document = yyjson_read_opts((char *)body.data, (size_t)body.bytes, 0, &t->json, NULL);
    t->root = t->document ? yyjson_doc_get_root(t->document) : NULL;
    IFN_INFER_INIT(t->input);
    t->input.kind = IFN_INPUT_TOKENS;
    t->input.tokens = t->tokens;
    t->latest_image = t->latest_image && yyjson_obj_get(t->root, "tools");
    if (!t->root || !ifn_tool_unique(t->root, 0) ||
        !(image_limit && !yyjson_obj_get(t->root, "tools") ? ifn_tool_image_prompt(t)
                                                           : ifn_tool_prompt(t)) ||
        (image_limit && !t->image_count)) {
        ifn_status status = t->image_status ? t->image_status : IFN_INVALID_ARGUMENT;
        ifn_tool_destroy(t);
        return status;
    }
    size_t remaining = (size_t)image_limit;
    size_t reservation = t->allocation;
    for (size_t i = 0; i < t->image_count; ++i) {
        ifn_status status =
            remaining ? ifn_media_image_open(a, t->image_url[i], remaining, &t->image_asset[i])
                      : IFN_LIMIT;
        if (status) {
            ifn_tool_destroy(t);
            return status;
        }
        size_t cells = ifn_media_image_tokens(t->image_asset[i]);
        remaining -= cells;
        t->part[t->image_part[i]].bytes = cells;
        size_t charge = ifn_media_image_reservation(t->image_asset[i], IFN_INKLING_HIDDEN);
        if (!charge || charge > SIZE_MAX - reservation) {
            ifn_tool_destroy(t);
            return IFN_LIMIT;
        }
        reservation += charge;
    }
    *out = t;
    *owned = reservation;
    return IFN_OK;
}

static ifn_infer_input_v1 *ifn_tool_input(ifn_tool_turn *t) {
    return t ? &t->input : NULL;
}

static ifn_status ifn_tool_prepare(ifn_tool_turn *t) {
    if (!t)
        return IFN_INVALID_ARGUMENT;

    /* Control IDs are checkpoint-qualified before any client bytes are encoded. */
    const struct {
        const char *tag;
        int32_t id;
    } tags[] = {{"<|message_user|>", IFN_TOOL_USER},
                {"<|message_model|>", IFN_TOOL_MODEL},
                {"<|message_system|>", IFN_TOOL_SYSTEM},
                {"<|message_tool|>", IFN_TOOL_RESULT},
                {"<|content_text|>", IFN_TOOL_TEXT_TAG},
                {"<|content_model_end_sampling|>", IFN_TOOL_EOS},
                {"<|content_thinking|>", IFN_TOOL_THINK},
                {"<|end_message|>", IFN_TOOL_END},
                {"<|content_xml|>", IFN_TOOL_XML},
                {"<|content_invoke_tool_json|>", IFN_TOOL_INVOKE}};

    for (unsigned i = 0; i < sizeof tags / sizeof *tags; i++) {
        int32_t id[2];
        size_t n = 0;
        if (t->codec.encode(t->codec.context, tags[i].tag, strlen(tags[i].tag), 1, id, 2, &n) ||
            n != 1 || id[0] != tags[i].id)
            return IFN_UNSUPPORTED;
    }
    if (t->image_count) {
        int32_t id[2];
        size_t n = 0;
        if (t->codec.encode(t->codec.context, "<|content_image|>", sizeof "<|content_image|>" - 1,
                            1, id, 2, &n) ||
            n != 1 || id[0] != 200005 ||
            t->codec.encode(t->codec.context, "<|unused_200054|>", sizeof "<|unused_200054|>" - 1,
                            1, id, 2, &n) ||
            n != 1 || id[0] != 200054)
            return IFN_UNSUPPORTED;
    }
    t->token_count = 0;
    size_t image_index = 0;
    char ordinary[131072];
    for (size_t i = 0; i < t->parts;) {
        const char *data = t->part[i].data;
        size_t bytes = t->part[i].bytes;
        uint32_t special = t->part[i].special;
        if (special == 2) {
            if (bytes > IFN_TOOL_TOKENS - t->token_count)
                return IFN_LIMIT;
            if (image_index >= t->image_count)
                return IFN_FORMAT;
            ifn_infer_image_span_v1 *span = &t->image_span[image_index];
            IFN_INFER_INIT(*span);
            span->first_token = t->token_count;
            span->token_count = bytes;
            span->image_index = (uint32_t)image_index++;
            for (size_t j = 0; j < bytes; ++j)
                t->tokens[t->token_count++] = 200054;
            ++i;
            continue;
        }
        if (!special) {
            bytes = 0;
            do {
                if (t->part[i].bytes > sizeof ordinary - bytes)
                    return IFN_LIMIT;
                memcpy(ordinary + bytes, t->part[i].data, t->part[i].bytes);
                bytes += t->part[i].bytes;
                i++;
            } while (i < t->parts && !t->part[i].special);
            data = ordinary;
        } else
            i++;
        size_t n = 0;
        ifn_status rc =
            t->codec.encode(t->codec.context, data, bytes, special, t->tokens + t->token_count,
                            IFN_TOOL_TOKENS - t->token_count, &n);
        if (rc)
            return rc;
        if (n > IFN_TOOL_TOKENS - t->token_count)
            return IFN_LIMIT;
        t->token_count += n;
    }
    t->input.token_count = t->token_count;
    return t->token_count ? IFN_OK : IFN_INVALID_ARGUMENT;
}

static bool ifn_tool_escape(char *out, size_t cap, size_t *used, const char *s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        size_t need = c < 32 ? 6 : c == '"' || c == '\\' ? 2 : 1;
        if (need > cap - *used)
            return false;
        if (c < 32) {
            out[(*used)++] = '\\';
            out[(*used)++] = 'u';
            out[(*used)++] = '0';
            out[(*used)++] = '0';
            out[(*used)++] = hex[c >> 4];
            out[(*used)++] = hex[c & 15];
        } else {
            if (need == 2)
                out[(*used)++] = '\\';
            out[(*used)++] = (char)c;
        }
    }
    return true;
}

static bool ifn_tool_append(char *out, size_t cap, size_t *used, const char *s) {
    size_t n = strlen(s);
    if (n > cap - *used)
        return false;
    memcpy(out + *used, s, n);
    *used += n;
    return true;
}

static ifn_status ifn_tool_push(ifn_tool_turn *t, int32_t token) {
    if (!t)
        return IFN_INVALID_ARGUMENT;
    if (t->failed || t->ended || t->pending)
        return IFN_FORMAT;
    if (token == IFN_TOOL_EOS) {
        if (t->state || !t->sections)
            goto fail;
        t->ended = true;
        return IFN_OK;
    }
    if (token == IFN_TOOL_MODEL) {
        if (t->state)
            goto fail;
        t->state = 1;
        t->header_bytes = 0;
        return IFN_OK;
    }
    if (token == IFN_TOOL_TEXT_TAG || token == IFN_TOOL_THINK || token == IFN_TOOL_INVOKE) {
        if (t->state != 1)
            goto fail;
        t->section = (unsigned)token;
        t->state = 2;
        t->body_bytes = 0;
        if (token != IFN_TOOL_INVOKE && t->header_bytes)
            goto fail;
        if (token == IFN_TOOL_INVOKE && !ifn_tool_name(t->header, t->header_bytes))
            goto fail;
        return IFN_OK;
    }
    if (token == IFN_TOOL_END) {
        if (t->state != 2)
            goto fail;
        t->body[t->body_bytes] = 0;
        t->state = 0;
        t->sections++;
        if (t->section == IFN_TOOL_INVOKE) {
            if (t->disabled || t->call_count == IFN_TOOL_CALLS)
                goto fail;
            yyjson_alc alc;
            yyjson_alc_pool_init(&alc, t->parse_pool, sizeof t->parse_pool);
            yyjson_doc *doc = yyjson_read_opts(t->body, t->body_bytes, 0, &alc, NULL);
            yyjson_val *root = doc ? yyjson_doc_get_root(doc) : NULL;
            static const char *const keys[] = {"name", "args", NULL};
            yyjson_val *name = yyjson_obj_get(root, "name"), *args = yyjson_obj_get(root, "args");
            if (!ifn_tool_keys(root, keys) || !ifn_tool_unique(root, 0) || !yyjson_is_obj(args) ||
                !ifn_tool_name(yyjson_get_str(name), yyjson_get_len(name)) ||
                !ifn_tool_declared(t, yyjson_get_str(name)) || !yyjson_equals_str(name, t->header))
                goto fail;
            ifn_tool_call *call = &t->calls[t->call_count];
            size_t n = 0;
            char *encoded = ifn_tool_canonical(args, &alc, &n);
            if (!encoded || n > IFN_TOOL_ARGS)
                goto fail;
            strcpy(call->name, t->header);
            memcpy(call->args, encoded, n);
            call->args[n] = 0;
            call->bytes = n;
            t->call_count++;
            t->pending = 3;
            t->offset = 0;
        } else {
            /* JSON parser provides strict UTF-8 validation without interpreting markers. */
            size_t n = 0;
            if (!ifn_tool_append(t->frame, sizeof t->frame, &n, "\"") ||
                !ifn_tool_escape(t->frame, sizeof t->frame, &n, t->body, t->body_bytes) ||
                !ifn_tool_append(t->frame, sizeof t->frame, &n, "\""))
                goto fail;
            yyjson_alc alc;
            yyjson_alc_pool_init(&alc, t->parse_pool, sizeof t->parse_pool);
            if (!yyjson_read_opts(t->frame, n, 0, &alc, NULL))
                goto fail;
            char *dest = t->section == IFN_TOOL_THINK ? t->reasoning : t->content;
            size_t *used = t->section == IFN_TOOL_THINK ? &t->reasoning_bytes : &t->content_bytes;
            if (t->body_bytes > IFN_TOOL_TEXT - *used)
                goto fail;
            memcpy(dest + *used, t->body, t->body_bytes);
            *used += t->body_bytes;
            t->pending = t->section == IFN_TOOL_THINK ? (t->emit_reasoning ? 2 : 0) : 1;
            t->offset = 0;
        }
        return IFN_OK;
    }
    if (token < 0 || token >= 200000 || !t->state)
        goto fail;
    const void *data = NULL;
    size_t n = 0;
    if (t->codec.decode(t->codec.context, token, &data, &n) || !data)
        goto fail;
    char *dest = t->state == 1 ? t->header : t->body;
    size_t *used = t->state == 1 ? &t->header_bytes : &t->body_bytes;
    size_t cap = t->state == 1 ? 64 : IFN_TOOL_TEXT;
    if (n > cap - *used)
        goto fail;
    memcpy(dest + *used, data, n);
    *used += n;
    dest[*used] = 0;
    return IFN_OK;
fail:
    t->failed = true;
    return IFN_FORMAT;
}

static size_t ifn_tool_fragment(const char *s, size_t left) {
    size_t n = left > 512 ? 512 : left;
    if (n < left)
        while (n && ((unsigned char)s[n] & 0xc0) == 0x80)
            n--;
    return n;
}

static const char *ifn_tool_call_id(ifn_tool_turn *t, uint64_t generation, unsigned index) {
    ifn_tool_call *call = &t->calls[index];
    if (call->id[0])
        return call->id;
    /* IDs need not be globally unique; they must not collide with this
     * conversation after a process restart or a switch between replicas. */
    for (unsigned serial = 0; serial < 64 + IFN_TOOL_CALLS; serial++) {
        snprintf(call->id, sizeof call->id, "call_%" PRIu64 "_%u", generation, serial);
        bool used = false;
        for (unsigned i = 0; i < t->history_count; i++)
            if (!strcmp(call->id, t->history[i].id))
                used = true;
        for (unsigned i = 0; i < index; i++)
            if (!strcmp(call->id, t->calls[i].id))
                used = true;
        if (!used)
            return call->id;
    }
    call->id[0] = 0;
    return NULL;
}

static ifn_status ifn_tool_next(ifn_tool_turn *t, uint64_t generation, ifn_infer_bytes *out) {
    if (!t || !out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_infer_bytes){0};
    if (!t->pending)
        return IFN_OK;
    size_t used = 0, n = 0;
    const char *s = NULL;
    size_t total = 0;
    char prefix[256];
    if (t->pending == 3) {
        ifn_tool_call *c = &t->calls[t->call_count - 1];
        s = c->args;
        total = c->bytes;
        const char *id = ifn_tool_call_id(t, generation, t->call_count - 1);
        if (!id)
            return IFN_LIMIT;
        int written =
            t->offset ? snprintf(prefix, sizeof prefix,
                                 "{\"tool_calls\":[{\"index\":%u,\"function\":{\"arguments\":\"",
                                 t->call_count - 1)
                      : snprintf(prefix, sizeof prefix,
                                 "{\"tool_calls\":[{\"index\":%u,\"id\":\"%s\",\"type\":"
                                 "\"function\",\"function\":{\"name\":\"%s\",\"arguments\":\"",
                                 t->call_count - 1, id, c->name);
        if (written < 0 || (size_t)written >= sizeof prefix)
            return IFN_LIMIT;
    } else {
        s = t->body;
        total = t->body_bytes;
        snprintf(prefix, sizeof prefix, "{\"%s\":\"",
                 t->pending == 2 ? "reasoning_content" : "content");
    }
    n = ifn_tool_fragment(s + t->offset, total - t->offset);
    if (!ifn_tool_append(t->frame, sizeof t->frame, &used, prefix) ||
        !ifn_tool_escape(t->frame, sizeof t->frame, &used, s + t->offset, n) ||
        !ifn_tool_append(t->frame, sizeof t->frame, &used, t->pending == 3 ? "\"}}]}" : "\"}"))
        return IFN_LIMIT;
    t->offset += n;
    if (t->offset == total) {
        if (t->pending == 3)
            t->emitted_calls++;
        t->pending = 0;
    }
    *out = (ifn_infer_bytes){t->frame, used};
    return IFN_OK;
}

/* Byte-level tokenization may stop within one UTF-8 scalar. Keep only a valid
 * trailing prefix; strict section validation still rejects invalid bytes elsewhere. */
static void ifn_tool_trim_utf8(ifn_tool_turn *t) {
    if (!t->body_bytes)
        return;
    size_t at = t->body_bytes - 1;
    while (at && ((unsigned char)t->body[at] & 0xc0) == 0x80)
        at--;
    unsigned char lead = (unsigned char)t->body[at];
    size_t need = lead >= 0xc2 && lead <= 0xdf   ? 2
                  : lead >= 0xe0 && lead <= 0xef ? 3
                  : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                 : 1;
    size_t have = t->body_bytes - at;
    if (have >= need)
        return;
    if (have > 1) {
        unsigned char second = (unsigned char)t->body[at + 1];
        if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
            (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
            return;
    }
    t->body_bytes = at;
}

static ifn_status ifn_tool_finish(ifn_tool_turn *t, uint32_t reason) {
    if (!t)
        return IFN_INVALID_ARGUMENT;
    if (t->failed || t->pending)
        return IFN_FORMAT;
    if (reason == IFN_FINISH_OUTPUT_LIMIT_V1) {
        /* Never turn a budget-exhausted invocation/header into executable calls.
         * Text sections may be closed locally; this does not manufacture EOS. */
        if (t->call_count || t->state == 1 || (t->state == 2 && t->section == IFN_TOOL_INVOKE))
            return IFN_LIMIT;
        if (t->state == 2) {
            ifn_tool_trim_utf8(t);
            ifn_status status = ifn_tool_push(t, IFN_TOOL_END);
            if (status)
                return IFN_LIMIT; /* Includes incomplete/invalid UTF-8 text. */
        }
        t->ended = true; /* Seal the turn; native finish remains OUTPUT_LIMIT. */
        return IFN_OK;
    }
    return t->ended && reason == IFN_FINISH_EOS_V1 ? IFN_OK : IFN_FORMAT;
}

static ifn_status ifn_tool_message(ifn_tool_turn *t, uint64_t gen, ifn_infer_bytes *out) {
    if (!t || !out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_infer_bytes){0};
    size_t n = 0;
    char *s = t->message;
    size_t cap = sizeof t->message;
    if (!ifn_tool_append(s, cap, &n, "{\"role\":\"assistant\",\"content\":\"") ||
        !ifn_tool_escape(s, cap, &n, t->content, t->content_bytes) ||
        !ifn_tool_append(s, cap, &n, "\",\"reasoning_content\":\"") ||
        !ifn_tool_escape(s, cap, &n, t->reasoning, t->emit_reasoning ? t->reasoning_bytes : 0) ||
        !ifn_tool_append(s, cap, &n, "\""))
        return IFN_LIMIT;
    if (t->call_count) {
        if (!ifn_tool_append(s, cap, &n, ",\"tool_calls\":["))
            return IFN_LIMIT;
        for (unsigned i = 0; i < t->call_count; i++) {
            char head[256];
            const char *id = ifn_tool_call_id(t, gen, i);
            if (!id)
                return IFN_LIMIT;
            snprintf(head, sizeof head,
                     "%s{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"%s\","
                     "\"arguments\":\"",
                     i ? "," : "", id, t->calls[i].name);
            if (!ifn_tool_append(s, cap, &n, head) ||
                !ifn_tool_escape(s, cap, &n, t->calls[i].args, t->calls[i].bytes) ||
                !ifn_tool_append(s, cap, &n, "\"}}"))
                return IFN_LIMIT;
        }
        if (!ifn_tool_append(s, cap, &n, "]"))
            return IFN_LIMIT;
    }
    if (!ifn_tool_append(s, cap, &n, "}"))
        return IFN_LIMIT;
    *out = (ifn_infer_bytes){s, n};
    return IFN_OK;
}

static unsigned ifn_tool_calls(ifn_tool_turn *t) {
    return t ? t->call_count : 0;
}

static ifn_status ifn_tool_create(const ifn_tool_codec *c, ifn_infer_allocator a, ifn_infer_bytes b,
                                  uint32_t flags, ifn_tool_turn **out, size_t *owned) {
    return ifn_tool_create_mode(c, a, b, flags, 0, false, 1, out, owned);
}

static ifn_status ifn_tool_image_decode(ifn_tool_turn *t) {
    if (!t || !t->image_count)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < t->image_count; ++i) {
        ifn_status rc = ifn_media_image_decode(t->image_asset[i]);
        if (rc)
            return rc;
    }
    return IFN_OK;
}

static ifn_status ifn_tool_image_extensions(ifn_tool_turn *t, ifn_infer_array *out) {
    if (!t || !out || !t->image_count || !t->token_count)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < t->image_count; ++i) {
        ifn_status rc = ifn_media_image_pixels(t->image_asset[i], &t->image[i]);
        if (rc)
            return rc;
    }
    IFN_INFER_INIT(t->image_input);
    t->image_input.images = (ifn_infer_array){t->image, t->image_count, sizeof t->image[0], 0};
    t->image_input.spans =
        (ifn_infer_array){t->image_span, t->image_count, sizeof t->image_span[0], 0};
    IFN_INFER_INIT(t->image_extension);
    t->image_extension.id = IFN_INFER_EXT_IMAGE_INPUT;
    t->image_extension.version = 1;
    t->image_extension.payload = &t->image_input;
    t->image_extension.payload_bytes = sizeof t->image_input;
    *out = (ifn_infer_array){&t->image_extension, 1, sizeof t->image_extension, 0};
    return IFN_OK;
}

static const ifn_tool_api ifn_tool_base_api = {
    sizeof(ifn_tool_api), ifn_tool_create, ifn_tool_input,   ifn_tool_prepare, ifn_tool_push,
    ifn_tool_next,        ifn_tool_finish, ifn_tool_message, ifn_tool_calls,   ifn_tool_destroy};

const ifn_tool_api *ifn_inkling_tools_api(void) {
    return &ifn_tool_base_api;
}

static ifn_status ifn_tool_create_image(const ifn_tool_codec *c, ifn_infer_allocator a,
                                        ifn_infer_bytes b, uint32_t flags, uint64_t limit,
                                        ifn_tool_turn **out, size_t *owned) {
    return ifn_tool_create_mode(c, a, b, flags, limit, false, 1, out, owned);
}

static ifn_status ifn_tool_create_latest(const ifn_tool_codec *c, ifn_infer_allocator a,
                                         ifn_infer_bytes b, uint32_t flags, uint64_t limit,
                                         ifn_tool_turn **out, size_t *owned) {
    return ifn_tool_create_mode(c, a, b, flags, limit, true, 1, out, owned);
}

const ifn_tool_image_api *ifn_inkling_images_api(void) {
    static const ifn_tool_image_api api = {sizeof(ifn_tool_image_api), &ifn_tool_base_api,
                                           ifn_tool_create_image, ifn_tool_image_decode,
                                           ifn_tool_image_extensions};
    return &api;
}

const ifn_tool_image_api *ifn_inkling_latest_image_api(void) {
    static const ifn_tool_image_api api = {sizeof(ifn_tool_image_api), &ifn_tool_base_api,
                                           ifn_tool_create_latest, ifn_tool_image_decode,
                                           ifn_tool_image_extensions};
    return &api;
}

static ifn_status ifn_tool_create_compare(const ifn_tool_codec *c, ifn_infer_allocator a,
                                          ifn_infer_bytes b, uint32_t flags, uint64_t limit,
                                          ifn_tool_turn **out, size_t *owned) {
    return ifn_tool_create_mode(c, a, b, flags, limit, false, 2, out, owned);
}

const ifn_tool_image_api *ifn_inkling_compare_images_api(void) {
    static const ifn_tool_image_api api = {sizeof(ifn_tool_image_api), &ifn_tool_base_api,
                                           ifn_tool_create_compare, ifn_tool_image_decode,
                                           ifn_tool_image_extensions};
    return &api;
}
