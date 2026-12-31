/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Single-owner P0 probe. Only run through the reserved-device guard. */
#include "engine/device_cuda.h"
#include "infer/nemochonk/device_session.h"
#include "infer/nemochonk/provider.h"
#include "platform/host_clock.h"
#include "cuda_abi.h"
#include "sha256.h"
#ifdef IFN_NANO_COUNTER_RANGE
#include <nvtx3/nvToolsExt.h>
#endif
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/* Mistral Common low-effort field request in nano_quality.py. */
static const int32_t ifn_prompt[] = {1,     36,   3745,  69242, 1322, 7435, 1719, 1449, 1557,
                                     1418,  2358, 23665, 37,    3,    9758, 1327, 7048, 1558,
                                     4137,  1061, 2936,  1275,  1059, 2407, 1061, 2098, 11758,
                                     12813, 3756, 1327,  2978,  1398, 4173, 1046, 4};

enum { IFN_PROMPT_COUNT = sizeof ifn_prompt / sizeof *ifn_prompt, IFN_OUTPUT_CAP = 64 };

typedef struct {
    uint64_t bytes[3], copies, syncs;
} ifn_traffic;

typedef struct {
    ifn_device_backend base;
    ifn_traffic counts;
} ifn_meter;

static int ifn_available(void *ctx, size_t *n) {
    ifn_meter *m = ctx;
    return m->base.available(m->base.context, n);
}

static int ifn_allocate(void *ctx, void **p, size_t n) {
    ifn_meter *m = ctx;
    return m->base.allocate(m->base.context, p, n);
}

static int ifn_release(void *ctx, void *p) {
    ifn_meter *m = ctx;
    return m->base.release(m->base.context, p);
}

#ifdef IFN_ROUTE_FORK_CONTROL
static int ifn_meter_create(void *ctx, void **s) {
    ifn_meter *m = ctx;
    return m->base.stream_create(m->base.context, s);
}

static int ifn_meter_destroy(void *ctx, void *s) {
    ifn_meter *m = ctx;
    return m->base.stream_destroy(m->base.context, s);
}
#endif

static int ifn_sync(void *ctx, void *s) {
    ifn_meter *m = ctx;
    m->counts.syncs++;
    return m->base.sync(m->base.context, s);
}

static int ifn_copy(void *ctx, void *dst, const void *src, size_t n, int kind, void *s) {
    ifn_meter *m = ctx;
    if ((unsigned)kind >= 3 || n > UINT64_MAX - m->counts.bytes[kind])
        return 1;
    m->counts.bytes[kind] += n;
    m->counts.copies++;
    return m->base.copy(m->base.context, dst, src, n, kind, s);
}

typedef struct {
    size_t count;
    uint32_t ids[IFN_OUTPUT_CAP];
    uint64_t start, when[IFN_OUTPUT_CAP];
    ifn_meter *meter;
    ifn_traffic first, last;
#ifdef IFN_NANO_COUNTER_RANGE
    bool capture, active;
#endif
} ifn_sample;

static uint32_t IFN_INFER_CALL ifn_observe(void *ctx, const ifn_infer_event_v1 *e) {
    ifn_sample *s = ctx;
    uint64_t now = ifn_host_now_ns();
    if (e->kind != IFN_EVENT_TOKENS || !e->tokens || e->token_count != 1 ||
        e->sequence != s->count || e->generated_tokens_so_far != s->count + 1 ||
        s->count >= IFN_OUTPUT_CAP || (uint32_t)e->tokens[0] >= 262144 ||
        now <= (s->count ? s->when[s->count - 1] : s->start))
        return IFN_CALLBACK_CANCEL;
    if (s->meter) {
        s->last = s->meter->counts;
        if (!s->count)
            s->first = s->last;
    }
#ifdef IFN_NANO_COUNTER_RANGE
    /* Last warm request only. Exclude prefill, reset and request teardown. */
    if (s->capture && !s->count) {
        nvtxRangePushA("ifn_nano_decode_30");
        s->active = true;
    } else if (s->active && s->count == 30) {
        nvtxRangePop();
        s->active = false;
    }
#endif
    s->when[s->count] = now;
    s->ids[s->count++] = (uint32_t)e->tokens[0];
    return IFN_CALLBACK_CONTINUE;
}

static void ifn_print_traffic(ifn_traffic end, ifn_traffic start) {
    printf("[%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
           end.bytes[IFN_COPY_H2D] - start.bytes[IFN_COPY_H2D],
           end.bytes[IFN_COPY_D2H] - start.bytes[IFN_COPY_D2H],
           end.bytes[IFN_COPY_D2D] - start.bytes[IFN_COPY_D2D], end.copies - start.copies,
           end.syncs - start.syncs);
}

static int ifn_measure(const ifn_infer_api_v1 *api, ifn_infer_session *session, ifn_meter *meter,
                       unsigned index, ifn_sample *control) {
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ifn_prompt;
    input.token_count = IFN_PROMPT_COUNT;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL))
        return 1;
    cfg.max_output_tokens = IFN_OUTPUT_CAP;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_request *r = NULL;
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    ifn_sample sample = {.meter = meter};
#ifdef IFN_NANO_COUNTER_RANGE
    sample.capture = index == 6;
#endif
    if (meter)
        meter->counts = (ifn_traffic){0};
    sample.start = ifn_host_now_ns();
    int failed = !sample.start || api->request_create(session, &input, &cfg, &r, NULL) ||
                 api->request_run(r, ifn_observe, &sample, NULL) ||
                 api->request_result(r, &result, NULL) || result.status ||
                 result.finish_reason != IFN_FINISH_EOS_V1 || result.prefix_reused_tokens ||
                 result.input_tokens != IFN_PROMPT_COUNT || result.generated_tokens != sample.count;
#ifdef IFN_NANO_COUNTER_RANGE
    if (sample.active)
        nvtxRangePop();
    failed |= sample.capture && sample.count != 31;
#endif
    failed |= api->request_close(&r, NULL) != IFN_OK;
    uint64_t end = ifn_host_now_ns();
    size_t start = 0;
    if (failed || sample.count < 3 || end < sample.when[sample.count - 1] ||
        ifn_nano_answer(sample.ids, sample.count, &start) || start != sample.count - 3 ||
        sample.ids[start] != 2936 || sample.ids[start + 1] != 1275 ||
        (index && (control->count != sample.count ||
                   memcmp(control->ids, sample.ids, sample.count * sizeof *sample.ids))))
        return 1;
    if (!index)
        *control = sample;
    ifn_sha256 hash;
    unsigned char digest[32];
    char hex[65];
    ifn_sha256_init(&hash);
    for (size_t i = 0; i < sample.count; i++) {
        uint32_t id = sample.ids[i];
        unsigned char le[4] = {(unsigned char)id, (unsigned char)(id >> 8),
                               (unsigned char)(id >> 16), 0};
        if (!ifn_sha256_update(&hash, le, 4))
            return 1;
    }
    ifn_sha256_final(&hash, digest);
    ifn_sha256_hex(digest, hex);
    printf("{\"sample\":%u,\"inputs\":%u,\"outputs\":%zu,\"sha256\":\"%s\","
           "\"elapsed_ns\":%" PRIu64 ",\"events_ns\":[",
           index, (unsigned)IFN_PROMPT_COUNT, sample.count, hex, end - sample.start);
    for (size_t i = 0; i < sample.count; i++)
        printf("%s%" PRIu64, i ? "," : "", sample.when[i] - sample.start);
    printf("]");
    if (meter) {
        printf(",\"through_first\":");
        ifn_print_traffic(sample.first, (ifn_traffic){0});
        printf(",\"decode\":");
        ifn_print_traffic(sample.last, sample.first);
    }
    return puts("}") < 0 || fflush(stdout) || ferror(stdout);
}

int main(int argc, char **argv) {
    bool traffic = argc == 3 && !strcmp(argv[2], "--traffic");
    const void *table = NULL;
    if ((argc != 2 && !traffic) ||
        ifn_nano_get_api(IFN_INFER_ABI_MAJOR, IFN_INFER_ABI_MINOR, &table) || !table)
        return 1;
    const ifn_infer_api_v1 *api = table;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_model_config_v1 model_cfg;
    IFN_INFER_INIT(model_cfg);
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = ifn_infer_text(argv[1]);
    source.format_id = ifn_infer_text(IFN_NANO_FORMAT);
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_meter meter = {.base = b};
    ifn_device_scope scope = {-1, NULL};
    void *stream = NULL;
    uint64_t start = ifn_host_now_ns();
    int failed = !start || api->defaults(IFN_DEFAULT_MODEL, &model_cfg, NULL) ||
                 api->model_create(&model_cfg, &model, NULL) ||
                 api->model_load(model, &source, NULL);
    uint64_t loaded = ifn_host_now_ns();
    ifn_infer_session_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    ifn_nano_device_binding_v1 binding;
    IFN_INFER_INIT(binding);
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    if (!failed)
        failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
                 api->defaults(IFN_DEFAULT_SESSION, &cfg, NULL);
    if (!failed) {
        binding.backend = traffic ? (ifn_device_backend){.context = &meter,
#ifdef IFN_ROUTE_FORK_CONTROL
                                                         .stream_create = ifn_meter_create,
                                                         .stream_destroy = ifn_meter_destroy,
#endif
                                                         .available = ifn_available,
                                                         .allocate = ifn_allocate,
                                                         .release = ifn_release,
                                                         .copy = ifn_copy,
                                                         .sync = ifn_sync}
                                  : b;
        binding.stream = stream;
        binding.fill = ifn_cuda_memset_async;
        ext.id = IFN_NANO_EXT_DEVICE;
        ext.version = 1;
        ext.payload_bytes = sizeof binding;
        ext.payload = &binding;
        cfg.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
        cfg.context_tokens = IFN_PROMPT_COUNT + IFN_OUTPUT_CAP;
        cfg.max_owned_host_bytes = UINT64_MAX;
#ifdef IFN_NANO_RESIDENT_ROUTE
        cfg.max_owned_device_bytes = (size_t)54 << 30;
#elif defined(IFN_NANO_RESIDENT_FEED)
        cfg.max_owned_device_bytes = (size_t)7 << 30;
#elif defined(IFN_NANO_RESIDENT_GDP)
        cfg.max_owned_device_bytes = (size_t)6 << 30;
#elif defined(IFN_NANO_RESIDENT_OUTPUT)
        cfg.max_owned_device_bytes = (size_t)2 << 30;
#else
        cfg.max_owned_device_bytes = 512u << 20;
#endif
        failed = api->session_create(model, &cfg, &session, NULL) ||
                 api->session_plan(session, &plan, NULL) || api->session_prepare(session, NULL);
    }
    uint64_t ready = ifn_host_now_ns();
    if (!failed)
        failed = loaded <= start || ready <= loaded ||
                 printf("{\"profile\":\"%s\",\"load_ns\":%" PRIu64 ",\"prepare_ns\":%" PRIu64
                        ",\"device_bytes\":%" PRIu64 ",\"mode\":\"%s\"}\n",
                        ifn_nano_provider_profile(), loaded - start, ready - loaded,
                        plan.owned_device_bytes, traffic ? "traffic" : "ordinary") < 0 ||
                 fflush(stdout);
    ifn_sample control = {0};
    for (unsigned i = 0; !failed && i < (traffic ? 1u : 7u); i++)
        failed = ifn_measure(api, session, traffic ? &meter : NULL, i, &control);
    failed |= api->session_close(&session, NULL) != IFN_OK;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    failed |= api->model_close(&model, NULL) != IFN_OK;
    return failed || puts("{\"closed\":true}") < 0 || fflush(stdout);
}
