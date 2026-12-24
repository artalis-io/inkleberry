/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * CPU socket fixture, reuses the authoritative lifecycle provider double. */
#include "serving_batch_provider.h"
#include "tools_codec.h"
#include <ifn_infer_vision.h>
#include "../apps/serve/serve_log.h"
#include <serving/ifn_http.h>
#include <serving/ifn_transport_keel.h>
#include <signal.h>
#include <stddef.h>
#include <limits.h>

static ifn_http_observation ifn_http_test_observations[512];
static size_t ifn_http_test_observation_count, ifn_http_test_retire_notifications;

static void ifn_http_test_retired(void *context, ifn_serving_id id, const ifn_serving_result *r) {
    (void)id;
    assert(context == ifn_serving_test_current && r->cleanup_complete);
    ifn_http_test_retire_notifications++;
}

static int ifn_http_test_observe(void *context, const ifn_http_observation *o) {
    (void)context;
    if (getenv("IFN_HTTP_TEST_DROP_OBSERVATIONS") || ifn_http_test_observation_count == 512)
        return 1;
    ifn_http_test_observations[ifn_http_test_observation_count++] = *o;
    return 0;
}

static pthread_mutex_t ifn_http_test_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ifn_http_test_changed = PTHREAD_COND_INITIALIZER;
static bool ifn_http_test_work, ifn_http_test_exit;
static ifn_http_server *ifn_http_test_server;

static void ifn_http_test_dispatch(void *context) {
    (void)context;
    pthread_mutex_lock(&ifn_http_test_gate);
    ifn_http_test_work = true;
    pthread_cond_signal(&ifn_http_test_changed);
    pthread_mutex_unlock(&ifn_http_test_gate);
}

static void *ifn_http_test_worker(void *context) {
    ifn_serving_test *t = context;
    for (;;) {
        pthread_mutex_lock(&ifn_http_test_gate);
        while (!ifn_http_test_work && !ifn_http_test_exit)
            pthread_cond_wait(&ifn_http_test_changed, &ifn_http_test_gate);
        bool exit = ifn_http_test_exit;
        ifn_http_test_work = false;
        pthread_mutex_unlock(&ifn_http_test_gate);
        if (exit)
            break;
        (void)ifn_serving_worker_step(t->server);
    }
    return NULL;
}

/* As inkleberry-serve: the first signal lets admitted requests finish, a
 * second cancels them; main wakes this thread after the loop. */
static void *ifn_http_test_signal(void *context) {
    sigset_t *signals = context;
    int signal_number;
    for (unsigned received = 0; received < 2 && !sigwait(signals, &signal_number); received++) {
        pthread_mutex_lock(&ifn_http_test_gate);
        bool exit = ifn_http_test_exit;
        pthread_mutex_unlock(&ifn_http_test_gate);
        if (exit)
            break;
        ifn_http_stop(ifn_http_test_server);
    }
    return NULL;
}

static uint64_t ifn_http_test_now(void *context) {
    (void)context;
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (uint64_t)time.tv_sec * 1000000000 + (uint64_t)time.tv_nsec;
}

static bool ifn_http_test_raw;
static int32_t ifn_http_test_tokens[32768];
static size_t ifn_http_test_raw_count, ifn_http_test_image_prompt;
static unsigned ifn_http_test_delay;
static unsigned ifn_http_test_unwind; /* 1 slow cancellation, 2 that also poisons */
static bool ifn_http_test_paced, ifn_http_test_length;
static const char *ifn_http_test_probe;
static atomic_uint ifn_http_test_cancelled;
static unsigned char ifn_http_test_cache_scope[64];
static size_t ifn_http_test_cache_scope_bytes;

static ifn_status ifn_http_test_create_request(ifn_infer_session *session,
                                               const ifn_infer_input_v1 *input,
                                               const ifn_infer_request_config_v1 *config,
                                               ifn_infer_request **out, ifn_infer_error_v1 *error) {
    if (config->required_features & IFN_INFER_CAP_IMAGE_INPUT) {
        assert(config->extensions.count == 1);
        const ifn_infer_extension_v1 *extension = config->extensions.data;
        assert(extension->id == IFN_INFER_EXT_IMAGE_INPUT);
        const ifn_infer_image_input_v1 *images = extension->payload;
        assert(images->images.count >= 1 && images->images.count <= 2);
        assert(images->spans.count == images->images.count);
        const ifn_infer_image_v1 *image = images->images.data;
        const ifn_infer_image_span_v1 *span = images->spans.data;
        size_t expected = 0, end = 0;
        for (size_t i = 0; i < images->images.count; ++i) {
            assert(image[i].pixels.data && image[i].pixel_format == IFN_INFER_IMAGE_RGBA8);
            assert(span[i].image_index == i && span[i].first_token >= end);
            end = span[i].first_token + span[i].token_count;
            assert(span[i].token_count && end <= input->token_count);
            for (size_t j = span[i].first_token; j < end; ++j)
                assert(input->tokens[j] == 200054);
            expected += span[i].token_count;
        }
        size_t count = 0;
        for (size_t i = 0; i < input->token_count; ++i)
            if (input->tokens[i] == 200054)
                ++count;
        assert(count == expected);
    }
    ifn_http_test_image_prompt =
        (config->required_features & IFN_INFER_CAP_IMAGE_INPUT) ? (size_t)input->token_count : 0;
    /* Byte-token CPU double; actual model tokenization is covered by infer/native tests. */
    size_t prompt_tokens = input->kind == IFN_INPUT_TOKENS ? (size_t)input->token_count : 0;
    if (input->kind == IFN_INPUT_CHAT) {
        prompt_tokens = 3;
        for (size_t i = 0; i < input->messages.count; i++) {
            const ifn_infer_message_v1 *m =
                (const void *)((const char *)input->messages.data + i * input->messages.stride);
            prompt_tokens += (size_t)m->content.bytes + 3;
        }
    }
    if (getenv("IFN_HTTP_TEST_CONTEXT_LIMIT") &&
        (config->max_output_tokens >= 8192 || prompt_tokens > 8192 - config->max_output_tokens)) {
        *out = NULL;
        error->status = IFN_INFER_CONTEXT_LIMIT;
        error->stage = IFN_STAGE_VALIDATE;
        return IFN_INFER_CONTEXT_LIMIT;
    }
    ifn_http_test_raw = input->kind == IFN_INPUT_TOKENS;
    if (ifn_http_test_raw) {
        assert(config->output_kind == IFN_OUTPUT_RAW_TOKENS &&
               config->max_event_bytes == sizeof(int32_t));
        bool followup = false;
        for (size_t i = 0; i < input->token_count; i++)
            if (input->tokens[i] == 200003)
                followup = true;
        char prompt[65537];
        size_t chars = 0;
        for (size_t i = 0; i < input->token_count && chars < sizeof prompt - 1; i++)
            if (input->tokens[i] >= 0 && input->tokens[i] < 256)
                prompt[chars++] = (char)input->tokens[i];
        prompt[chars] = 0;
        bool declaration = false;
        for (size_t i = 0; i < input->token_count; i++)
            if (input->tokens[i] == 200024)
                declaration = true;
        if (!declaration && !strstr(prompt, "force-call"))
            followup = true;
        const char *one = "<|message_model|>calculator<|content_invoke_tool_json|>{\"name\":"
                          "\"calculator\",\"args\":{\"expression\":\"2+2\"}}<|end_message|>";
        char response_buffer[32768];
        snprintf(response_buffer, sizeof response_buffer, "%s<|content_model_end_sampling|>", one);
        if (strstr(prompt, "two-calls"))
            snprintf(response_buffer, sizeof response_buffer, "%s%s<|content_model_end_sampling|>",
                     one, one);
        if (strstr(prompt, "split-arguments")) {
            char argument[601];
            memset(argument, 'x', 600);
            argument[600] = 0;
            snprintf(
                response_buffer, sizeof response_buffer,
                "<|message_model|>calculator<|content_invoke_tool_json|>{\"name\":\"calculator\","
                "\"args\":{\"expression\":\"%s\"}}<|end_message|><|content_model_end_sampling|>",
                argument);
        }
        if (strstr(prompt, "budget-answer")) {
            char quotes[601];
            for (size_t q = 0; q < 300; q++) {
                quotes[q * 2] = '\\';
                quotes[q * 2 + 1] = '"';
            }
            quotes[600] = 0;
            char one_budget[2048];
            snprintf(one_budget, sizeof one_budget,
                     "<|message_model|>calculator<|content_invoke_tool_json|>{\"name\":"
                     "\"calculator\",\"args\":{\"expression\":\"%s\"}}<|end_message|>",
                     quotes);
            snprintf(response_buffer, sizeof response_buffer, "%s%s<|content_model_end_sampling|>",
                     one_budget, one_budget);
        }
        if (strstr(prompt, "malformed-call"))
            strcpy(response_buffer, "<|message_model|>calculator<|content_invoke_tool_json|>{bad}<|"
                                    "end_message|><|content_model_end_sampling|>");
        if (strstr(prompt, "unknown-tool"))
            strcpy(response_buffer,
                   "<|message_model|>other<|content_invoke_tool_json|>{\"name\":\"other\",\"args\":"
                   "{}}<|end_message|><|content_model_end_sampling|>");
        if (strstr(prompt, "limit-text"))
            strcpy(response_buffer, "<|message_model|><|content_text|>Partial answer");
        if (strstr(prompt, "limit-think"))
            strcpy(response_buffer, "<|message_model|><|content_thinking|>Hidden thought");
        if (strstr(prompt, "limit-header"))
            strcpy(response_buffer, "<|message_model|>calcu");
        if (strstr(prompt, "limit-call"))
            strcpy(response_buffer, "<|message_model|>calculator<|content_invoke_tool_json|>"
                                    "{\"name\":\"calculator\",\"args\":{\"expression\":\"");
        if (strstr(prompt, "limit-after-call"))
            snprintf(response_buffer, sizeof response_buffer, "%s", one);
        if (strstr(prompt, "limit-stream-call"))
            snprintf(response_buffer, sizeof response_buffer,
                     "%s<|message_model|>calculator<|content_invoke_tool_json|>{", one);
        const char *response = followup && !strstr(prompt, "limit-")
                                   ? "<|message_model|><|content_text|>The result is "
                                     "4.<|end_message|><|content_model_end_sampling|>"
                                   : response_buffer;
        assert(!ifn_tool_test_encode(NULL, response, strlen(response), 1, ifn_http_test_tokens,
                                     32768, &ifn_http_test_raw_count));
        if (strstr(prompt, "truncated-call") && ifn_http_test_raw_count)
            ifn_http_test_raw_count--;
        ifn_serving_test_current->events = (unsigned)ifn_http_test_raw_count;
        ifn_http_test_paced = true;
        ifn_http_test_length = strstr(prompt, "limit-") != NULL;
        if (ifn_http_test_raw_count > config->max_output_tokens) {
            ifn_http_test_raw_count = (size_t)config->max_output_tokens;
            ifn_http_test_length = true;
        }
        ifn_serving_test_current->events = (unsigned)ifn_http_test_raw_count;
        ifn_http_test_delay = 0;
        ifn_http_test_probe = NULL;
        return ifn_serving_test_create(session, input, config, out, error);
    }
    const ifn_infer_message_v1 *m = input->messages.data;
    if (input->messages.count && m[0].content.bytes == 13 &&
        !memcmp(m[0].content.data, "reject-native", 13)) {
        *out = NULL;
        error->status = IFN_INVALID_ARGUMENT;
        return IFN_INVALID_ARGUMENT;
    }
    ifn_http_test_probe = NULL;
    static const char prefix[] =
        "Repeat exactly the identifier after the colon, without punctuation or explanation: ";
    if (input->messages.count && m[0].content.bytes > sizeof prefix - 1 &&
        !memcmp(m[0].content.data, prefix, sizeof prefix - 1)) {
        size_t n = (size_t)m[0].content.bytes - (sizeof prefix - 1);
        const char *tail = (const char *)m[0].content.data + sizeof prefix - 1;
        if (n == 5 && !memcmp(tail, "ALPHA", 5))
            ifn_http_test_probe = "ALPHA";
        if (n == 4 && !memcmp(tail, "BETA", 4))
            ifn_http_test_probe = "BETA";
    }
    ifn_http_test_paced =
        input->messages.count && m[0].content.bytes == 5 && !memcmp(m[0].content.data, "paced", 5);
    bool long_run = input->messages.count && m[0].content.bytes == 9 &&
                    !memcmp(m[0].content.data, "qual-long", 9);
    ifn_http_test_paced |= long_run;
    ifn_serving_test_current->events =
        ifn_http_test_probe   ? 1
        : long_run            ? 1024
        : ifn_http_test_paced ? 128
        : input->messages.count && m[0].content.bytes == 5 && !memcmp(m[0].content.data, "empty", 5)
            ? 0
            : 3;
    ifn_http_test_length =
        input->messages.count && m[0].content.bytes == 6 && !memcmp(m[0].content.data, "length", 6);
    if (input->messages.count && m[0].content.bytes == 14 &&
        !memcmp(m[0].content.data, "assert-options", 14)) {
        assert(config->seed == UINT64_MAX && config->max_output_tokens == 42);
        assert(config->temperature == 0.4f && config->top_p == 0.8f);
        assert(config->stops.count == 2);
        const ifn_infer_bytes *stops = config->stops.data;
        assert(stops[0].bytes == 3 && !memcmp(stops[0].data, "END", 3));
    }
    if (!getenv("IFN_HTTP_TEST_PREFIX_CACHE"))
        assert(!config->cache_scope.bytes && !config->cache_scope.data);
    ifn_http_test_delay = 0;
    /* Run until cancelled, then take 300 ms to unwind (the rest of a step);
     * unwind-fail then reports a poisoned session. */
    ifn_http_test_unwind =
        input->messages.count && m[0].content.bytes == 6 && !memcmp(m[0].content.data, "unwind", 6)
            ? 1
        : input->messages.count && m[0].content.bytes == 11 &&
                !memcmp(m[0].content.data, "unwind-fail", 11)
            ? 2
            : 0;
    if (ifn_http_test_unwind)
        ifn_http_test_delay = 3000;
    if (input->messages.count && m[0].content.bytes > 6 &&
        !memcmp(m[0].content.data, "delay:", 6)) {
        char text[32] = {0};
        size_t bytes = (size_t)m[0].content.bytes - 6;
        if (bytes > 20)
            bytes = 20;
        memcpy(text, (const char *)m[0].content.data + 6, bytes);
        unsigned delay = (unsigned)strtoul(text, NULL, 10);
        ifn_http_test_delay = delay < 3000 ? delay : 3000;
    }
    return ifn_serving_test_create(session, input, config, out, error);
}

typedef struct {
    ifn_infer_emit_fn emit;
    void *context;
} ifn_http_test_emitter;

static uint32_t ifn_http_test_paced_emit(void *context, const ifn_infer_event_v1 *event) {
    ifn_http_test_emitter *e = context;
    ifn_infer_event_v1 copy = *event;
    if (ifn_http_test_probe) {
        copy.kind = IFN_EVENT_CONTENT;
        copy.text = (ifn_infer_bytes){ifn_http_test_probe, strlen(ifn_http_test_probe)};
    }
    if (ifn_http_test_raw) {
        copy.kind = IFN_EVENT_TOKENS;
        copy.text = (ifn_infer_bytes){0};
        copy.tokens = &ifn_http_test_tokens[event->sequence];
        copy.token_count = 1;
    }
    uint32_t status = e->emit(e->context, &copy);
    if (ifn_http_test_paced) {
        struct timespec pause_time = {0, 1000000};
        nanosleep(&pause_time, NULL);
    }
    return status;
}

static ifn_status ifn_http_test_generate(ifn_infer_request *request, ifn_infer_emit_fn emit,
                                         void *context, ifn_infer_error_v1 *error) {
    /* Deterministic cache metadata double, not a native-cache correctness test. */
    if (getenv("IFN_HTTP_TEST_PREFIX_CACHE"))
        ifn_serving_test_current->reused_tokens =
            request->scope_bytes && request->scope_bytes == ifn_http_test_cache_scope_bytes &&
                    !memcmp(request->scope, ifn_http_test_cache_scope, request->scope_bytes)
                ? 4
                : 0;
    puts("RUN");
    fflush(stdout);
    uint64_t deadline = ifn_http_test_now(NULL) + (uint64_t)ifn_http_test_delay * 1000000;
    while (ifn_http_test_now(NULL) < deadline && !atomic_load(&request->cancelled)) {
        struct timespec pause_time = {0, 1000000};
        nanosleep(&pause_time, NULL);
    }
    bool unwound = ifn_http_test_unwind && atomic_load(&request->cancelled);
    if (unwound) {
        struct timespec pause_time = {0, 300000000};
        nanosleep(&pause_time, NULL);
    }
    if (unwound && ifn_http_test_unwind == 2)
        ifn_serving_test_current->error_flags = IFN_INFER_ERR_SESSION_POISONED;
    ifn_http_test_emitter emitter = {emit, context};
    ifn_status status = ifn_serving_test_run(request, ifn_http_test_paced_emit, &emitter, error);
    ifn_serving_test_current->error_flags = 0;
    if (ifn_http_test_image_prompt)
        request->result.input_tokens = ifn_http_test_image_prompt;
    if (status == IFN_OK && ifn_http_test_length)
        request->result.finish_reason = IFN_FINISH_OUTPUT_LIMIT_V1;
    if (getenv("IFN_HTTP_TEST_PREFIX_CACHE")) {
        ifn_http_test_cache_scope_bytes = status ? 0 : request->scope_bytes;
        if (ifn_http_test_cache_scope_bytes)
            memcpy(ifn_http_test_cache_scope, request->scope, request->scope_bytes);
    }
    if (status == IFN_CANCELLED)
        atomic_fetch_add(&ifn_http_test_cancelled, 1);
    return status;
}

static int ifn_http_test_authorize(void *context, ifn_infer_bytes header, char *principal,
                                   size_t capacity, size_t *bytes) {
    ifn_serving_test *t = context;
    if (getenv("IFN_HTTP_TEST_PREFIX_CACHE") && header.bytes == 16 &&
        !memcmp(header.data, "Bearer other-key", 16)) {
        assert(capacity >= 5);
        memcpy(principal, "other", 5);
        *bytes = 5;
        return 1;
    }
    if (header.bytes) {
        if (header.bytes > 6 && !memcmp(header.data, "Fault ", 6)) {
            char number[32] = {0};
            size_t count = (size_t)header.bytes - 6;
            if (count > 20)
                return 0;
            memcpy(number, (const char *)header.data + 6, count);
            size_t offset = (size_t)strtoull(number, NULL, 10);
            if (!offset || offset > 50)
                return 0;
            t->fail_at = t->allocations + offset;
        } else if (header.bytes != 15 || memcmp(header.data, "Bearer test-key", 15))
            return 0;
    }
    assert(capacity >= 8);
    memcpy(principal, "loopback", 8);
    *bytes = 8;
    return 1;
}

static const ifn_transport_api_v1 *ifn_http_test_base;
static ifn_transport *ifn_http_test_network;
static ifn_transport_callbacks ifn_http_test_callbacks;
static ifn_serving_test *ifn_http_test_allocator;

/* Deterministically stalled transport connection; no socket buffer-size assumptions. */
static ifn_transport_id ifn_http_test_blocked;
static bool ifn_http_test_block_write;

static void ifn_http_test_request(void *context, ifn_transport_id id,
                                  const ifn_transport_request *req) {
    if (getenv("IFN_HTTP_TEST_BATCH")) {
        const char *body = req->body.data;
        for (size_t i = 0; i + 6 <= req->body.bytes; i++)
            if (!memcmp(body + i, "\"slow\"", 6)) {
                ifn_http_test_blocked = id;
                ifn_http_test_block_write = true;
            }
    }
    ifn_http_test_callbacks.request(context, id, req);
}

static ifn_transport_status ifn_http_test_write(ifn_transport *n, ifn_transport_id id,
                                                const void *p, size_t bytes) {
    if (ifn_http_test_block_write && (id.slot == ifn_http_test_blocked.slot &&
                                      id.generation == ifn_http_test_blocked.generation))
        return IFN_TRANSPORT_BLOCKED;
    return ifn_http_test_base->write(n, id, p, bytes);
}

static void ifn_http_test_closed(void *context, ifn_transport_id id, int completed) {
    (void)context;
    ifn_http_test_allocator->fail_at = 0;
    assert(ifn_http_test_base->write(ifn_http_test_network, id, "stale", 5) ==
           IFN_TRANSPORT_CLOSED);
    assert(ifn_http_test_base->begin(ifn_http_test_network, id, 200, "application/json", NULL, 0) ==
           IFN_TRANSPORT_CLOSED);
    ifn_http_test_callbacks.closed(ifn_http_test_callbacks.context, id, completed);
}

static ifn_transport_status ifn_http_test_network_create(const ifn_transport_config *config,
                                                         ifn_transport **out) {
    ifn_transport_config c = *config;
    ifn_http_test_callbacks = c.callbacks;
    ifn_http_test_allocator = c.allocator.context;
    c.callbacks.closed = ifn_http_test_closed;
    c.callbacks.request = ifn_http_test_request;
    ifn_transport_status status = ifn_http_test_base->create(&c, out);
    if (status == IFN_TRANSPORT_OK)
        ifn_http_test_network = *out;
    return status;
}

static void ifn_http_test_listening(void *context, uint16_t port) {
    (void)context;
    printf("%u\n", port);
    fflush(stdout);
}

/* Protocol double only: native canonical token counts are tested separately. */
static ifn_status ifn_http_test_count(void *context, const ifn_infer_input_v1 *input,
                                      const ifn_infer_request_config_v1 *config, uint64_t *out) {
    (void)context;
    (void)config;
    *out = input->kind == IFN_INPUT_TOKENS ? input->token_count : input->text.bytes;
    if (input->kind == IFN_INPUT_CHAT) {
        *out = 3;
        for (size_t i = 0; i < input->messages.count; i++) {
            const ifn_infer_message_v1 *m =
                (const void *)((const char *)input->messages.data + i * input->messages.stride);
            *out += m->content.bytes + 3;
        }
    }
    return IFN_OK;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, NULL);
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_http_config c = {0};
    c.struct_size = sizeof c;
    c.serving = ifn_serving_test_config(&t);
    c.serving.retired = ifn_http_test_retired;
    c.serving.now_ns = ifn_http_test_now;
    c.serving.event_bytes = 4096;
    c.serving.ring_slots = 16;
    if (getenv("IFN_HTTP_TEST_PREFIX_CACHE")) {
        c.serving.prefix_cache = 1;
        t.features |= IFN_INFER_CAP_PREFIX_CACHE;
    }
    c.serving.queue_wait_ns = UINT64_C(500000000);
    c.serving.max_envelope_bytes = 2 * 1024 * 1024;
    c.request_defaults = (ifn_infer_request_config_v1){0};
    IFN_INFER_INIT(c.request_defaults);
    c.request_defaults.output_kind = IFN_OUTPUT_TEXT;
    c.request_defaults.output_flags = IFN_INFER_OUTPUT_REASONING;
    c.request_defaults.max_event_bytes = 4096;
    c.request_defaults.max_output_tokens = 128;
    c.request_defaults.top_p = 0.95f;
    bool throughput = getenv("IFN_HTTP_TEST_BATCH") != NULL;
    if (throughput) {
        ifn_serving_batch_setup();
        ifn_serving_batch_http = true;
        c.serving.policy = IFN_SERVING_THROUGHPUT;
        const char *selected = getenv("IFN_HTTP_TEST_EXECUTION_PROFILE");
        if (!selected)
            selected = IFN_INFER_BATCH_PROFILE_MMA_V1;
        if (strlen(selected) >= sizeof c.serving.execution_profile)
            return 2;
        strcpy(c.serving.execution_profile, selected);
        ifn_serving_batch_profile.execution_profile = (ifn_infer_bytes){selected, strlen(selected)};
        c.serving.refill = getenv("IFN_HTTP_TEST_REFILL") != NULL;
        c.serving.prefill_slices = getenv("IFN_HTTP_TEST_PREFILL_SLICES") != NULL;
        c.serving.cohort_wait_ns = UINT64_C(20000000);
        c.request_defaults.extensions = (ifn_infer_array){&ifn_serving_batch_extension, 1,
                                                          sizeof ifn_serving_batch_extension, 0};
    }
    c.transport.struct_size = sizeof c.transport;
    c.transport.bind_address = "127.0.0.1";
    c.transport.connections = 16;
    c.transport.body_bytes = 1024 * 1024;
    c.transport.output_bytes = 131072;
    c.transport.read_timeout_ms = 2000;
    bool equal_deadlines = getenv("IFN_HTTP_TEST_EQUAL_DEADLINES") != NULL;
    c.transport.request_timeout_ms = equal_deadlines ? 20 : 5000;
    c.transport.tick_ms = 5;
    ifn_http_test_base = ifn_transport_keel_api();
    ifn_transport_api_v1 network = *ifn_http_test_base;
    network.create = ifn_http_test_network_create;
    network.write = ifn_http_test_write;
    c.network = &network;
    c.model_alias = "inkling-mini";
    if (getenv("IFN_HTTP_TEST_LARGE_VOCAB"))
        c.max_top_k = 262148;
    if (getenv("IFN_HTTP_TEST_LEGACY_SIZE")) {
        c.struct_size = offsetof(ifn_http_config, max_top_k);
        c.max_top_k = 1; /* Must be ignored outside the declared extent. */
    }
    char namespace_label[33] = "test-process", build_label[] = "test-build",
         model_label[] = "test-model";
    const char *test_namespace = getenv("IFN_HTTP_TEST_NAMESPACE");
    if (test_namespace) {
        size_t bytes = strlen(test_namespace);
        assert(bytes && bytes < sizeof namespace_label);
        memcpy(namespace_label, test_namespace, bytes + 1);
    }
    c.request_namespace = namespace_label;
    c.build_id = build_label;
    c.model_id = model_label;
    c.observe = ifn_http_test_observe;
    c.tools = ifn_inkling_tools_api();
    c.tools_codec = ifn_tool_test_codec();
    c.count_codec = ifn_tool_test_codec();
    if (getenv("IFN_HTTP_TEST_IMAGES")) {
        if (getenv("IFN_HTTP_TEST_IMAGES_ONLY"))
            c.tools = NULL;
        c.images = getenv("IFN_HTTP_TEST_LATEST_IMAGE") ? ifn_inkling_latest_image_api()
                                                        : ifn_inkling_images_api();
        if (getenv("IFN_HTTP_TEST_COMPARE_IMAGES"))
            c.images = ifn_inkling_compare_images_api();
        c.image_tokens = getenv("IFN_HTTP_TEST_UHD") ? IFN_INFER_VISION_MAX_CELLS
                                                     : IFN_INFER_VISION_DEFAULT_CELLS;
        c.serving.max_envelope_bytes = (getenv("IFN_HTTP_TEST_UHD") ? 448u : 256u) * 1024u * 1024u;
        c.transport.body_bytes = 5u * 1024u * 1024u;
    }
    c.count_tokens = getenv("IFN_HTTP_TEST_NO_TOKENIZER") ? NULL : ifn_http_test_count;
    c.context_tokens = 8192;
    c.answer_bytes = getenv("IFN_HTTP_TEST_SMALL_ANSWER") ? 1024 : 65536;
    c.deadline_ns =
        getenv("IFN_HTTP_TEST_SMALL_ANSWER") ? UINT64_C(10000000000) : UINT64_C(2000000000);
    if (equal_deadlines)
        c.deadline_ns = UINT64_C(20000000);
    c.stall_ns = UINT64_C(200000000);
    c.shutdown_ns = UINT64_C(2000000000);
    const char *shutdown_ms = getenv("IFN_HTTP_TEST_SHUTDOWN_MS");
    if (shutdown_ms)
        c.shutdown_ns = (uint64_t)strtoul(shutdown_ms, NULL, 10) * 1000000;
    c.authorize = ifn_http_test_authorize;
    c.authorization_context = &t;
    c.dispatch = ifn_http_test_dispatch;
    c.listening = ifn_http_test_listening;
    assert(ifn_http_create(&c, &ifn_http_test_server) == IFN_SERVING_OK);
    memset(namespace_label, 'x', strlen(namespace_label));
    memset(build_label, 'x', strlen(build_label));
    memset(model_label, 'x', strlen(model_label));
    t.server = ifn_http_core(ifn_http_test_server);
    ifn_infer_api_v1 provider = ifn_serving_test_api;
    if (throughput)
        provider = ifn_serving_batch_provider;
    else {
        provider.request_create = ifn_http_test_create_request;
        provider.request_run = ifn_http_test_generate;
    }
    assert(ifn_serving_worker_bind(t.server, &provider, &t.model, &t.session) == IFN_SERVING_OK);
    pthread_t worker, signal_thread;
    assert(!pthread_create(&worker, NULL, ifn_http_test_worker, &t));
    assert(!pthread_create(&signal_thread, NULL, ifn_http_test_signal, &signals));
    /* An unusable session ends the run by itself with a failure (the server
     * exits 1); the summary reports it and the process exit status follows. */
    ifn_serving_status run = ifn_http_run(ifn_http_test_server);
    bool unusable = ifn_http_unusable(ifn_http_test_server);
    pthread_mutex_lock(&ifn_http_test_gate);
    ifn_http_test_exit = true;
    pthread_cond_signal(&ifn_http_test_changed);
    pthread_mutex_unlock(&ifn_http_test_gate);
    assert(!pthread_join(worker, NULL));
    pthread_kill(signal_thread, SIGTERM);
    assert(!pthread_join(signal_thread, NULL));
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
    assert(ifn_http_destroy(&ifn_http_test_server) == IFN_SERVING_OK);
    t.server = NULL;
    printf("{\"run\":%u,\"unusable\":%s,\"cancelled\":%u,\"creates\":%u,\"observations\":[", run,
           unusable ? "true" : "false", atomic_load(&ifn_http_test_cancelled),
           atomic_load(&t.creates));
    for (size_t i = 0; i < ifn_http_test_observation_count; i++) {
        char line[2048];
        size_t bytes = ifn_serve_log_format(&ifn_http_test_observations[i], line, sizeof line);
        assert(bytes);
        printf("%s%.*s", i ? "," : "", (int)(bytes - 1), line);
    }
    printf("],\"retire_notifications\":%zu}\n", ifn_http_test_retire_notifications);
    fflush(stdout);
    ifn_serving_test_end(&t);
    return run == IFN_SERVING_OK ? 0 : 1;
}
