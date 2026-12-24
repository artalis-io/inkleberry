/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#define _POSIX_C_SOURCE 200809L
#include <serving/ifn_http.h>
#include <ifn_infer_vision.h>
#include <yyjson.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
#include <time.h>
#include <stdarg.h>
#define IFN_HTTP_FRAME 65536u
#define IFN_HTTP_MESSAGES 64u
#define IFN_HTTP_STOPS 8u
/* Upper bound for cancelled requests to retire once the drain cancels them. */
#define IFN_HTTP_CANCEL_GRACE_NS UINT64_C(5000000000)

typedef struct {
    ifn_infer_allocator allocator;
    ifn_infer_input_v1 input;
    ifn_infer_request_config_v1 request;
    ifn_infer_message_v1 messages[IFN_HTTP_MESSAGES];
    ifn_infer_bytes stops[IFN_HTTP_STOPS];
    const ifn_tool_api *tool_api;
    const ifn_tool_image_api *image_api;
    ifn_tool_turn *tool;
    size_t tool_bytes;
    uint64_t counted_tokens;
    size_t used, capacity;
    char text[];
} ifn_http_owner;

typedef struct {
    bool used, closed, streaming, usage, begun, terminal, finishing, retired, collected, armed,
        role_sent, tool_finished, failed, aborted, image, anthropic, block_open, tool_block;
    unsigned block_index;
    char completion_id[64];
    ifn_transport_id connection;
    ifn_serving_id job;
    ifn_tool_turn *tool;
    char *memory, *frame, *content, *reasoning, *answer;
    size_t frame_bytes, content_bytes, reasoning_bytes, answer_bytes, offset;
    uint64_t stamp, progress, created, input_tokens;
    size_t last_pending;
    uint64_t arrival_ns, disconnected_ns;
    ifn_http_observation observation;
} ifn_http_job;

struct ifn_http_server {
    bool images_only;
    ifn_http_config config;
    ifn_serving *core;
    ifn_transport *transport;
    ifn_http_job *jobs;
    char alias[128], request_namespace[33], build_id[65], model_id[65];
    atomic_uint stop; /* stop requests: the first closes admission, a second cancels */
    /* closing: no admission, admitted requests finish; cancelling: the core was
     * shut down (or failed) and every remaining job is being cancelled. */
    bool closing, cancelling, unusable, running, failed, pumping;
    uint64_t shutdown_at, cancel_at;
    uint64_t disconnect_retirements, disconnect_retirement_ns;
    uint64_t chat_requests, completed_responses, aborted_responses, output_limits,
        incomplete_generations, observation_drops, context_limits, errors[7];
};

const char *ifn_http_event_name(uint32_t value) {
    static const char *const names[] = {"admitted", "rejected", "finished"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

const char *ifn_http_outcome_name(uint32_t value) {
    static const char *const names[] = {"pending",
                                        "completed",
                                        "rejected",
                                        "cancelled",
                                        "deadline",
                                        "output_limit",
                                        "incomplete_generation",
                                        "backend_failure",
                                        "disconnected",
                                        "failed",
                                        "shutdown"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

const char *ifn_http_error_name(uint32_t value) {
    static const char *const names[] = {"none",
                                        "invalid_request",
                                        "unauthorized",
                                        "unsupported_media_type",
                                        "admission_limited",
                                        "unavailable",
                                        "deadline_exceeded",
                                        "transport_error",
                                        "invalid_output",
                                        "incomplete_generation",
                                        "backend_failure",
                                        "context_length_exceeded"};
    return value < sizeof names / sizeof *names ? names[value] : "unknown";
}

static ifn_http_job *ifn_http_lookup(ifn_http_server *, ifn_transport_id); /* defined below */
static const ifn_transport_route ifn_http_routes[] = {
    {"GET", "/health"},    {"GET", "/health/live"},  {"GET", "/health/ready"},
    {"GET", "/v1/models"}, {"GET", "/metrics"},      {"POST", "/v1/chat/completions"},
    {"POST", "/tokenize"}, {"POST", "/v1/messages"}, {"POST", "/v1/messages/count_tokens"}};

static void *ifn_http_alloc(ifn_http_server *s, size_t bytes) {
    return s->config.serving.allocator.allocate(s->config.serving.allocator.context, bytes);
}

static void ifn_http_free(ifn_http_server *s, void *p) {
    if (p)
        s->config.serving.allocator.release(s->config.serving.allocator.context, p);
}

static void ifn_http_owner_free(void *context, void *pointer) {
    (void)context;
    ifn_http_owner *o = pointer;
    if (o->tool)
        o->tool_api->destroy(o->tool);
    o->allocator.release(o->allocator.context, o);
}

static uint64_t ifn_http_now(ifn_http_server *s) {
    return s->config.serving.now_ns(s->config.serving.context);
}

static int ifn_http_notify(void *context) {
    ifn_http_server *s = context;
    return s->config.network->wake(s->transport);
}

static uint64_t ifn_http_core_now(void *context) {
    return ifn_http_now(context);
}

static bool ifn_http_equal(ifn_infer_bytes b, const char *text) {
    return b.bytes == strlen(text) && (!b.bytes || !memcmp(b.data, text, (size_t)b.bytes));
}

static void ifn_http_reply_identified(ifn_http_server *s, ifn_transport_id id, unsigned status,
                                      const char *type, const char *body, const char *request_id,
                                      bool anthropic) {
    const ifn_transport_api_v1 *n = s->config.network;
    ifn_transport_header headers[3] = {{"Cache-Control", "no-store"}};
    size_t count = 1;
    if (status == 429 || status == 503)
        headers[count++] = (ifn_transport_header){"Retry-After", "1"};
    if (request_id && request_id[0])
        headers[count++] =
            (ifn_transport_header){anthropic ? "request-id" : "X-Request-ID", request_id};
    if (n->begin(s->transport, id, status, type, headers, count) != IFN_TRANSPORT_OK ||
        n->write(s->transport, id, body, strlen(body)) != IFN_TRANSPORT_OK ||
        n->finish(s->transport, id) != IFN_TRANSPORT_OK)
        (void)n->abort_response(s->transport, id);
}

static void ifn_http_reply_type(ifn_http_server *s, ifn_transport_id id, unsigned status,
                                const char *type, const char *body) {
    ifn_http_job *job = ifn_http_lookup(s, id);
    if (job && !job->begun)
        job->observation.http_status = status;
    ifn_http_reply_identified(s, id, status, type, body, job ? job->observation.request_id : NULL,
                              job && job->anthropic);
}

static void ifn_http_reply(ifn_http_server *s, ifn_transport_id id, unsigned status,
                           const char *body) {
    ifn_http_reply_type(s, id, status, "application/json", body);
}

static void ifn_http_increment(uint64_t *value) {
    if (*value != UINT64_MAX)
        (*value)++;
}

static const unsigned ifn_http_error_codes[] = {400, 401, 415, 422, 429, 503, 504};

/* Fixed-capacity text exposition: names/labels are compile-time policy only. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 4, 5)))
#endif
static bool
ifn_http_metric_text(char *out, size_t cap, size_t *used, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int n = vsnprintf(out + *used, cap - *used, format, args);
    va_end(args);
    if (n < 0 || (size_t)n >= cap - *used)
        return false;
    *used += (size_t)n;
    return true;
}

static bool ifn_http_histogram(char *out, size_t cap, size_t *used, const char *name,
                               const ifn_serving_histogram *h) {
    if (!ifn_http_metric_text(out, cap, used, "# TYPE %s histogram\n", name))
        return false;
    for (unsigned i = 0; i < IFN_SERVING_METRIC_BUCKETS; i++) {
        uint64_t bound = ifn_serving_histogram_bound_ns(i);
        char label[32];
        if (bound == UINT64_MAX)
            memcpy(label, "+Inf", 5);
        else
            snprintf(label, sizeof label, "%.9g", (double)bound / 1e9);
        if (!ifn_http_metric_text(out, cap, used, "%s_bucket{le=\"%s\"} %" PRIu64 "\n", name, label,
                                  h->buckets[i]))
            return false;
    }
    return ifn_http_metric_text(out, cap, used, "%s_sum %.9g\n%s_count %" PRIu64 "\n", name,
                                (double)h->sum_ns / 1e9, name, h->count);
}

static void ifn_http_metrics_reply(ifn_http_server *s, ifn_transport_id id) {
    ifn_serving_metrics m;
    if (ifn_serving_metrics_get(s->core, &m) != IFN_SERVING_OK) {
        (void)s->config.network->abort_response(s->transport, id);
        return;
    }
    uint64_t responses = 0;
    for (uint32_t i = 0; i < s->config.serving.retained; i++)
        responses += s->jobs[i].used ? 1 : 0;
    char text[16384];
    size_t used = 0;

    const struct {
        const char *name;
        uint64_t value;
    } gauges[] = {{"ifn_http_retained_responses", responses},
                  {"ifn_serving_ready", m.ready && !s->closing},
                  {"ifn_serving_prefix_cache_enabled", m.prefix_cache_enabled},
                  {"ifn_serving_refill_enabled", m.refill_enabled},
                  {"ifn_serving_prefill_slices_enabled", m.prefill_slices_enabled},
                  {"ifn_serving_throughput_enabled",
                   s->config.serving.policy == IFN_SERVING_THROUGHPUT},
                  {"ifn_serving_active_jobs", m.active},
                  {"ifn_serving_queued_jobs", m.queued},
                  {"ifn_serving_retained_jobs", m.retained},
                  {"ifn_serving_queue_capacity", m.queue_capacity},
                  {"ifn_serving_retained_capacity", m.retained_capacity}},
      counters[] = {
          {"ifn_serving_jobs_admitted_total", m.admitted},
          {"ifn_serving_jobs_retired_total", m.retired},
          {"ifn_serving_input_tokens_total", m.input_tokens},
          {"ifn_serving_generated_tokens_total", m.generated_tokens},
          {"ifn_serving_prefix_reused_tokens_total", m.prefix_reused_tokens},
          {"ifn_serving_prefix_reuse_requests_total", m.prefix_reuse_requests},
          {"ifn_serving_decode_tokens_total", m.decode_tokens},
          {"ifn_http_chat_requests_total", s->chat_requests},
          {"ifn_http_chat_responses_completed_total", s->completed_responses},
          {"ifn_http_chat_responses_aborted_total", s->aborted_responses},
          {"ifn_http_output_limits_total", s->output_limits},
          {"ifn_http_incomplete_generations_total", s->incomplete_generations},
          {"ifn_http_observation_dropped_total", s->observation_drops},
          {"ifn_http_disconnect_retirements_total", s->disconnect_retirements},
          {"ifn_http_disconnect_retirement_nanoseconds_total", s->disconnect_retirement_ns},
          {"ifn_http_context_limits_total", s->context_limits}};

    for (size_t i = 0; i < sizeof gauges / sizeof *gauges; i++)
        if (!ifn_http_metric_text(text, sizeof text, &used, "# TYPE %s gauge\n%s %" PRIu64 "\n",
                                  gauges[i].name, gauges[i].name, gauges[i].value))
            goto failed;
    for (size_t i = 0; i < sizeof counters / sizeof *counters; i++)
        if (!ifn_http_metric_text(text, sizeof text, &used, "# TYPE %s counter\n%s %" PRIu64 "\n",
                                  counters[i].name, counters[i].name, counters[i].value))
            goto failed;
    if (!ifn_http_metric_text(text, sizeof text, &used,
                              "# TYPE ifn_serving_refill_admissions_total counter\n"
                              "ifn_serving_refill_admissions_total{slot=\"0\"} %" PRIu64 "\n"
                              "ifn_serving_refill_admissions_total{slot=\"1\"} %" PRIu64 "\n",
                              m.refill_admissions[0], m.refill_admissions[1]))
        goto failed;
    if (!ifn_http_metric_text(text, sizeof text, &used,
                              "# TYPE ifn_serving_prefill_slices_total counter\n"
                              "ifn_serving_prefill_slices_total{slot=\"0\"} %" PRIu64 "\n"
                              "ifn_serving_prefill_slices_total{slot=\"1\"} %" PRIu64 "\n",
                              m.prefill_slices[0], m.prefill_slices[1]))
        goto failed;
    static const char *const outcomes[] = {"ok",       "cancelled", "deadline",     "backpressure",
                                           "shutdown", "provider",  "notification", "rejected"};
    _Static_assert(sizeof outcomes / sizeof *outcomes == IFN_SERVING_REASON_REJECTED + 1,
                   "Outcome labels follow the public reasons");
    if (!ifn_http_metric_text(text, sizeof text, &used, "# TYPE ifn_serving_jobs_total counter\n"))
        goto failed;
    for (unsigned i = 0; i <= IFN_SERVING_REASON_REJECTED; i++)
        if (!ifn_http_metric_text(text, sizeof text, &used,
                                  "ifn_serving_jobs_total{outcome=\"%s\"} %" PRIu64 "\n",
                                  outcomes[i], m.outcomes[i]))
            goto failed;
    if (!ifn_http_metric_text(text, sizeof text, &used, "# TYPE ifn_http_errors_total counter\n"))
        goto failed;
    for (unsigned i = 0; i < sizeof ifn_http_error_codes / sizeof *ifn_http_error_codes; i++)
        if (!ifn_http_metric_text(text, sizeof text, &used,
                                  "ifn_http_errors_total{status=\"%u\"} %" PRIu64 "\n",
                                  ifn_http_error_codes[i], s->errors[i]))
            goto failed;
    if (!ifn_http_metric_text(text, sizeof text, &used,
                              "# TYPE ifn_serving_decode_seconds_total "
                              "counter\nifn_serving_decode_seconds_total %.9g\n",
                              (double)m.decode_ns / 1e9) ||
        !ifn_http_histogram(text, sizeof text, &used, "ifn_serving_queue_wait_seconds",
                            &m.queue_wait) ||
        !ifn_http_histogram(text, sizeof text, &used, "ifn_serving_first_output_seconds",
                            &m.first_output) ||
        !ifn_http_histogram(text, sizeof text, &used, "ifn_serving_run_seconds", &m.run))
        goto failed;
    ifn_http_reply_type(s, id, 200, "text/plain; version=0.0.4; charset=utf-8", text);
    return;
failed:
    (void)s->config.network->abort_response(s->transport, id);
}

static void ifn_http_error_identified(ifn_http_server *s, ifn_transport_id id, unsigned status,
                                      const char *message, uint32_t code, const char *request_id,
                                      bool anthropic) {
    for (unsigned i = 0; i < sizeof ifn_http_error_codes / sizeof *ifn_http_error_codes; i++)
        if (ifn_http_error_codes[i] == status)
            ifn_http_increment(&s->errors[i]);
    char body[512];
    const char *type = status == 401   ? "authentication_error"
                       : status == 429 ? "rate_limit_error"
                       : status >= 500 ? (anthropic ? "api_error" : "server_error")
                                       : "invalid_request_error";
    int bytes =
        anthropic ? snprintf(body, sizeof body,
                             "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":\"%s\"}}",
                             type, message)
                  : snprintf(body, sizeof body,
                             "{\"error\":{\"message\":\"%s\",\"code\":\"%s\",\"type\":\"%s\"}}",
                             message, ifn_http_error_name(code), type);
    if (bytes > 0 && (size_t)bytes < sizeof body)
        ifn_http_reply_identified(s, id, status, "application/json", body, request_id, anthropic);
    else
        (void)s->config.network->abort_response(s->transport, id);
}

static uint32_t ifn_http_status_code(unsigned status) {
    return status == 400   ? IFN_HTTP_ERROR_INVALID_REQUEST
           : status == 401 ? IFN_HTTP_ERROR_UNAUTHORIZED
           : status == 415 ? IFN_HTTP_ERROR_MEDIA_TYPE
           : status == 422 ? IFN_HTTP_ERROR_INCOMPLETE_GENERATION
           : status == 429 ? IFN_HTTP_ERROR_ADMISSION
           : status == 504 ? IFN_HTTP_ERROR_DEADLINE
                           : IFN_HTTP_ERROR_UNAVAILABLE;
}

static void ifn_http_error(ifn_http_server *s, ifn_transport_id id, unsigned status,
                           const char *message) {
    ifn_http_job *job = ifn_http_lookup(s, id);
    uint32_t code = job && job->observation.error_code ? job->observation.error_code
                                                       : ifn_http_status_code(status);
    if (job) {
        job->observation.error_code = code;
        if (!job->begun)
            job->observation.http_status = status;
    }
    ifn_http_error_identified(s, id, status, message, code,
                              job ? job->observation.request_id : NULL, job && job->anthropic);
}

static void ifn_http_observe(ifn_http_server *s, const ifn_http_observation *record) {
    if (s->config.observe && s->config.observe(s->config.observation_context, record))
        ifn_http_increment(&s->observation_drops);
}

static uint32_t ifn_http_outcome(const ifn_http_observation *o) {
    if (o->event == IFN_HTTP_REJECTED)
        return IFN_HTTP_REJECTION;
    if (o->event == IFN_HTTP_ADMITTED)
        return IFN_HTTP_PENDING;
    if (o->native_reason == IFN_SERVING_REASON_DEADLINE)
        return IFN_HTTP_DEADLINE;
    if (o->native_reason == IFN_SERVING_REASON_CANCEL)
        return IFN_HTTP_CANCELLED;
    if (o->native_reason == IFN_SERVING_REASON_SHUTDOWN)
        return IFN_HTTP_SHUTDOWN;
    if (o->native_reason == IFN_SERVING_REASON_REJECTED ||
        o->error_code == IFN_HTTP_ERROR_INVALID_REQUEST)
        return IFN_HTTP_REJECTION;
    if ((o->native_status && o->native_status != IFN_CANCELLED) || o->close_status ||
        o->native_reason == IFN_SERVING_REASON_PROVIDER || o->error_code == IFN_HTTP_ERROR_BACKEND)
        return IFN_HTTP_BACKEND_FAILURE;
    if (o->error_code == IFN_HTTP_ERROR_INCOMPLETE_GENERATION)
        return IFN_HTTP_INCOMPLETE;
    if (o->error_code == IFN_HTTP_ERROR_DEADLINE)
        return IFN_HTTP_DEADLINE;
    if (o->error_code || o->native_reason)
        return IFN_HTTP_FAILED;
    if (!o->response_complete)
        return IFN_HTTP_DISCONNECTED;
    if (o->native_finish == IFN_FINISH_OUTPUT_LIMIT_V1)
        return IFN_HTTP_OUTPUT_LIMIT;
    return IFN_HTTP_COMPLETED;
}

static void ifn_http_finished(ifn_http_server *s, ifn_http_job *job) {
    ifn_http_observation *o = &job->observation;
    o->event = IFN_HTTP_FINISHED;
    uint64_t now = ifn_http_now(s);
    o->elapsed_valid = job->arrival_ns && now >= job->arrival_ns;
    o->elapsed_ns = o->elapsed_valid ? now - job->arrival_ns : 0;
    o->outcome = ifn_http_outcome(o);
    ifn_http_observe(s, o);
}

static void ifn_http_retired(void *context, ifn_serving_id id, const ifn_serving_result *r) {
    ifn_http_server *s = context;
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        ifn_http_job *job = &s->jobs[i];
        if (!job->used || job->job.slot != id.slot || job->job.generation != id.generation)
            continue;
        ifn_http_observation *o = &job->observation;
        /* Measure on the loop, independent of observer polling and log delivery. */
        if (job->disconnected_ns && r->reason == IFN_SERVING_REASON_CANCEL) {
            uint64_t now = ifn_http_now(s);
            if (now >= job->disconnected_ns) {
                uint64_t elapsed = now - job->disconnected_ns;
                ifn_http_increment(&s->disconnect_retirements);
                if (UINT64_MAX - s->disconnect_retirement_ns < elapsed)
                    s->disconnect_retirement_ns = UINT64_MAX;
                else
                    s->disconnect_retirement_ns += elapsed;
            }
        }
        o->native_called = r->native_called;
        o->native_reason = r->reason;
        o->native_status = r->native_status;
        o->close_status = r->close_status;
        o->native_finish = r->native_finish;
        o->cleanup_complete = r->cleanup_complete;
        o->usage_valid = r->usage_valid;
        o->input_tokens = r->input_tokens;
        o->generated_tokens = r->generated_tokens;
        o->queue_ns = r->queue_ns;
        o->first_output = r->first_output;
        o->first_output_ns = r->first_output_ns;
        o->run_ns = r->run_ns;
        break;
    }
    if (s->config.serving.retired)
        s->config.serving.retired(s->config.serving.context, id, r);
}

static void ifn_http_reject(ifn_http_server *s, ifn_transport_id id, ifn_http_observation *o,
                            uint64_t start, bool anthropic, unsigned status, const char *message) {
    o->event = IFN_HTTP_REJECTED;
    o->http_status = status;
    o->error_code = ifn_http_status_code(status);
    o->outcome = IFN_HTTP_REJECTION;
    uint64_t now = ifn_http_now(s);
    o->elapsed_valid = start && now >= start;
    o->elapsed_ns = o->elapsed_valid ? now - start : 0;
    ifn_http_error_identified(s, id, status, message, o->error_code, o->request_id, anthropic);
    if (o->request_id[0])
        ifn_http_observe(s, o);
}

static bool ifn_http_keys(yyjson_val *object, const char *const *allowed) {
    if (!yyjson_is_obj(object) || yyjson_obj_size(object) > 32)
        return false;
    size_t i, count;
    yyjson_val *key, *value;
    yyjson_obj_foreach(object, i, count, key, value) {
        (void)value;
        const char *name = yyjson_get_str(key);
        bool known = false;
        for (size_t j = 0; allowed[j]; j++)
            if (yyjson_equals_str(key, allowed[j]))
                known = true;
        if (!known)
            return false;
        /* yyjson preserves duplicates: do not accept ambiguous first/last-key policy. */
        size_t j, length;
        yyjson_val *other, *ignored;
        yyjson_obj_foreach(object, j, length, other, ignored) {
            (void)ignored;
            if (j < i && yyjson_get_len(key) == yyjson_get_len(other) &&
                !memcmp(name, yyjson_get_str(other), yyjson_get_len(key)))
                return false;
        }
    }
    return true;
}

static bool ifn_http_copy_string(ifn_http_owner *o, yyjson_val *value, ifn_infer_bytes *out) {
    if (!yyjson_is_str(value))
        return false;
    size_t bytes = yyjson_get_len(value);
    if (bytes > o->capacity - o->used)
        return false;
    if (memchr(yyjson_get_str(value), 0, bytes))
        return false;
    char *text = o->text + o->used;
    memcpy(text, yyjson_get_str(value), bytes);
    o->used += bytes;
    *out = (ifn_infer_bytes){text, bytes};
    return true;
}

/* Messages text blocks make up one logical message. Preserve byte order and
 * the native template's single role boundary even when clients split blocks. */
static bool ifn_http_anthropic_text(ifn_http_owner *o, yyjson_val *v, ifn_infer_bytes *out) {
    if (yyjson_is_str(v))
        return ifn_http_copy_string(o, v, out);
    if (!yyjson_is_arr(v) || !yyjson_arr_size(v) || yyjson_arr_size(v) > 128)
        return false;
    static const char *const keys[] = {"type", "text", NULL};
    size_t start = o->used, index, count;
    yyjson_val *block;
    yyjson_arr_foreach(v, index, count, block) {
        ifn_infer_bytes part;
        if (!ifn_http_keys(block, keys) ||
            !yyjson_equals_str(yyjson_obj_get(block, "type"), "text") ||
            !ifn_http_copy_string(o, yyjson_obj_get(block, "text"), &part))
            return false;
    }
    *out = (ifn_infer_bytes){o->text + start, o->used - start};
    return true;
}

static bool ifn_http_json_copy(yyjson_mut_doc *doc, yyjson_mut_val *to, const char *key,
                               yyjson_val *from) {
    return from && yyjson_mut_obj_add_val(doc, to, key, yyjson_val_mut_copy(doc, from));
}

static bool ifn_http_anthropic_parts(ifn_http_server *s, yyjson_mut_doc *doc, yyjson_mut_val *out,
                                     yyjson_val *block, bool *imaging) {
    static const char *const text_keys[] = {"type", "text", NULL};
    static const char *const image_keys[] = {"type", "source", NULL};
    static const char *const source_keys[] = {"type", "media_type", "data", NULL};
    yyjson_val *type = yyjson_obj_get(block, "type");
    if (yyjson_equals_str(type, "text"))
        return ifn_http_keys(block, text_keys) && yyjson_is_str(yyjson_obj_get(block, "text")) &&
               yyjson_mut_arr_append(out, yyjson_val_mut_copy(doc, block));
    yyjson_val *source = yyjson_obj_get(block, "source");
    if (!yyjson_equals_str(type, "image") || !ifn_http_keys(block, image_keys) ||
        !ifn_http_keys(source, source_keys) ||
        !yyjson_equals_str(yyjson_obj_get(source, "type"), "base64"))
        return false;
    yyjson_val *mime = yyjson_obj_get(source, "media_type"), *data = yyjson_obj_get(source, "data");
    const char *prefix = yyjson_equals_str(mime, "image/png")    ? "data:image/png;base64,"
                         : yyjson_equals_str(mime, "image/jpeg") ? "data:image/jpeg;base64,"
                                                                 : NULL;
    if (!prefix || !yyjson_is_str(data))
        return false;
    size_t base = strlen(prefix), bytes = yyjson_get_len(data);
    if (bytes > 4u * 1024u * 1024u - base)
        return false;
    char *url = ifn_http_alloc(s, base + bytes);
    if (!url)
        return false;
    memcpy(url, prefix, base);
    memcpy(url + base, yyjson_get_str(data), bytes);
    yyjson_mut_val *part = yyjson_mut_obj(doc);
    yyjson_mut_val *link = part ? yyjson_mut_obj_add_obj(doc, part, "image_url") : NULL;
    *imaging = true;
    bool ok = link && yyjson_mut_obj_add_str(doc, part, "type", "image_url") &&
              yyjson_mut_obj_add_strncpy(doc, link, "url", url, base + bytes) &&
              yyjson_mut_arr_append(out, part);
    ifn_http_free(s, url);
    return ok;
}

static yyjson_mut_val *ifn_http_anthropic_message(yyjson_mut_doc *doc, yyjson_mut_val *messages,
                                                  const char *role) {
    yyjson_mut_val *m = yyjson_mut_obj(doc);
    return m && yyjson_mut_obj_add_str(doc, m, "role", role) && yyjson_mut_arr_append(messages, m)
               ? m
               : NULL;
}

static bool ifn_http_anthropic_history(ifn_http_server *s, yyjson_mut_doc *doc,
                                       yyjson_mut_val *messages, yyjson_val *input,
                                       yyjson_alc *allocator, bool *imaging) {
    static const char *const message_keys[] = {"role", "content", NULL};
    static const char *const call_keys[] = {"type", "id", "name", "input", NULL};
    static const char *const result_keys[] = {"type", "tool_use_id", "content", "is_error", NULL};
    yyjson_val *role = yyjson_obj_get(input, "role"), *content = yyjson_obj_get(input, "content");
    bool user = yyjson_equals_str(role, "user");
    if (!ifn_http_keys(input, message_keys) || (!user && !yyjson_equals_str(role, "assistant")))
        return false;
    const char *role_name = user ? "user" : "assistant";
    if (yyjson_is_str(content)) {
        yyjson_mut_val *m = ifn_http_anthropic_message(doc, messages, role_name);
        return m && ifn_http_json_copy(doc, m, "content", content);
    }
    if (!yyjson_is_arr(content) || !yyjson_arr_size(content) || yyjson_arr_size(content) > 128)
        return false;
    yyjson_mut_val *parts = yyjson_mut_arr(doc), *calls = yyjson_mut_arr(doc);
    if (!parts || !calls)
        return false;
    size_t index, count;
    yyjson_val *block;
    yyjson_arr_foreach(content, index, count, block) {
        yyjson_val *type = yyjson_obj_get(block, "type");
        if (user && yyjson_equals_str(type, "tool_result")) {
            yyjson_val *payload = yyjson_obj_get(block, "content"),
                       *error = yyjson_obj_get(block, "is_error");
            if (yyjson_mut_arr_size(parts) || !ifn_http_keys(block, result_keys) ||
                (error && !yyjson_is_bool(error)))
                return false;
            yyjson_mut_val *m = ifn_http_anthropic_message(doc, messages, "tool");
            if (!m ||
                !ifn_http_json_copy(doc, m, "tool_call_id", yyjson_obj_get(block, "tool_use_id")))
                return false;
            if (yyjson_is_str(payload)) {
                if (!ifn_http_json_copy(doc, m, "content", payload))
                    return false;
            } else if (yyjson_is_arr(payload) && yyjson_arr_size(payload) &&
                       yyjson_arr_size(payload) <= 128) {
                yyjson_mut_val *items = yyjson_mut_obj_add_arr(doc, m, "content");
                size_t j, length;
                yyjson_val *item;
                yyjson_arr_foreach(payload, j, length, item) {
                    if (!items || !ifn_http_anthropic_parts(s, doc, items, item, imaging))
                        return false;
                }
            } else
                return false;
            /* The runtime treats tool output as caller-owned text. Add an explicit
             * semantic label for failed tools without changing successful output. */
            if (yyjson_get_bool(error)) {
                yyjson_mut_val *value = yyjson_mut_obj_get(m, "content");
                yyjson_mut_val *marked = yyjson_mut_arr(doc), *label = yyjson_mut_obj(doc);
                if (!marked || !label || !yyjson_mut_obj_add_str(doc, label, "type", "text") ||
                    !yyjson_mut_obj_add_str(doc, label, "text", "[Tool returned an error]") ||
                    !yyjson_mut_arr_append(marked, label))
                    return false;
                if (yyjson_mut_is_arr(value)) {
                    while (yyjson_mut_arr_size(value))
                        if (!yyjson_mut_arr_append(marked, yyjson_mut_arr_remove_first(value)))
                            return false;
                } else {
                    yyjson_mut_val *text = yyjson_mut_obj(doc);
                    if (!text || !yyjson_mut_obj_add_str(doc, text, "type", "text") ||
                        !yyjson_mut_obj_add_strn(doc, text, "text", yyjson_mut_get_str(value),
                                                 yyjson_mut_get_len(value)) ||
                        !yyjson_mut_arr_append(marked, text))
                        return false;
                }
                if (!yyjson_mut_obj_put(m, yyjson_mut_str(doc, "content"), marked))
                    return false;
            }
        } else if (!user && yyjson_equals_str(type, "tool_use")) {
            yyjson_val *args = yyjson_obj_get(block, "input");
            if (!ifn_http_keys(block, call_keys) || !yyjson_is_obj(args))
                return false;
            size_t bytes;
            const char *serialized = yyjson_val_write_opts(args, 0, allocator, &bytes, NULL);
            yyjson_mut_val *entry = yyjson_mut_obj(doc);
            yyjson_mut_val *fn = entry ? yyjson_mut_obj_add_obj(doc, entry, "function") : NULL;
            if (!serialized || !fn || !yyjson_mut_obj_add_str(doc, entry, "type", "function") ||
                !ifn_http_json_copy(doc, entry, "id", yyjson_obj_get(block, "id")) ||
                !ifn_http_json_copy(doc, fn, "name", yyjson_obj_get(block, "name")) ||
                !yyjson_mut_obj_add_strn(doc, fn, "arguments", serialized, bytes) ||
                !yyjson_mut_arr_append(calls, entry))
                return false;
        } else if (yyjson_mut_arr_size(calls) ||
                   !ifn_http_anthropic_parts(s, doc, parts, block, imaging))
            return false;
    }
    if (!yyjson_mut_arr_size(parts) && !yyjson_mut_arr_size(calls))
        return true; /* results are already independent messages */
    yyjson_mut_val *m = ifn_http_anthropic_message(doc, messages, role_name);
    return m && (!yyjson_mut_arr_size(parts) || yyjson_mut_obj_add_val(doc, m, "content", parts)) &&
           (!yyjson_mut_arr_size(calls) || yyjson_mut_obj_add_val(doc, m, "tool_calls", calls));
}

static bool ifn_http_anthropic_has_media(yyjson_val *messages) {
    for (size_t i = 0; i < yyjson_arr_size(messages); ++i) {
        yyjson_val *parts = yyjson_obj_get(yyjson_arr_get(messages, i), "content");
        for (size_t j = 0; j < yyjson_arr_size(parts); ++j)
            if (yyjson_equals_str(yyjson_obj_get(yyjson_arr_get(parts, j), "type"), "image"))
                return true;
    }
    return false;
}

static bool ifn_http_anthropic_depth(yyjson_val *v, unsigned depth) {
    if (depth > 32)
        return false;
    size_t i, n;
    yyjson_val *key, *child;
    if (yyjson_is_obj(v)) {
        yyjson_obj_foreach(v, i, n, key,
                           child) if (!ifn_http_anthropic_depth(child, depth + 1)) return false;
    } else if (yyjson_is_arr(v)) {
        yyjson_arr_foreach(v, i, n,
                           child) if (!ifn_http_anthropic_depth(child, depth + 1)) return false;
    }
    return true;
}

static ifn_infer_bytes ifn_http_anthropic_convert(ifn_http_server *s, yyjson_val *root,
                                                  yyjson_alc *allocator, bool *imaging) {
    static const char *const tool_keys[] = {"name", "description", "input_schema", NULL};
    static const char *const choice_keys[] = {"type", NULL};
    if (!ifn_http_anthropic_depth(root, 0))
        return (ifn_infer_bytes){0};
    yyjson_mut_doc *doc = yyjson_mut_doc_new(allocator);
    yyjson_mut_val *normalized = doc ? yyjson_mut_obj(doc) : NULL;
    yyjson_mut_val *messages =
        normalized ? yyjson_mut_obj_add_arr(doc, normalized, "messages") : NULL;
    yyjson_val *system = yyjson_obj_get(root, "system"), *tools = yyjson_obj_get(root, "tools"),
               *choice = yyjson_obj_get(root, "tool_choice"),
               *input = yyjson_obj_get(root, "messages");
    if (!messages || !ifn_http_json_copy(doc, normalized, "model", yyjson_obj_get(root, "model")) ||
        !yyjson_is_arr(input) || !yyjson_arr_size(input) ||
        yyjson_arr_size(input) > IFN_HTTP_MESSAGES)
        return (ifn_infer_bytes){0};
    if (system) {
        yyjson_mut_val *m = ifn_http_anthropic_message(doc, messages, "system");
        if (!m || !ifn_http_json_copy(doc, m, "content", system))
            return (ifn_infer_bytes){0};
    }
    size_t i, count;
    yyjson_val *item;
    yyjson_arr_foreach(input, i, count, item) {
        if (!ifn_http_anthropic_history(s, doc, messages, item, allocator, imaging))
            return (ifn_infer_bytes){0};
    }
    if (tools) {
        if (!yyjson_is_arr(tools) || !yyjson_arr_size(tools) || yyjson_arr_size(tools) > 32)
            return (ifn_infer_bytes){0};
        yyjson_mut_val *list = yyjson_mut_obj_add_arr(doc, normalized, "tools");
        yyjson_arr_foreach(tools, i, count, item) {
            yyjson_mut_val *tool = yyjson_mut_obj(doc);
            yyjson_mut_val *fn = tool ? yyjson_mut_obj_add_obj(doc, tool, "function") : NULL;
            yyjson_val *description = yyjson_obj_get(item, "description");
            if (!list || !fn || !ifn_http_keys(item, tool_keys) ||
                !yyjson_mut_obj_add_str(doc, tool, "type", "function") ||
                !ifn_http_json_copy(doc, fn, "name", yyjson_obj_get(item, "name")) ||
                !ifn_http_json_copy(doc, fn, "parameters", yyjson_obj_get(item, "input_schema")) ||
                (description && !ifn_http_json_copy(doc, fn, "description", description)) ||
                !yyjson_mut_arr_append(list, tool))
                return (ifn_infer_bytes){0};
        }
    }
    if (choice) {
        yyjson_val *type = yyjson_obj_get(choice, "type");
        if (!tools || !ifn_http_keys(choice, choice_keys) ||
            (!yyjson_equals_str(type, "auto") && !yyjson_equals_str(type, "none")) ||
            !ifn_http_json_copy(doc, normalized, "tool_choice", type))
            return (ifn_infer_bytes){0};
    }
    size_t bytes = 0;
    const char *encoded = yyjson_mut_val_write_opts(normalized, 0, allocator, &bytes, NULL);
    return (ifn_infer_bytes){encoded, bytes};
}

static ifn_status ifn_http_prepare_tools(void *context, ifn_infer_error_v1 *error) {
    ifn_http_owner *o = context;
    ifn_status status = o->tool_api->prepare(o->tool);
    if (status) {
        if (status == IFN_BUFFER_TOO_SMALL)
            status = IFN_LIMIT;
        error->status = status;
        return status;
    }
    if (o->image_api) {
        status = o->image_api->decode(o->tool);
        if (!status)
            status = o->image_api->extensions(o->tool, &o->request.extensions);
        if (status) {
            if (status == IFN_FORMAT)
                status = IFN_INVALID_ARGUMENT;
            error->status = status;
            return status;
        }
    }
    o->input = *o->tool_api->input(o->tool);
    return IFN_OK;
}

static ifn_http_owner *ifn_http_parse(ifn_http_server *s, const ifn_transport_request *req,
                                      bool counting, bool anthropic, bool *stream, bool *usage,
                                      const char **error, unsigned *http) {
    static const char *const allowed[] = {"model",
                                          "messages",
                                          "tools",
                                          "tool_choice",
                                          "stream",
                                          "stream_options",
                                          "temperature",
                                          "top_p",
                                          "seed",
                                          "stop",
                                          "max_tokens",
                                          "max_completion_tokens",
                                          "n",
                                          "frequency_penalty",
                                          "presence_penalty",
                                          NULL};
    *error = "Invalid or unsupported chat request";
    *http = 400;
    *stream = *usage = false;
    if (!req->body.bytes || req->body.bytes > s->config.transport.body_bytes)
        return NULL;
    size_t pool_bytes = yyjson_read_max_memory_usage((size_t)req->body.bytes, 0);
    if (!pool_bytes || pool_bytes > 64u * 1024u * 1024u)
        return NULL;
    void *pool = ifn_http_alloc(s, pool_bytes);
    if (!pool) {
        *http = 503;
        *error = "JSON budget unavailable";
        return NULL;
    }
    yyjson_alc allocator;
    yyjson_alc_pool_init(&allocator, pool, pool_bytes);
    yyjson_doc *doc =
        yyjson_read_opts((char *)req->body.data, (size_t)req->body.bytes, 0, &allocator, NULL);
    ifn_http_owner *o = NULL;
    void *conversion = NULL;
    if (!doc)
        goto done;
    yyjson_val *root = yyjson_doc_get_root(doc), *v;
    static const char *const count_allowed[] = {"model",
                                                "messages",
                                                "tools",
                                                "tool_choice",
                                                "prompt",
                                                "add_generation_prompt",
                                                "continue_final_message",
                                                "add_special_tokens",
                                                NULL};
    static const char *const messages_allowed[] = {
        "model", "system",     "messages", "stream",      "temperature", "top_p",
        "top_k", "max_tokens", "tools",    "tool_choice", "metadata",    NULL};
    static const char *const messages_count_allowed[] = {"model", "system",      "messages",
                                                         "tools", "tool_choice", NULL};
    const char *const *request_keys = anthropic
                                          ? (counting ? messages_count_allowed : messages_allowed)
                                          : (counting ? count_allowed : allowed);
    if (!ifn_http_keys(root, request_keys))
        goto done;
    if (anthropic) {
        static const char *const metadata_keys[] = {"user_id", NULL};
        yyjson_val *meta = yyjson_obj_get(root, "metadata");
        if (meta &&
            (!ifn_http_keys(meta, metadata_keys) ||
             (yyjson_obj_get(meta, "user_id") && !yyjson_is_str(yyjson_obj_get(meta, "user_id")))))
            goto done;
        if (s->config.network->minor >= 1 && ifn_http_equal(req->api_version, "2026-10-21") &&
            (yyjson_obj_get(root, "temperature") || yyjson_obj_get(root, "top_p") ||
             yyjson_obj_get(root, "top_k"))) {
            *error = "Sampling parameters require anthropic-version: 2023-06-01";
            goto done;
        }
    }
    v = yyjson_obj_get(root, "model");
    if (!yyjson_equals_str(v, s->alias)) {
        *error = "Unknown model alias";
        goto done;
    }
    o = ifn_http_alloc(s, sizeof *o + (size_t)req->body.bytes);
    if (!o) {
        *http = 503;
        *error = "Request budget unavailable";
        goto done;
    }
    memset(o, 0, sizeof *o);
    o->allocator = s->config.serving.allocator;
    o->capacity = (size_t)req->body.bytes;
    IFN_INFER_INIT(o->input);
    o->input.kind = IFN_INPUT_CHAT;
    o->request = s->config.request_defaults;
    o->request.cache_scope = (ifn_infer_bytes){0};
    if (counting) {
        v = yyjson_obj_get(root, "add_generation_prompt");
        if (v && (!yyjson_is_bool(v) || !yyjson_get_bool(v)))
            goto invalid;
        v = yyjson_obj_get(root, "continue_final_message");
        if (v && (!yyjson_is_bool(v) || yyjson_get_bool(v)))
            goto invalid;
        v = yyjson_obj_get(root, "add_special_tokens");
        if (v && (!yyjson_is_bool(v) || yyjson_get_bool(v)))
            goto invalid;
    }
    bool raw = counting && yyjson_obj_get(root, "prompt") != NULL;
    bool tooling = yyjson_obj_get(root, "tools") != NULL;
    if (s->images_only && (tooling || yyjson_obj_get(root, "tool_choice"))) {
        *error = "Tools are disabled";
        goto invalid;
    }
    bool imaging = false;
    yyjson_val *image_messages = yyjson_obj_get(root, "messages");
    for (size_t i = 0; !anthropic && i < yyjson_arr_size(image_messages); i++) {
        yyjson_val *parts = yyjson_obj_get(yyjson_arr_get(image_messages, i), "content");
        for (size_t j = 0; j < yyjson_arr_size(parts); j++)
            if (yyjson_equals_str(yyjson_obj_get(yyjson_arr_get(parts, j), "type"), "image_url"))
                imaging = true;
    }
    ifn_infer_bytes tool_body = req->body;
    if (anthropic) {
        o->request.output_flags &= ~IFN_INFER_OUTPUT_REASONING;
        if (!counting && !yyjson_obj_get(root, "max_tokens"))
            goto invalid;
        if (tooling || yyjson_obj_get(root, "tool_choice") ||
            ifn_http_anthropic_has_media(image_messages)) {
            size_t bytes = (size_t)req->body.bytes * 8 + 128 * 1024;
            if (bytes > 64u * 1024u * 1024u)
                goto invalid;
            conversion = ifn_http_alloc(s, bytes);
            if (!conversion) {
                *http = 503;
                *error = "JSON conversion budget unavailable";
                goto invalid;
            }
            yyjson_alc conversion_allocator;
            yyjson_alc_pool_init(&conversion_allocator, conversion, bytes);
            tool_body = ifn_http_anthropic_convert(s, root, &conversion_allocator, &imaging);
            if (!tool_body.data || tool_body.bytes > s->config.transport.body_bytes)
                goto invalid;
        }
    }
    if (anthropic && !tooling && !imaging) {
        static const char *const message_keys[] = {"role", "content", NULL};
        yyjson_val *system = yyjson_obj_get(root, "system");
        size_t used = 0;
        size_t count = yyjson_arr_size(image_messages);
        if (!count || count > IFN_HTTP_MESSAGES - (system != NULL))
            goto invalid;
        if (system) {
            ifn_infer_message_v1 *m = &o->messages[used++];
            IFN_INFER_INIT(*m);
            m->role = IFN_ROLE_SYSTEM;
            m->content_present = 1;
            if (!ifn_http_anthropic_text(o, system, &m->content))
                goto invalid;
        }
        for (size_t i = 0; i < count; ++i) {
            yyjson_val *input = yyjson_arr_get(image_messages, i);
            if (!ifn_http_keys(input, message_keys))
                goto invalid;
            ifn_infer_message_v1 *m = &o->messages[used++];
            IFN_INFER_INIT(*m);
            yyjson_val *role = yyjson_obj_get(input, "role");
            m->role = yyjson_equals_str(role, "user")        ? IFN_ROLE_USER
                      : yyjson_equals_str(role, "assistant") ? IFN_ROLE_ASSISTANT
                                                             : 0;
            m->content_present = 1;
            if (!m->role ||
                !ifn_http_anthropic_text(o, yyjson_obj_get(input, "content"), &m->content))
                goto invalid;
        }
        o->input.messages = (ifn_infer_array){o->messages, used, sizeof o->messages[0], 0};
    } else if (raw) {
        if (tooling || yyjson_obj_get(root, "messages") ||
            yyjson_obj_get(root, "add_generation_prompt") ||
            yyjson_obj_get(root, "continue_final_message") ||
            !ifn_http_copy_string(o, yyjson_obj_get(root, "prompt"), &o->input.text))
            goto invalid;
        o->input.kind = IFN_INPUT_RAW_TEXT;
    } else if (tooling || imaging) {
        if (counting && (!s->config.count_codec.encode || !s->config.count_codec.decode)) {
            *http = 503;
            *error = "Counting codec unavailable";
            goto invalid;
        }
        if (imaging && !s->config.images) {
            *error = "Image input is disabled";
            goto invalid;
        }
        if (!s->config.tools) {
            *error = "Tool adapter is not configured";
            goto invalid;
        }
        if (o->request.history_policy != IFN_HISTORY_OMIT_REASONING) {
            *error = "Tool turns currently require omitted reasoning history";
            goto invalid;
        }
        o->tool_api = s->config.tools;
        const ifn_tool_codec *codec = counting ? &s->config.count_codec : &s->config.tools_codec;
        ifn_status status;
        if (imaging) {
            o->image_api = s->config.images;
            status = o->image_api->create(codec, o->allocator, tool_body, o->request.output_flags,
                                          s->config.image_tokens, &o->tool, &o->tool_bytes);
        } else
            status = s->config.tools->create(codec, o->allocator, tool_body,
                                             o->request.output_flags, &o->tool, &o->tool_bytes);
        if (status) {
            *http = status == IFN_OUT_OF_MEMORY            ? 503
                    : imaging && status == IFN_LIMIT       ? 413
                    : imaging && status == IFN_UNSUPPORTED ? 415
                                                           : 400;
            *error = "Invalid tools/history (function tools; auto/none; strict=false; matched "
                     "result IDs)";
            goto invalid;
        }
        o->tool_api = s->config.tools;
        o->input = *o->tool_api->input(o->tool);
        o->request.output_kind = IFN_OUTPUT_RAW_TOKENS;
        o->request.required_features |= IFN_INFER_CAP_RAW_TOKEN_IO;
        if (imaging)
            o->request.required_features |= IFN_INFER_CAP_IMAGE_INPUT;
        o->request.max_event_bytes = sizeof(int32_t);
        if (anthropic && !counting && yyjson_get_bool(yyjson_obj_get(root, "stream"))) {
            ifn_tool_turn *turn = NULL;
            size_t owned = 0;
            const ifn_tool_codec *count_codec = &s->config.count_codec;
            if (!s->config.count_tokens || !count_codec->encode || !count_codec->decode) {
                *http = 503;
                *error = "Counting codec unavailable";
                goto invalid;
            }
            status = imaging ? o->image_api->create(count_codec, o->allocator, tool_body,
                                                    o->request.output_flags, s->config.image_tokens,
                                                    &turn, &owned)
                             : o->tool_api->create(count_codec, o->allocator, tool_body,
                                                   o->request.output_flags, &turn, &owned);
            if (!status)
                status = o->tool_api->prepare(turn);
            if (!status)
                status =
                    s->config.count_tokens(s->config.tokenizer_context, o->tool_api->input(turn),
                                           &o->request, &o->counted_tokens);
            if (turn)
                o->tool_api->destroy(turn);
            if (status) {
                *http = status == IFN_OUT_OF_MEMORY ? 503 : 400;
                *error = "Cannot count prompt for stream";
                goto invalid;
            }
        }

    } else {
        if (yyjson_obj_get(root, "tool_choice"))
            goto invalid;
        yyjson_val *messages = yyjson_obj_get(root, "messages");
        size_t count = yyjson_arr_size(messages);
        if (!yyjson_is_arr(messages) || !count || count > IFN_HTTP_MESSAGES)
            goto invalid;
        static const char *const message_keys[] = {"role", "content", "name", NULL};
        for (size_t i = 0; i < count; i++) {
            yyjson_val *m = yyjson_arr_get(messages, i);
            if (!ifn_http_keys(m, message_keys))
                goto invalid;
            ifn_infer_message_v1 *target = &o->messages[i];
            IFN_INFER_INIT(*target);
            v = yyjson_obj_get(m, "role");
            target->role = yyjson_equals_str(v, "system")      ? IFN_ROLE_SYSTEM
                           : yyjson_equals_str(v, "developer") ? IFN_ROLE_DEVELOPER
                           : yyjson_equals_str(v, "user")      ? IFN_ROLE_USER
                           : yyjson_equals_str(v, "assistant") ? IFN_ROLE_ASSISTANT
                                                               : 0;
            if (!target->role ||
                !ifn_http_copy_string(o, yyjson_obj_get(m, "content"), &target->content))
                goto invalid;
            target->content_present = 1;
            v = yyjson_obj_get(m, "name");
            if (v && !ifn_http_copy_string(o, v, &target->name))
                goto invalid;
        }
        o->input.messages = (ifn_infer_array){o->messages, count, sizeof o->messages[0], 0};
    }
    if (counting)
        goto done;
    v = yyjson_obj_get(root, "stream");
    if (v) {
        if (!yyjson_is_bool(v))
            goto invalid;
        *stream = yyjson_get_bool(v);
    }
    v = yyjson_obj_get(root, "stream_options");
    if (v) {
        static const char *const keys[] = {"include_usage", NULL};
        if (!*stream || !ifn_http_keys(v, keys))
            goto invalid;
        yyjson_val *include = yyjson_obj_get(v, "include_usage");
        if (!yyjson_is_bool(include))
            goto invalid;
        *usage = yyjson_get_bool(include);
    }
    v = yyjson_obj_get(root, "n");
    if (v && (!yyjson_is_uint(v) || yyjson_get_uint(v) != 1))
        goto invalid;
    const char *const zero_options[] = {"presence_penalty", "frequency_penalty"};
    for (unsigned i = 0; i < 2; i++) {
        v = yyjson_obj_get(root, zero_options[i]);
        if (v && (!yyjson_is_num(v) || yyjson_get_num(v) != 0))
            goto invalid;
    }
    v = yyjson_obj_get(root, "temperature");
    if (v) {
        double d = yyjson_get_num(v);
        if (!yyjson_is_num(v) || !isfinite(d) || d < 0 || d > (anthropic ? 1 : 2))
            goto invalid;
        if (s->config.serving.policy == IFN_SERVING_THROUGHPUT && d != 0) {
            *error = "Throughput policy requires greedy sampling (temperature=0)";
            goto invalid;
        }
        o->request.temperature = (float)d;
    }
    v = yyjson_obj_get(root, "top_p");
    if (v) {
        double d = yyjson_get_num(v);
        if (!yyjson_is_num(v) || !isfinite(d) || d <= 0 || d > 1)
            goto invalid;
        o->request.top_p = (float)d;
    }
    v = yyjson_obj_get(root, "top_k");
    if (v) {
        if (!yyjson_is_uint(v) || yyjson_get_uint(v) > s->config.max_top_k)
            goto invalid;
        o->request.top_k = (int32_t)yyjson_get_uint(v);
    }
    v = yyjson_obj_get(root, "seed");
    if (v) {
        if (!yyjson_is_uint(v))
            goto invalid;
        o->request.seed = yyjson_get_uint(v);
    }
    yyjson_val *a = yyjson_obj_get(root, "max_tokens"),
               *b = yyjson_obj_get(root, "max_completion_tokens");
    if ((a && (!yyjson_is_uint(a) || !yyjson_get_uint(a))) ||
        (b && (!yyjson_is_uint(b) || !yyjson_get_uint(b))) ||
        (a && b && yyjson_get_uint(a) != yyjson_get_uint(b)))
        goto invalid;
    if (a || b)
        o->request.max_output_tokens = yyjson_get_uint(a ? a : b);
    v = yyjson_obj_get(root, "stop");
    if (v) {
        if (tooling || imaging) {
            *error = "Stop strings are unsupported for tool turns";
            goto invalid;
        }
        size_t stops = yyjson_is_arr(v) ? yyjson_arr_size(v) : 1;
        if (!stops || stops > IFN_HTTP_STOPS)
            goto invalid;
        for (size_t i = 0; i < stops; i++)
            if (!ifn_http_copy_string(o, yyjson_is_arr(v) ? yyjson_arr_get(v, i) : v,
                                      &o->stops[i]) ||
                !o->stops[i].bytes || o->stops[i].bytes > 256)
                goto invalid;
        o->request.stops = (ifn_infer_array){o->stops, stops, sizeof o->stops[0], 0};
    }
    goto done;
invalid:
    ifn_http_owner_free(o, o);
    o = NULL;
done:
    if (doc)
        yyjson_doc_free(doc);
    ifn_http_free(s, conversion);
    ifn_http_free(s, pool);
    return o;
}

/* The input parser validates UTF-8; provider text uses the public valid-UTF-8 contract.
 * Fixed output limits count escaped bytes, so control-character expansion is bounded. */
static bool ifn_http_escape(char *out, size_t capacity, size_t *used, const void *input,
                            size_t bytes) {
    const unsigned char *p = input;
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < bytes; i++) {
        size_t need = p[i] < 32 ? 6 : (p[i] == '"' || p[i] == '\\') ? 2 : 1;
        if (need > capacity - *used)
            return false;
        if (need == 6) {
            memcpy(out + *used, "\\u00", 4);
            out[*used + 4] = hex[p[i] >> 4];
            out[*used + 5] = hex[p[i] & 15];
        } else if (need == 2) {
            out[*used] = '\\';
            out[*used + 1] = (char)p[i];
        } else
            out[*used] = (char)p[i];
        *used += need;
    }
    return true;
}

static bool ifn_http_append(char *out, size_t capacity, size_t *used, const char *text) {
    size_t n = strlen(text);
    if (n > capacity - *used)
        return false;
    memcpy(out + *used, text, n);
    *used += n;
    return true;
}

static ifn_http_job *ifn_http_lookup(ifn_http_server *s, ifn_transport_id id) {
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        ifn_http_job *j = &s->jobs[i];
        if (j->used && j->connection.slot == id.slot && j->connection.generation == id.generation)
            return j;
    }
    return NULL;
}

static void ifn_http_closed(void *context, ifn_transport_id id, int completed) {
    ifn_http_server *s = context;
    ifn_http_job *j = ifn_http_lookup(context, id);
    if (j && !j->closed) {
        j->closed = true;
        if (!completed)
            j->disconnected_ns = ifn_http_now(s);
        j->observation.response_complete = completed != 0;
        ifn_http_increment(completed ? &s->completed_responses : &s->aborted_responses);
    }
}

static void ifn_http_pump(void *);

static void ifn_http_writable(void *context, ifn_transport_id id) {
    (void)id;
    ifn_http_pump(context);
}

static void ifn_http_listening(void *context, uint16_t port) {
    ifn_http_server *s = context;
    if (s->config.listening)
        s->config.listening(s->config.worker_context, port);
}

static void ifn_http_request(void *context, ifn_transport_id id, const ifn_transport_request *req) {
    ifn_http_server *s = context;
    if (ifn_http_equal(req->path, "/health/live")) {
        ifn_http_reply(s, id, 200, "{\"status\":\"live\"}");
        return;
    }
    if (ifn_http_equal(req->path, "/health/ready") || ifn_http_equal(req->path, "/health")) {
        /* A stop that is finishing admitted work says draining; an unusable
         * session says unready. */
        bool ready = !s->closing && ifn_serving_ready(s->core);
        bool draining = !ready && s->closing && !s->unusable && !ifn_serving_failed(s->core);
        ifn_http_reply(s, id, ready ? 200 : 503,
                       ready      ? "{\"status\":\"ready\"}"
                       : draining ? "{\"status\":\"draining\"}"
                                  : "{\"status\":\"unready\"}");
        return;
    }
    bool messages = ifn_http_equal(req->path, "/v1/messages");
    bool messages_count = ifn_http_equal(req->path, "/v1/messages/count_tokens");
    bool anthropic = messages || messages_count;
    ifn_http_observation observation = {0};
    if (messages || ifn_http_equal(req->path, "/v1/chat/completions")) {
        if (s->chat_requests == UINT64_MAX) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                            "Request identity space exhausted");
            return;
        }
        ifn_http_increment(&s->chat_requests);
        snprintf(observation.request_id, sizeof observation.request_id, "req-%s-%" PRIu64,
                 s->request_namespace, s->chat_requests);
        memcpy(observation.build_id, s->build_id, sizeof observation.build_id);
        memcpy(observation.model_id, s->model_id, sizeof observation.model_id);
    }
    char bearer[7 + 256];
    ifn_infer_bytes authorization = req->authorization;
    if (anthropic && s->config.network->minor >= 1) {
        if (!ifn_http_equal(req->api_version, "2023-06-01") &&
            !ifn_http_equal(req->api_version, "2026-10-21")) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 400,
                            "Use anthropic-version: 2023-06-01 or 2026-10-21");
            return;
        }
        if (req->api_key.bytes) {
            if (authorization.bytes || req->api_key.bytes > sizeof bearer - 7) {
                ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 401,
                                "Supply one valid credential");
                return;
            }
            memcpy(bearer, "Bearer ", 7);
            memcpy(bearer + 7, req->api_key.data, (size_t)req->api_key.bytes);
            authorization = (ifn_infer_bytes){bearer, 7 + req->api_key.bytes};
        }
    }
    if (s->config.serving.prefix_cache && !authorization.bytes) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 401,
                        "Credentials required for prefix reuse");
        return;
    }
    char principal[64] = "loopback";
    size_t principal_bytes = 8;
    if (s->config.authorize) {
        principal_bytes = 0;
        if (!s->config.authorize(s->config.authorization_context, authorization, principal,
                                 sizeof principal, &principal_bytes) ||
            !principal_bytes || principal_bytes > sizeof principal) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 401, "Unauthorized");
            return;
        }
    } else if (authorization.bytes) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 401,
                        "Authentication is not configured");
        return;
    }
    if (ifn_http_equal(req->path, "/metrics")) {
        ifn_http_metrics_reply(s, id);
        return;
    }
    if (ifn_http_equal(req->path, "/v1/models")) {
        char body[384];
        snprintf(body, sizeof body,
                 "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":"
                 "\"artalis\"}]}",
                 s->alias);
        ifn_http_reply(s, id, 200, body);
        return;
    }
    if (s->closing) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                        s->unusable ? "Worker not ready" : "Server draining");
        return;
    }
    if (req->content_type.bytes < 16 || memcmp(req->content_type.data, "application/json", 16) ||
        (req->content_type.bytes > 16 && ((const char *)req->content_type.data)[16] != ';')) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 415,
                        "Use application/json");
        return;
    }
    if (messages_count || ifn_http_equal(req->path, "/tokenize")) {
        if (!s->config.count_tokens || !s->config.context_tokens) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                            "Tokenizer unavailable");
            return;
        }
        bool stream, usage;
        const char *error;
        unsigned code;
        ifn_http_owner *owner =
            ifn_http_parse(s, req, true, anthropic, &stream, &usage, &error, &code);
        if (!owner) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic, code, error);
            return;
        }
        uint64_t count = 0;
        ifn_status status = IFN_OK;
        if (owner->tool) {
            status = owner->tool_api->prepare(owner->tool);
            if (!status)
                owner->input = *owner->tool_api->input(owner->tool);
        }
        if (!status)
            status = s->config.count_tokens(s->config.tokenizer_context, &owner->input,
                                            &owner->request, &count);
        ifn_http_owner_free(NULL, owner);
        if (status) {
            ifn_http_reject(s, id, &observation, req->started_ns, anthropic,
                            status == IFN_OUT_OF_MEMORY ? 503 : 400, "Cannot count prompt");
            return;
        }
        char body[160];
        snprintf(body, sizeof body, "{\"count\":%" PRIu64 ",\"max_model_len\":%" PRIu64 "}", count,
                 s->config.context_tokens);
        if (messages_count)
            snprintf(body, sizeof body, "{\"input_tokens\":%" PRIu64 "}", count);
        ifn_http_reply(s, id, 200, body);
        return;
    }
    ifn_http_job *job = NULL;
    for (uint32_t i = 0; i < s->config.serving.retained; i++)
        if (!s->jobs[i].used) {
            job = &s->jobs[i];
            break;
        }
    if (!job) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                        "Retained response limit reached");
        return;
    }
    uint64_t arrival = req->started_ns;
    if (!arrival || arrival > ifn_http_now(s) || s->config.deadline_ns > UINT64_MAX - arrival ||
        ifn_http_now(s) >= arrival + s->config.deadline_ns) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 504,
                        "Request deadline expired");
        return;
    }
    bool stream, usage;
    const char *error;
    unsigned code;
    ifn_http_owner *owner =
        ifn_http_parse(s, req, false, anthropic, &stream, &usage, &error, &code);
    if (!owner) {
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, code, error);
        return;
    }
    uint64_t input_tokens = owner->counted_tokens;
    if (messages && stream && !owner->tool &&
        (!s->config.count_tokens ||
         s->config.count_tokens(s->config.tokenizer_context, &owner->input, &owner->request,
                                &input_tokens) != IFN_OK)) {
        ifn_http_owner_free(owner, owner);
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                        "Cannot count prompt for stream");
        return;
    }
    size_t memory = IFN_HTTP_FRAME + (stream ? 0 : 3 * s->config.answer_bytes + 1024);
    char *buffer = ifn_http_alloc(s, memory);
    if (!buffer) {
        ifn_http_owner_free(owner, owner);
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic, 503,
                        "Response budget unavailable");
        return;
    }
    memset(job, 0, sizeof *job);
    job->used = true;
    job->observation = observation;
    job->arrival_ns = arrival;
    job->tool = owner->tool;
    job->image = owner->image_api != NULL;
    job->streaming = stream;
    job->anthropic = anthropic;
    job->input_tokens = input_tokens;
    job->usage = usage;
    job->connection = id;
    job->memory = job->frame = buffer;
    job->content = buffer + IFN_HTTP_FRAME;
    job->reasoning = job->content + (stream ? 0 : s->config.answer_bytes);
    job->answer = job->reasoning + (stream ? 0 : s->config.answer_bytes);
    job->stamp = ifn_http_now(s);
    time_t created = time(NULL);
    job->created = created < 0 ? 0 : (uint64_t)created;
    ifn_serving_envelope envelope = {&owner->input,
                                     &owner->request,
                                     owner,
                                     ifn_http_owner_free,
                                     sizeof *owner + owner->capacity + owner->tool_bytes,
                                     {principal, principal_bytes},
                                     req->started_ns + s->config.deadline_ns,
                                     owner->tool ? ifn_http_prepare_tools : NULL};
    ifn_serving_status status = ifn_serving_submit(s->core, &envelope, &job->job);
    if (status != IFN_SERVING_OK) {
        job->used = false;
        ifn_http_free(s, buffer);
        ifn_http_owner_free(owner, owner);
        ifn_http_reject(s, id, &observation, req->started_ns, anthropic,
                        ifn_http_now(s) >= envelope.deadline_ns ? 504
                        : status == IFN_SERVING_PRINCIPAL_FULL  ? 429
                                                                : 503,
                        "Admission limit or worker unavailable");
        return;
    }
    /* Validated namespace <= 32 bytes, uint64 generation <= 20 decimal digits:
     * at most 62 bytes plus NUL. Keep one ID for all response forms and frames. */
    (void)snprintf(job->completion_id, sizeof job->completion_id, "%s-%s-%" PRIu64,
                   anthropic ? "msg" : "chatcmpl", s->request_namespace, job->job.generation);
    job->observation.event = IFN_HTTP_ADMITTED;
    job->observation.outcome = IFN_HTTP_PENDING;
    uint64_t accepted = ifn_http_now(s);
    job->observation.elapsed_valid = accepted >= arrival;
    job->observation.elapsed_ns = accepted >= arrival ? accepted - arrival : 0;
    ifn_http_observe(s, &job->observation);
    ifn_http_pump(s);
}

static bool ifn_http_headers(ifn_http_server *s, ifn_http_job *j) {
    if (j->begun)
        return true;
    /* A failed begin may already have committed a wire prefix. Never try a
     * second response on this connection, regardless of the backend. */
    j->begun = true;
    j->observation.http_status = 200;
    const ifn_transport_header headers[] = {
        {"Cache-Control", "no-store"},
        {j->anthropic ? "request-id" : "X-Request-ID", j->observation.request_id},
        {"X-Inkleberry-Execution-Profile", s->config.serving.execution_profile},
        {"X-Accel-Buffering", "no"}};
    ifn_transport_header selected[4];
    size_t count = 0;
    selected[count++] = headers[0];
    selected[count++] = headers[1];
    if (s->config.serving.policy == IFN_SERVING_THROUGHPUT)
        selected[count++] = headers[2];
    if (j->streaming)
        selected[count++] = headers[3];
    return s->config.network->begin(s->transport, j->connection, 200,
                                    j->streaming ? "text/event-stream" : "application/json",
                                    selected, count) == IFN_TRANSPORT_OK;
}

static bool ifn_http_anthropic_start(ifn_http_server *s, ifn_http_job *j, size_t *used) {
    if (j->role_sent)
        return true;
    int n = snprintf(j->frame, IFN_HTTP_FRAME,
                     "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{"
                     "\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\","
                     "\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                     "\"usage\":{\"input_tokens\":%" PRIu64 ",\"output_tokens\":0}}}\n\n",
                     j->completion_id, s->alias, j->input_tokens);
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME)
        return false;
    *used = (size_t)n;
    j->role_sent = true;
    return true;
}

static bool ifn_http_anthropic_close_block(ifn_http_job *j, size_t *used) {
    if (!j->block_open)
        return true;
    int n = snprintf(j->frame + *used, IFN_HTTP_FRAME - *used,
                     "event: content_block_stop\ndata: {\"type\":\"content_block_stop\","
                     "\"index\":%u}\n\n",
                     j->block_index);
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME - *used)
        return false;
    *used += (size_t)n;
    j->block_open = false;
    ++j->block_index;
    return true;
}

static bool ifn_http_anthropic_block(ifn_http_job *j, size_t *used, yyjson_val *id,
                                     yyjson_val *name) {
    if (!ifn_http_anthropic_close_block(j, used))
        return false;
    int n = snprintf(j->frame + *used, IFN_HTTP_FRAME - *used,
                     "event: content_block_start\ndata: {\"type\":\"content_block_start\","
                     "\"index\":%u,\"content_block\":{",
                     j->block_index);
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME - *used)
        return false;
    *used += (size_t)n;
    if (id) {
        if (!yyjson_is_str(id) || !yyjson_is_str(name) ||
            !ifn_http_append(j->frame, IFN_HTTP_FRAME, used, "\"type\":\"tool_use\",\"id\":\"") ||
            !ifn_http_escape(j->frame, IFN_HTTP_FRAME, used, yyjson_get_str(id),
                             yyjson_get_len(id)) ||
            !ifn_http_append(j->frame, IFN_HTTP_FRAME, used, "\",\"name\":\"") ||
            !ifn_http_escape(j->frame, IFN_HTTP_FRAME, used, yyjson_get_str(name),
                             yyjson_get_len(name)) ||
            !ifn_http_append(j->frame, IFN_HTTP_FRAME, used, "\",\"input\":{}}}\n\n"))
            return false;
    } else if (!ifn_http_append(j->frame, IFN_HTTP_FRAME, used,
                                "\"type\":\"text\",\"text\":\"\"}}\n\n"))
        return false;
    j->block_open = true;
    j->tool_block = id != NULL;
    return true;
}

static bool ifn_http_anthropic_delta(ifn_http_job *j, size_t used, const char *type,
                                     const char *key, const char *value, size_t bytes) {
    int n = snprintf(j->frame + used, IFN_HTTP_FRAME - used,
                     "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                     "\"index\":%u,\"delta\":{\"type\":\"%s\",\"%s\":\"",
                     j->block_index, type, key);
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME - used)
        return false;
    used += (size_t)n;
    if (!ifn_http_escape(j->frame, IFN_HTTP_FRAME, &used, value, bytes) ||
        !ifn_http_append(j->frame, IFN_HTTP_FRAME, &used, "\"}}\n\n"))
        return false;
    j->frame_bytes = used;
    return true;
}

static bool ifn_http_anthropic_chunk(ifn_http_server *s, ifn_http_job *j, const char *text,
                                     size_t bytes) {
    size_t used = 0;
    return ifn_http_anthropic_start(s, j, &used) &&
           ((j->block_open && !j->tool_block) || ifn_http_anthropic_block(j, &used, NULL, NULL)) &&
           ifn_http_anthropic_delta(j, used, "text_delta", "text", text, bytes);
}

static bool ifn_http_anthropic_tool_chunk(ifn_http_server *s, ifn_http_job *j,
                                          ifn_infer_bytes delta) {
    /* The existing adapter emits bounded, already validated fragments. Parse into
     * stack storage so an SSE fragment does not allocate per generated token. */
    union {
        max_align_t alignment;
        unsigned char bytes[32768];
    } scratch;

    yyjson_alc allocator;
    yyjson_alc_pool_init(&allocator, scratch.bytes, sizeof scratch.bytes);
    yyjson_doc *doc =
        yyjson_read_opts((char *)delta.data, (size_t)delta.bytes, 0, &allocator, NULL);
    if (!doc)
        return false;
    yyjson_val *root = yyjson_doc_get_root(doc), *content = yyjson_obj_get(root, "content");
    if (yyjson_is_str(content))
        return ifn_http_anthropic_chunk(s, j, yyjson_get_str(content), yyjson_get_len(content));
    yyjson_val *calls = yyjson_obj_get(root, "tool_calls");
    yyjson_val *call = yyjson_arr_get(calls, 0), *id = yyjson_obj_get(call, "id");
    yyjson_val *fn = yyjson_obj_get(call, "function"), *args = yyjson_obj_get(fn, "arguments");
    size_t used = 0;
    return yyjson_arr_size(calls) == 1 && yyjson_is_str(args) &&
           ifn_http_anthropic_start(s, j, &used) &&
           (id ? ifn_http_anthropic_block(j, &used, id, yyjson_obj_get(fn, "name"))
               : j->block_open && j->tool_block) &&
           ifn_http_anthropic_delta(j, used, "input_json_delta", "partial_json",
                                    yyjson_get_str(args), yyjson_get_len(args));
}

static bool ifn_http_anthropic_content(ifn_http_server *s, ifn_http_job *j, size_t cap,
                                       size_t *used) {
    if (!j->tool) {
        if (!j->content_bytes)
            return true;
        if (!ifn_http_append(j->answer, cap, used, "{\"type\":\"text\",\"text\":\"") ||
            j->content_bytes > cap - *used)
            return false;
        memcpy(j->answer + *used, j->content, j->content_bytes);
        *used += j->content_bytes;
        return ifn_http_append(j->answer, cap, used, "\"}");
    }
    ifn_infer_bytes message;
    if (s->config.tools->message(j->tool, j->job.generation, &message) || message.bytes > cap)
        return false;
    size_t bytes = yyjson_read_max_memory_usage((size_t)message.bytes, 0);
    void *pool = bytes ? ifn_http_alloc(s, bytes) : NULL;
    if (!pool)
        return false;
    yyjson_alc allocator;
    yyjson_alc_pool_init(&allocator, pool, bytes);
    yyjson_doc *doc =
        yyjson_read_opts((char *)message.data, (size_t)message.bytes, 0, &allocator, NULL);
    yyjson_val *root = doc ? yyjson_doc_get_root(doc) : NULL,
               *text = yyjson_obj_get(root, "content"), *calls = yyjson_obj_get(root, "tool_calls");
    bool ok = yyjson_is_str(text);
    bool have_text = yyjson_get_len(text) != 0;
    if (ok && have_text)
        ok = ifn_http_append(j->answer, cap, used, "{\"type\":\"text\",\"text\":\"") &&
             ifn_http_escape(j->answer, cap, used, yyjson_get_str(text), yyjson_get_len(text)) &&
             ifn_http_append(j->answer, cap, used, "\"}");
    for (size_t i = 0; ok && i < yyjson_arr_size(calls); ++i) {
        yyjson_val *call = yyjson_arr_get(calls, i), *fn = yyjson_obj_get(call, "function");
        yyjson_val *id = yyjson_obj_get(call, "id"), *name = yyjson_obj_get(fn, "name"),
                   *args = yyjson_obj_get(fn, "arguments");
        ok = yyjson_is_str(id) && yyjson_is_str(name) && yyjson_is_str(args) &&
             (!(i || have_text) || ifn_http_append(j->answer, cap, used, ",")) &&
             ifn_http_append(j->answer, cap, used, "{\"type\":\"tool_use\",\"id\":\"") &&
             ifn_http_escape(j->answer, cap, used, yyjson_get_str(id), yyjson_get_len(id)) &&
             ifn_http_append(j->answer, cap, used, "\",\"name\":\"") &&
             ifn_http_escape(j->answer, cap, used, yyjson_get_str(name), yyjson_get_len(name)) &&
             ifn_http_append(j->answer, cap, used, "\",\"input\":") &&
             yyjson_get_len(args) < cap - *used;
        if (ok) {
            /* The tool adapter validates each invocation as a complete JSON object
             * before publishing its arguments. The same bytes back the SSE delta. */
            memcpy(j->answer + *used, yyjson_get_str(args), yyjson_get_len(args));
            *used += yyjson_get_len(args);
            ok = ifn_http_append(j->answer, cap, used, "}");
        }
    }
    ifn_http_free(s, pool);
    return ok;
}

static bool ifn_http_anthropic_final(ifn_http_server *s, ifn_http_job *j,
                                     const ifn_serving_result *r) {
    const char *reason = j->tool && s->config.tools->calls(j->tool)       ? "tool_use"
                         : r->native_finish == IFN_FINISH_OUTPUT_LIMIT_V1 ? "max_tokens"
                                                                          : "end_turn";
    if (j->streaming) {
        size_t used = 0;
        if (!ifn_http_anthropic_start(s, j, &used) || !ifn_http_anthropic_close_block(j, &used))
            return false;
        int n = snprintf(j->frame + used, IFN_HTTP_FRAME - used,
                         "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{"
                         "\"stop_reason\":\"%s\",\"stop_sequence\":null},"
                         "\"usage\":{\"output_tokens\":%" PRIu64 "}}\n\n"
                         "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                         reason, r->generated_tokens);
        if (n < 0 || (size_t)n >= IFN_HTTP_FRAME - used)
            return false;
        j->frame_bytes = used + (size_t)n;
        return true;
    }
    size_t cap = s->config.answer_bytes + 1024;
    int n = snprintf(j->answer, cap,
                     "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\","
                     "\"content\":[",
                     j->completion_id, s->alias);
    if (n < 0 || (size_t)n >= cap)
        return false;
    size_t used = (size_t)n;
    if (!ifn_http_anthropic_content(s, j, cap, &used))
        return false;
    n = snprintf(j->answer + used, cap - used,
                 "],\"stop_reason\":\"%s\",\"stop_sequence\":null,\"usage\":{"
                 "\"input_tokens\":%" PRIu64 ",\"output_tokens\":%" PRIu64 "}}",
                 reason, r->input_tokens, r->generated_tokens);
    if (n < 0 || (size_t)n >= cap - used)
        return false;
    j->answer_bytes = used + (size_t)n;
    j->collected = true;
    return true;
}

static bool ifn_http_chunk(ifn_http_server *s, ifn_http_job *j, uint32_t kind, const char *text,
                           size_t bytes) {
    if (j->anthropic)
        return ifn_http_anthropic_chunk(s, j, text, bytes);
    size_t used = 0;
    int n = snprintf(j->frame, IFN_HTTP_FRAME,
                     "data: {\"id\":\"%s"
                     "\",\"object\":\"chat.completion.chunk\",\"created\":%" PRIu64
                     ",\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{%s\"%s\":\"",
                     j->completion_id, j->created, s->alias,
                     j->role_sent ? "" : "\"role\":\"assistant\",",
                     kind == IFN_EVENT_REASONING ? "reasoning_content" : "content");
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME)
        return false;
    used = (size_t)n;
    if (!ifn_http_escape(j->frame, IFN_HTTP_FRAME, &used, text, bytes) ||
        !ifn_http_append(j->frame, IFN_HTTP_FRAME, &used, "\"},\"finish_reason\":null}]}\n\n"))
        return false;
    j->frame_bytes = used;
    j->role_sent = true;
    return true;
}

static bool ifn_http_tool_chunk(ifn_http_server *s, ifn_http_job *j, ifn_infer_bytes delta) {
    if (j->anthropic)
        return ifn_http_anthropic_tool_chunk(s, j, delta);
    int n = snprintf(
        j->frame, IFN_HTTP_FRAME,
        "data: {\"id\":\"%s"
        "\",\"object\":\"chat.completion.chunk\","
        "\"created\":%" PRIu64 ",\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{%s",
        j->completion_id, j->created, s->alias, j->role_sent ? "" : "\"role\":\"assistant\",");
    if (n < 0 || (size_t)n >= IFN_HTTP_FRAME || delta.bytes < 2)
        return false;
    size_t used = (size_t)n;
    if (delta.bytes - 1 > IFN_HTTP_FRAME - used)
        return false;
    memcpy(j->frame + used, (const char *)delta.data + 1, (size_t)delta.bytes - 1);
    used += (size_t)delta.bytes - 1;
    if (!ifn_http_append(j->frame, IFN_HTTP_FRAME, &used, ",\"finish_reason\":null}]}\n\n"))
        return false;
    j->frame_bytes = used;
    j->role_sent = true;
    return true;
}

static bool ifn_http_final(ifn_http_server *s, ifn_http_job *j, const ifn_serving_result *r) {
    if (r->generated_tokens > UINT64_MAX - r->input_tokens)
        return false;
    if (r->native_finish == IFN_FINISH_OUTPUT_LIMIT_V1)
        ifn_http_increment(&s->output_limits);
    if (j->anthropic)
        return ifn_http_anthropic_final(s, j, r);
    const char *finish = j->tool && s->config.tools->calls(j->tool)       ? "tool_calls"
                         : r->native_finish == IFN_FINISH_OUTPUT_LIMIT_V1 ? "length"
                                                                          : "stop";
    if (j->streaming) {
        int n = snprintf(j->frame, IFN_HTTP_FRAME,
                         "data: {\"id\":\"%s"
                         "\",\"object\":\"chat.completion.chunk\",\"created\":%" PRIu64
                         ",\"model\":\"%s\",\"choices\":[{"
                         "\"index\":0,\"delta\":{%s},\"finish_reason\":\"%s\"}]}\n\n",
                         j->completion_id, j->created, s->alias,
                         j->role_sent ? "" : "\"role\":\"assistant\"", finish);
        if (n < 0 || (size_t)n >= IFN_HTTP_FRAME)
            return false;
        j->frame_bytes = (size_t)n;
        if (j->usage) {
            n = snprintf(j->frame + j->frame_bytes, IFN_HTTP_FRAME - j->frame_bytes,
                         "data: {\"id\":\"%s"
                         "\",\"object\":\"chat.completion.chunk\",\"created\":%" PRIu64
                         ",\"model\":\"%s\",\"choices\":[],"
                         "\"usage\":{\"prompt_tokens\":%" PRIu64 ",\"completion_tokens\":%" PRIu64
                         ",\"total_tokens\":%" PRIu64 "}}\n\n",
                         j->completion_id, j->created, s->alias, r->input_tokens,
                         r->generated_tokens, r->input_tokens + r->generated_tokens);
            if (n < 0 || (size_t)n >= IFN_HTTP_FRAME - j->frame_bytes)
                return false;
            j->frame_bytes += (size_t)n;
        }
        return ifn_http_append(j->frame, IFN_HTTP_FRAME, &j->frame_bytes, "data: [DONE]\n\n");
    }
    if (j->tool) {
        ifn_infer_bytes message;
        if (s->config.tools->message(j->tool, j->job.generation, &message))
            return false;
        size_t cap = s->config.answer_bytes + 1024;
        int n = snprintf(j->answer, cap,
                         "{\"id\":\"%s"
                         "\",\"object\":\"chat.completion\",\"created\":%" PRIu64
                         ",\"model\":\"%s\",\"choices\":[{\"index\":0,\"message\":",
                         j->completion_id, j->created, s->alias);
        if (n < 0 || (size_t)n >= cap || message.bytes > cap - (size_t)n)
            return false;
        size_t used = (size_t)n;
        memcpy(j->answer + used, message.data, (size_t)message.bytes);
        used += (size_t)message.bytes;
        n = snprintf(j->answer + used, cap - used,
                     ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%" PRIu64
                     ",\"completion_tokens\":%" PRIu64 ",\"total_tokens\":%" PRIu64 "}}",
                     finish, r->input_tokens, r->generated_tokens,
                     r->input_tokens + r->generated_tokens);
        if (n < 0 || (size_t)n >= cap - used)
            return false;
        j->answer_bytes = used + (size_t)n;
        j->offset = 0;
        j->collected = true;
        return true;
    }
    size_t cap = s->config.answer_bytes + 1024, used = 0;
    int n = snprintf(j->answer, cap,
                     "{\"id\":\"%s"
                     "\",\"object\":\"chat.completion\",\"created\":%" PRIu64
                     ",\"model\":\"%s\",\"choices\":[{\"index\":0,"
                     "\"message\":{\"role\":\"assistant\",\"content\":\"",
                     j->completion_id, j->created, s->alias);
    if (n < 0 || (size_t)n >= cap)
        return false;
    used = (size_t)n;
    if (j->content_bytes > cap - used)
        return false;
    memcpy(j->answer + used, j->content, j->content_bytes);
    used += j->content_bytes;
    if (!ifn_http_append(j->answer, cap, &used, "\",\"reasoning_content\":\""))
        return false;
    if (j->reasoning_bytes > cap - used)
        return false;
    memcpy(j->answer + used, j->reasoning, j->reasoning_bytes);
    used += j->reasoning_bytes;
    n = snprintf(j->answer + used, cap - used,
                 "\"},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%" PRIu64
                 ",\"completion_tokens\":%" PRIu64 ",\"total_tokens\":%" PRIu64 "}}",
                 finish, r->input_tokens, r->generated_tokens,
                 r->input_tokens + r->generated_tokens);
    if (n < 0 || (size_t)n >= cap - used)
        return false;
    j->answer_bytes = used + (size_t)n;
    j->collected = true;
    return true;
}

static void ifn_http_fail(ifn_http_server *s, ifn_http_job *j, unsigned status, uint32_t code,
                          const char *message) {
    /* A response fails once: later stall ticks while the close is deferred must
     * neither abort again, cancel again nor rewrite the first cause. An error
     * reply that then stalls is still aborted, once. */
    if (j->failed) {
        if (!j->closed && !j->aborted) {
            j->aborted = true;
            (void)s->config.network->abort_response(s->transport, j->connection);
        }
        return;
    }
    j->failed = true;
    if (code == IFN_HTTP_ERROR_CONTEXT_LIMIT && j->observation.error_code != code)
        ifn_http_increment(&s->context_limits);
    j->observation.error_code = code;
    if (!j->closed) {
        if (j->begun) {
            j->aborted = true;
            (void)s->config.network->abort_response(s->transport, j->connection);
        } else
            ifn_http_error(s, j->connection, status, message);
    }
    j->begun = true;
    j->terminal = true;
    j->finishing = true;
    if (!j->closed)
        (void)ifn_serving_cancel(s->core, j->job, IFN_SERVING_REASON_BACKPRESSURE, NULL, NULL);
}

/* Constant policy error: safe to embed in JSON/SSE, no generated arguments. */
static void ifn_http_incomplete(ifn_http_server *s, ifn_http_job *j) {
    static const char body[] =
        "{\"error\":{\"message\":\"Output token limit reached before a valid assistant turn "
        "was complete. Increase max_tokens; do not execute tool calls from this turn.\","
        "\"type\":\"invalid_request_error\",\"code\":\"incomplete_generation\",\"param\":\"max_"
        "tokens\"}}";
    ifn_http_increment(&s->output_limits);
    ifn_http_increment(&s->incomplete_generations);
    j->observation.error_code = IFN_HTTP_ERROR_INCOMPLETE_GENERATION;
    if (j->anthropic) {
        const char message[] =
            "Output token limit reached before a valid assistant turn was complete";
        if (!j->begun) {
            ifn_http_error(s, j->connection, 422, message);
            j->begun = j->terminal = j->finishing = true;
        } else {
            int n = snprintf(j->frame, IFN_HTTP_FRAME,
                             "event: error\ndata: {\"type\":\"error\",\"error\":{"
                             "\"type\":\"invalid_request_error\",\"message\":\"%s\"}}\n\n",
                             message);
            if (n < 0 || (size_t)n >= IFN_HTTP_FRAME) {
                ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                              "Cannot format output-limit error");
                return;
            }
            j->frame_bytes = (size_t)n;
            j->terminal = true;
        }
        return;
    }
    if (!j->begun) {
        for (unsigned i = 0; i < sizeof ifn_http_error_codes / sizeof *ifn_http_error_codes; i++)
            if (ifn_http_error_codes[i] == 422)
                ifn_http_increment(&s->errors[i]);
        ifn_http_reply(s, j->connection, 422, body);
        j->begun = j->terminal = j->finishing = true;
    } else {
        /* Headers cannot be changed. SDK stream readers recognize error frames;
         * no successful finish_reason or [DONE] follows this response. */
        int bytes = snprintf(j->frame, IFN_HTTP_FRAME, "data: %s\n\n", body);
        if (bytes < 0 || (size_t)bytes >= IFN_HTTP_FRAME) {
            ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                          "Cannot format output-limit error");
            return;
        }
        j->frame_bytes = (size_t)bytes;
        j->terminal = true;
    }
}

static bool ifn_http_stalled(ifn_http_server *s, ifn_http_job *j, uint64_t now) {
    size_t pending = j->begun ? s->config.network->pending(s->transport, j->connection) : 0;
    uint64_t progress = j->begun ? s->config.network->progress(s->transport, j->connection) : 0;
    bool waiting = pending || j->frame_bytes;
    if (progress > j->progress || (waiting && !j->armed))
        j->stamp = now;
    j->progress = progress;
    j->armed = waiting;
    return waiting && now - j->stamp >= s->config.stall_ns;
}

static void ifn_http_pump(void *context) {
    ifn_http_server *s = context;
    if (s->pumping)
        return;
    s->pumping = true;
    const ifn_transport_api_v1 *n = s->config.network;
    uint64_t now = ifn_http_now(s);
    unsigned stops = atomic_load(&s->stop);
    if (stops && !s->closing) {
        s->closing = true;
        s->shutdown_at = now;
    }
    /* An unusable session never dispatches again: stop admitting, let the core
     * fail what it holds, and leave the loop so the process is replaced. */
    if (!s->unusable && ifn_serving_failed(s->core)) {
        s->unusable = true;
        if (!s->closing) {
            s->closing = true;
            s->shutdown_at = now;
        }
    }
    if (s->closing && !s->cancelling &&
        (s->unusable || stops > 1 || now - s->shutdown_at >= s->config.shutdown_ns)) {
        s->cancelling = true;
        s->cancel_at = now;
        if (!s->unusable)
            ifn_serving_shutdown(s->core); /* a failed core cancels its jobs itself */
    }
    ifn_serving_poll(s->core);
    for (uint32_t index = 0; index < s->config.serving.retained; index++) {
        ifn_http_job *j = &s->jobs[index];
        if (!j->used)
            continue;
        if (j->closed && !j->retired) {
            (void)ifn_serving_retire(s->core, j->job);
            j->retired = true;
        }
        if (j->retired) {
            ifn_serving_result r;
            if (ifn_serving_result_get(s->core, j->job, &r) == IFN_SERVING_STALE) {
                ifn_http_finished(s, j);
                ifn_http_free(s, j->memory);
                j->used = false;
            }
            continue;
        }
        ifn_serving_result result;
        bool ready = ifn_serving_result_get(s->core, j->job, &result) == IFN_SERVING_OK;
        if (!j->finishing && ready &&
            (result.reason || result.native_status != IFN_OK || result.close_status)) {
            bool context_limit = result.reason == IFN_SERVING_REASON_REJECTED &&
                                 result.native_status == IFN_INFER_CONTEXT_LIMIT;
            bool image_invalid = j->image && result.native_status == IFN_INVALID_ARGUMENT;
            bool image_memory = j->image && result.native_status == IFN_OUT_OF_MEMORY;
            bool image_limit = j->image && result.native_status == IFN_LIMIT;
            ifn_http_fail(
                s, j,
                image_invalid                                  ? 400
                : image_memory                                 ? 503
                : image_limit                                  ? 413
                : result.reason == IFN_SERVING_REASON_DEADLINE ? 504
                : result.reason == IFN_SERVING_REASON_REJECTED ? 400
                                                               : 503,
                image_invalid                                  ? IFN_HTTP_ERROR_INVALID_REQUEST
                : context_limit                                ? IFN_HTTP_ERROR_CONTEXT_LIMIT
                : result.reason == IFN_SERVING_REASON_DEADLINE ? IFN_HTTP_ERROR_DEADLINE
                : result.reason == IFN_SERVING_REASON_REJECTED ? IFN_HTTP_ERROR_INVALID_REQUEST
                                                               : IFN_HTTP_ERROR_BACKEND,
                context_limit ? "Prompt plus requested output exceeds the session context. "
                                "Reduce messages or max_tokens; do not retry unchanged."
                              : "Generation failed or expired");
            continue;
        }
        if (ifn_http_stalled(s, j, now)) {
            ifn_http_fail(s, j, 504, IFN_HTTP_ERROR_DEADLINE, "Output stalled");
            continue;
        }
        if (j->finishing)
            continue;
        /* Bounded work per loop turn, independent of the number of queued tokens. */
        for (unsigned batch = 0; batch < 16 && !j->closed && !j->finishing; batch++) {
            if (j->frame_bytes) {
                if (!ifn_http_headers(s, j)) {
                    ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_TRANSPORT, "Cannot start response");
                    break;
                }
                ifn_transport_status status =
                    n->write(s->transport, j->connection, j->frame, j->frame_bytes);
                if (status == IFN_TRANSPORT_BLOCKED)
                    break;
                if (status != IFN_TRANSPORT_OK) {
                    ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_TRANSPORT, "Transport write failed");
                    break;
                }
                if (!j->observation.first_response) {
                    j->observation.first_response = 1;
                    uint64_t sent = ifn_http_now(s);
                    j->observation.first_response_ns =
                        sent >= j->arrival_ns ? sent - j->arrival_ns : 0;
                }
                j->frame_bytes = 0;
                if (j->terminal) {
                    if (n->finish(s->transport, j->connection) != IFN_TRANSPORT_OK)
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_TRANSPORT,
                                      "Cannot finish response");
                    else
                        j->finishing = true;
                    break;
                }
            }
            if (j->collected) {
                size_t bytes = j->answer_bytes - j->offset;
                if (bytes > IFN_HTTP_FRAME)
                    bytes = IFN_HTTP_FRAME;
                memcpy(j->frame, j->answer + j->offset, bytes);
                j->offset += bytes;
                j->frame_bytes = bytes;
                if (j->offset == j->answer_bytes)
                    j->terminal = true;
                continue;
            }
            if (j->tool) {
                ifn_infer_bytes delta;
                if (s->config.tools->next(j->tool, j->job.generation, &delta)) {
                    ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT, "Invalid tool delta");
                    break;
                }
                if (delta.bytes) {
                    if (j->streaming && !ifn_http_tool_chunk(s, j, delta)) {
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                                      "Tool frame budget exceeded");
                        break;
                    }
                    continue;
                }
            }
            char text[4096];
            size_t bytes;
            uint32_t kind;
            uint64_t sequence;
            ifn_serving_status got =
                ifn_serving_read(s->core, j->job, text, sizeof text, &bytes, &kind, &sequence);
            (void)sequence;
            if (got == IFN_SERVING_OK) {
                if (j->tool) {
                    int32_t token;
                    if (kind != IFN_EVENT_TOKENS || bytes != sizeof token) {
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT,
                                      "Invalid raw-token event");
                        break;
                    }
                    memcpy(&token, text, sizeof token);
                    if (s->config.tools->push(j->tool, token)) {
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT,
                                      "Invalid generated tool turn");
                        break;
                    }
                    continue;
                }
                if (j->anthropic && kind == IFN_EVENT_REASONING)
                    continue;
                if (kind == IFN_EVENT_REASONING &&
                    !(s->config.request_defaults.output_flags & IFN_INFER_OUTPUT_REASONING)) {
                    ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT,
                                  "Unexpected reasoning output");
                    break;
                }
                if (j->streaming) {
                    if (!ifn_http_chunk(s, j, kind, text, bytes)) {
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                                      "Frame budget exceeded");
                        break;
                    }
                } else {
                    char *out = kind == IFN_EVENT_REASONING ? j->reasoning : j->content;
                    size_t *used =
                        kind == IFN_EVENT_REASONING ? &j->reasoning_bytes : &j->content_bytes;
                    size_t previous = *used;
                    if (!ifn_http_escape(out, s->config.answer_bytes, used, text, bytes) ||
                        j->content_bytes + j->reasoning_bytes > s->config.answer_bytes) {
                        *used = previous;
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                                      "Answer budget exceeded");
                        break;
                    }
                }
                continue;
            }
            if (got != IFN_SERVING_EMPTY) {
                ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT, "Invalid output event");
                break;
            }
            if (ready && result.cleanup_complete && !j->terminal) {
                if (j->tool && !j->tool_finished) {
                    ifn_status status = s->config.tools->finish(j->tool, result.native_finish);
                    if (status == IFN_LIMIT && result.native_finish == IFN_FINISH_OUTPUT_LIMIT_V1)
                        ifn_http_incomplete(s, j);
                    else if (status)
                        ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_INVALID_OUTPUT,
                                      "Invalid generated tool turn");
                    else
                        j->tool_finished = true;
                    /* finish may expose final text; drain it before the terminal. */
                    continue;
                }
                if (!ifn_http_final(s, j, &result)) {
                    ifn_http_fail(s, j, 503, IFN_HTTP_ERROR_UNAVAILABLE,
                                  "Response budget exceeded");
                    break;
                }
                if (j->streaming)
                    j->terminal = true;
                continue;
            }
            break;
        }
        if (!j->closed && ifn_http_stalled(s, j, now))
            ifn_http_fail(s, j, 504, IFN_HTTP_ERROR_DEADLINE, "Output stalled");
    }
    (void)ifn_serving_ack(s->core);
    if (!s->cancelling) { /* admitted work still runs while closing */
        ifn_serving_id id;
        if (ifn_serving_dispatch(s->core, &id) == IFN_SERVING_OK)
            s->config.dispatch(s->config.worker_context);
    }
    if (s->closing) {
        bool jobs = false;
        for (uint32_t i = 0; i < s->config.serving.retained; i++)
            jobs |= s->jobs[i].used;
        uint64_t grace = s->config.shutdown_ns < IFN_HTTP_CANCEL_GRACE_NS
                             ? s->config.shutdown_ns
                             : IFN_HTTP_CANCEL_GRACE_NS;
        if (!jobs || (s->cancelling && now - s->cancel_at >= grace)) {
            s->failed = s->failed || jobs || s->unusable;
            n->stop(s->transport);
        }
    }
    if (s->config.pulse)
        s->config.pulse(s->config.worker_context,
                        !s->cancelling && !s->unusable && ifn_serving_ready(s->core));
    s->pumping = false;
}

static bool ifn_http_identity(const char *text, size_t capacity) {
    if (!text)
        return true;
    size_t n = strnlen(text, capacity);
    if (!n || n == capacity)
        return false;
    for (size_t i = 0; i < n; i++)
        if (!((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z') ||
              (text[i] >= '0' && text[i] <= '9') || text[i] == '-' || text[i] == '_' ||
              text[i] == '.'))
            return false;
    return true;
}

ifn_serving_status ifn_http_create(const ifn_http_config *c, ifn_http_server **out) {
    if (out)
        *out = NULL;
    if (!out || !c ||
        (c->struct_size != sizeof *c && c->struct_size != offsetof(ifn_http_config, max_top_k)))
        return IFN_SERVING_INVALID;
    /* Copy only the caller's declared extent before reading appended policy. */
    ifn_http_config normalized = {0};
    memcpy(&normalized, c, c->struct_size);
    normalized.struct_size = sizeof normalized;
    if (!normalized.max_top_k)
        normalized.max_top_k = IFN_HTTP_LEGACY_MAX_TOP_K;
    if (normalized.max_top_k > INT32_MAX || normalized.request_defaults.top_k < 0 ||
        (uint32_t)normalized.request_defaults.top_k > normalized.max_top_k)
        return IFN_SERVING_INVALID;
    c = &normalized;
    bool images_only = c->images && !c->tools;
    if (c->images && c->images->struct_size < sizeof *c->images)
        return IFN_SERVING_INVALID;
    if (images_only)
        normalized.tools = c->images->base;
    if (c->images &&
        (!c->tools || c->images->base != c->tools || !c->images->create || !c->images->decode ||
         !c->images->extensions || !c->image_tokens ||
         c->image_tokens > IFN_INFER_VISION_MAX_CELLS || c->serving.prefix_cache ||
         c->serving.policy == IFN_SERVING_THROUGHPUT || c->request_defaults.extensions.count))
        return IFN_SERVING_INVALID;
    if (c->tools && (c->tools->struct_size < sizeof *c->tools || !c->tools->create ||
                     !c->tools->input || !c->tools->prepare || !c->tools->push || !c->tools->next ||
                     !c->tools->finish || !c->tools->message || !c->tools->calls ||
                     !c->tools->destroy || !c->tools_codec.encode || !c->tools_codec.decode))
        return IFN_SERVING_INVALID;
    if (!c->network || c->network->struct_size < sizeof *c->network || c->network->major != 1 ||
        !c->network->create || !c->network->run || !c->network->port || !c->network->wake ||
        !c->network->begin || !c->network->write || !c->network->finish || !c->network->progress ||
        !c->network->pending || !c->network->abort_response || !c->network->stop ||
        !c->network->destroy || !c->serving.allocator.allocate || !c->serving.allocator.release ||
        !c->serving.now_ns || !c->dispatch || !c->model_alias || !c->deadline_ns || !c->stall_ns ||
        !c->shutdown_ns || c->answer_bytes < 1024 || c->answer_bytes > 4 * 1024 * 1024 ||
        c->serving.event_bytes > 4096 || c->transport.output_bytes < IFN_HTTP_FRAME + 64 ||
        !c->serving.retained || c->serving.retained > 1024 ||
        c->request_defaults.hdr.struct_size != sizeof c->request_defaults ||
        c->request_defaults.cache_scope.bytes || (c->serving.prefix_cache && !c->authorize) ||
        c->request_defaults.output_kind != IFN_OUTPUT_TEXT ||
        (c->serving.policy == IFN_SERVING_THROUGHPUT && c->request_defaults.temperature != 0))
        return IFN_SERVING_INVALID;
    if (!ifn_http_identity(c->request_namespace, 33) || !ifn_http_identity(c->build_id, 65) ||
        !ifn_http_identity(c->model_id, 65))
        return IFN_SERVING_INVALID;
    size_t alias = strlen(c->model_alias);
    if (!alias || alias >= 128)
        return IFN_SERVING_INVALID;
    for (size_t i = 0; i < alias; i++)
        if (!((c->model_alias[i] >= 'a' && c->model_alias[i] <= 'z') ||
              (c->model_alias[i] >= 'A' && c->model_alias[i] <= 'Z') ||
              (c->model_alias[i] >= '0' && c->model_alias[i] <= '9') || c->model_alias[i] == '-' ||
              c->model_alias[i] == '_' || c->model_alias[i] == '.'))
            return IFN_SERVING_INVALID;
    ifn_http_server *s = c->serving.allocator.allocate(c->serving.allocator.context, sizeof *s);
    if (!s)
        return IFN_SERVING_MEMORY;
    memset(s, 0, sizeof *s);
    s->config = *c;
    s->images_only = images_only;
    memcpy(s->alias, c->model_alias, alias + 1);
    strcpy(s->request_namespace, c->request_namespace ? c->request_namespace : "local");
    strcpy(s->build_id, c->build_id ? c->build_id : "unknown");
    strcpy(s->model_id, c->model_id ? c->model_id : "unknown");
    atomic_init(&s->stop, 0);
    s->jobs = ifn_http_alloc(s, sizeof *s->jobs * c->serving.retained);
    if (!s->jobs) {
        ifn_http_free(s, s);
        return IFN_SERVING_MEMORY;
    }
    memset(s->jobs, 0, sizeof *s->jobs * c->serving.retained);
    ifn_transport_config tc = c->transport;
    tc.now_ns = c->serving.now_ns;
    tc.clock_context = c->serving.context;
    tc.allocator = c->serving.allocator;
    tc.routes = ifn_http_routes;
    tc.route_count = sizeof ifn_http_routes / sizeof *ifn_http_routes;
    tc.callbacks = (ifn_transport_callbacks){.request = ifn_http_request,
                                             .writable = ifn_http_writable,
                                             .closed = ifn_http_closed,
                                             .listening = ifn_http_listening,
                                             .tick = ifn_http_pump,
                                             .context = s};
    if (c->network->create(&tc, &s->transport) != IFN_TRANSPORT_OK) {
        ifn_http_free(s, s->jobs);
        ifn_http_free(s, s);
        return IFN_SERVING_INVALID;
    }
    ifn_serving_config sc = c->serving;
    sc.now_ns = ifn_http_core_now;
    sc.notify = ifn_http_notify;
    sc.context = s;
    sc.retired = c->observe || c->serving.retired ? ifn_http_retired : NULL;
    ifn_serving_status status = ifn_serving_create(&sc, &s->core);
    if (status != IFN_SERVING_OK) {
        c->network->destroy(&s->transport);
        ifn_http_free(s, s->jobs);
        ifn_http_free(s, s);
        return status;
    }
    *out = s;
    return IFN_SERVING_OK;
}

ifn_serving *ifn_http_core(ifn_http_server *s) {
    return s ? s->core : NULL;
}

uint16_t ifn_http_port(const ifn_http_server *s) {
    return s ? s->config.network->port(s->transport) : 0;
}

ifn_serving_status ifn_http_run(ifn_http_server *s) {
    if (!s || s->running)
        return IFN_SERVING_INVALID;
    s->running = true;
    ifn_transport_status status = s->config.network->run(s->transport);
    s->running = false;
    return status == IFN_TRANSPORT_OK && !s->failed ? IFN_SERVING_OK : IFN_SERVING_PROVIDER_ERROR;
}

void ifn_http_stop(ifn_http_server *s) {
    if (s) {
        unsigned stops = atomic_load(&s->stop);
        while (stops < 2 && !atomic_compare_exchange_weak(&s->stop, &stops, stops + 1)) {
        }
        (void)s->config.network->wake(s->transport);
    }
}

int ifn_http_unusable(const ifn_http_server *s) {
    return s && s->unusable;
}

ifn_serving_status ifn_http_destroy(ifn_http_server **pointer) {
    if (!pointer)
        return IFN_SERVING_INVALID;
    ifn_http_server *s = *pointer;
    if (!s)
        return IFN_SERVING_OK;
    if (s->running)
        return IFN_SERVING_BUSY;
    ifn_serving_shutdown(s->core);
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        ifn_http_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        if (!j->closed)
            (void)s->config.network->abort_response(s->transport, j->connection);
        if (!j->retired) {
            (void)ifn_serving_retire(s->core, j->job);
            j->retired = true;
        }
    }
    ifn_serving_poll(s->core);
    for (uint32_t i = 0; i < s->config.serving.retained; i++) {
        ifn_http_job *j = &s->jobs[i];
        if (!j->used)
            continue;
        ifn_serving_result result;
        if (ifn_serving_result_get(s->core, j->job, &result) != IFN_SERVING_STALE)
            return IFN_SERVING_BUSY;
        ifn_http_finished(s, j);
        ifn_http_free(s, j->memory);
        j->used = false;
    }
    (void)ifn_serving_ack(s->core);
    ifn_serving_status status = ifn_serving_destroy(&s->core);
    if (status != IFN_SERVING_OK)
        return status;
    s->config.network->destroy(&s->transport);
    ifn_http_free(s, s->jobs);
    ifn_http_free(s, s);
    *pointer = NULL;
    return IFN_SERVING_OK;
}
