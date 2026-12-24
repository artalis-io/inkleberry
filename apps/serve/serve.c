/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Composition root: one caller-owned provider worker, replaceable network table.
 * Model assets and expected hashes are supplied externally. POSIX only. */
#define _POSIX_C_SOURCE 200809L
#include <serving/ifn_http.h>
#include <serving/ifn_transport_keel.h>
#include <ifn_core.h>
#include <ifn_infer_vision.h>
#include <dlfcn.h>
#include <ifn_version.h>
#include "serve_options.h"
#include "serve_log.h"
#include "serve_tokenizer.h"
#include <unistd.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

typedef struct {
    pthread_mutex_t gate;
    pthread_cond_t changed;
    bool booted, published, bound, work, stop, finished;
    ifn_status status;
    const ifn_infer_api_v1 *api;
    const char *directory, *key;
    ifn_serve_options *options;
    bool service;
    ifn_serve_io io;
    ifn_infer_request_config_v1 defaults;
    ifn_infer_extension_v1 extension;
    ifn_infer_batch_request_v1 batch_profile;
    ifn_http_server *http;
} ifn_serve_host;

static void *ifn_serve_allocate(void *context, size_t bytes) {
    (void)context;
    return malloc(bytes);
}

static void ifn_serve_release(void *context, void *pointer) {
    (void)context;
    free(pointer);
}

static uint64_t ifn_serve_now(void *context) {
    (void)context;
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 0;
    return (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_nsec;
}

static ifn_infer_bytes ifn_serve_bytes(const char *text) {
    return (ifn_infer_bytes){text, text ? strlen(text) : 0};
}

static void ifn_serve_signal_work(void *context) {
    ifn_serve_host *h = context;
    pthread_mutex_lock(&h->gate);
    h->work = true;
    pthread_cond_signal(&h->changed);
    pthread_mutex_unlock(&h->gate);
}

static void ifn_serve_listening(void *context, uint16_t port) {
    ifn_serve_host *h = context;
    char status[128];
    snprintf(status, sizeof status, "READY=1\nSTATUS=Serving 127.0.0.1:%u", port);
    if (h->service && ifn_serve_notify(status)) {
        fputs("Cannot notify supervisor of readiness\n", stderr);
        ifn_http_stop(h->http);
    }
    printf("{\"port\":%u}\n", port);
    fflush(stdout);
}

static void ifn_serve_pulse(void *context, int live) {
    ifn_serve_host *h = context;
    ifn_serve_options *o = h->options;
    if (!h->service || !live || !o->watchdog_ns)
        return;
    uint64_t now = ifn_serve_now(NULL);
    if (now - o->notified_at >= o->watchdog_ns) {
        if (!ifn_serve_notify("WATCHDOG=1"))
            o->notified_at = now;
    }
}

static int ifn_serve_authorize(void *context, ifn_infer_bytes authorization, char *principal,
                               size_t capacity, size_t *bytes) {
    ifn_serve_host *h = context;
    if (h->key) {
        size_t n = strlen(h->key);
        if (authorization.bytes != 7 + n || memcmp(authorization.data, "Bearer ", 7))
            return 0;
        unsigned difference = 0;
        for (size_t i = 0; i < n; i++)
            difference |=
                ((const unsigned char *)authorization.data)[7 + i] ^ (unsigned char)h->key[i];
        if (difference)
            return 0;
    } else if (authorization.bytes)
        return 0;
    const char *name = h->key ? "configured-key" : "loopback";
    size_t n = strlen(name);
    if (n > capacity)
        return 0;
    memcpy(principal, name, n);
    *bytes = n;
    return 1;
}

/* Small verifies its pinned shards internally. Compare the resulting
 * fingerprint and tokenizer with operator expectations before preparation. */
static bool ifn_serve_matches(ifn_infer_bytes actual, const char *expected) {
    return actual.data && expected && actual.bytes == strlen(expected) &&
           !memcmp(actual.data, expected, actual.bytes);
}

static ifn_status ifn_serve_verify_aggregate(const char *id, const ifn_infer_api_v1 *api,
                                             ifn_infer_model *model, ifn_infer_error_v1 *error) {
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    if (!api->model_info)
        return IFN_UNSUPPORTED;
    ifn_status rc = api->model_info(model, &info, error);
    if (rc)
        return rc;
    if (!info.fingerprint_verified || !ifn_serve_matches(info.model_id, id) ||
        !ifn_serve_matches(info.artifact_fingerprint, getenv("INKLEBERRY_WEIGHTS_SHA256")) ||
        !ifn_serve_matches(info.tokenizer_id, getenv("INKLEBERRY_TOKENIZER_SHA256")))
        return IFN_FORMAT;
    return IFN_OK;
}

static void *ifn_serve_worker(void *context) {
    ifn_serve_host *h = context;
    const ifn_infer_api_v1 *a = h->api;
    const ifn_serve_profile *profile = h->options->profile;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_source_v1 source;
    ifn_infer_artifact_manifest_v1 manifest;
    ifn_infer_extension_v1 verification;
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(source);
    IFN_INFER_INIT(manifest);
    IFN_INFER_INIT(verification);
    IFN_INFER_INIT(h->defaults);
    ifn_status status = a->defaults(IFN_DEFAULT_MODEL, &mc, &error);
    if (!status)
        status = a->defaults(IFN_DEFAULT_SESSION, &sc, &error);
    if (!status)
        status = a->defaults(IFN_DEFAULT_REQUEST, &h->defaults, &error);
    manifest.tokenizer_sha256 = ifn_serve_bytes(getenv("INKLEBERRY_TOKENIZER_SHA256"));
    manifest.weights_sha256 = ifn_serve_bytes(getenv("INKLEBERRY_WEIGHTS_SHA256"));
    if (profile->mtp_weight_profile)
        manifest.mtp_sha256 = ifn_serve_bytes(getenv("INKLEBERRY_MTP_SHA256"));
    verification.id = IFN_INFER_EXT_ARTIFACT_MANIFEST;
    verification.version = 1;
    verification.payload = &manifest;
    verification.payload_bytes = sizeof manifest;
    ifn_infer_vision_model_v1 vision;
    IFN_INFER_INIT(vision);
    ifn_infer_extension_v1 model_extensions[2];
    uint32_t count = 0;
    const ifn_infer_vision_api_v1 *v = NULL;
    if (!profile->model->aggregate_id)
        model_extensions[count++] = verification;
    if (h->options->vision && !status) {
        const void *table = NULL;
        status = a->query_extension
                     ? a->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, &error)
                     : IFN_UNSUPPORTED;
        v = table;
        if (!status && (!v || v->struct_size < sizeof *v || v->version != 1 || !v->defaults))
            status = IFN_UNSUPPORTED;
        if (!status)
            status = v->defaults(&vision, &error);
        if (!status) {
            if (profile->required_vision_profile &&
                (!v->capabilities ||
                 !ifn_serve_matches(vision.numerical_profile, profile->required_vision_profile) ||
                 !ifn_serve_matches(vision.processor_profile, IFN_INFER_VISION_PROCESSOR_V1)))
                status = IFN_UNSUPPORTED;
            vision.max_image_tokens = h->options->vision_cells;
            if (h->options->compare_images)
                vision.max_images = 2;
        }
        IFN_INFER_INIT(model_extensions[count]);
        model_extensions[count].id = IFN_INFER_EXT_VISION_MODEL;
        model_extensions[count].version = 1;
        model_extensions[count].payload = &vision;
        model_extensions[count].payload_bytes = sizeof vision;
        count++;
        mc.required_features |= IFN_INFER_CAP_IMAGE_INPUT;
        if (profile->vision_execution)
            sc.execution_profile = ifn_serve_bytes(profile->vision_execution);
    }
    if (count)
        mc.extensions = (ifn_infer_array){model_extensions, count, sizeof model_extensions[0], 0};
    if (profile->mtp_weight_profile)
        mc.weight_profile = ifn_serve_bytes(profile->mtp_weight_profile);
    if (h->io.request_extensions.count)
        h->defaults.extensions = h->io.request_extensions;
    if (h->options->throughput && profile->model->batch_request) {
        sc.execution_profile = ifn_serve_bytes(profile->batch_profile);
        IFN_INFER_INIT(h->batch_profile);
        h->batch_profile.execution_profile = sc.execution_profile;
        IFN_INFER_INIT(h->extension);
        h->extension.id = IFN_INFER_EXT_BATCH_REQUEST;
        h->extension.version = 1;
        h->extension.payload = &h->batch_profile;
        h->extension.payload_bytes = sizeof h->batch_profile;
        h->defaults.extensions = (ifn_infer_array){&h->extension, 1, sizeof h->extension, 0};
    }
    sc.context_tokens = h->options->context_tokens;
    if (h->options->host_budget_mib)
        mc.max_owned_host_bytes = sc.max_owned_host_bytes =
            (uint64_t)h->options->host_budget_mib * 1024 * 1024;
    source.directory = ifn_serve_bytes(h->directory);
    source.format_id = ifn_serve_bytes(profile->model->adapter->format_id);
    if (!status)
        status = a->model_create(&mc, &model, &error);
    if (!status)
        status = a->model_load(model, &source, &error);
    if (!status && profile->model->aggregate_id)
        status = ifn_serve_verify_aggregate(profile->model->aggregate_id, a, model, &error);
    if (!status)
        status = a->session_create(model, &sc, &session, &error);
    if (!status)
        status = a->session_prepare(session, &error);
    if (!status && profile->required_vision_profile) {
        ifn_infer_vision_capabilities_v1 caps;
        IFN_INFER_INIT(caps);
        const uint32_t formats = (1u << IFN_INFER_IMAGE_RGB8) | (1u << IFN_INFER_IMAGE_RGBA8);
        status = v && v->capabilities ? v->capabilities(session, &caps, &error) : IFN_UNSUPPORTED;
        if (!status &&
            (!caps.enabled || caps.max_images != 1 ||
             caps.max_image_tokens != vision.max_image_tokens ||
             caps.context_tokens != sc.context_tokens ||
             (caps.pixel_formats & formats) != formats ||
             !ifn_serve_matches(caps.numerical_profile, profile->required_vision_profile) ||
             !ifn_serve_matches(caps.processor_profile, IFN_INFER_VISION_PROCESSOR_V1)))
            status = IFN_UNSUPPORTED;
    }
    if (status)
        fprintf(stderr, "Provider startup failed: status=%u stage=%u\n", status, error.stage);
    pthread_mutex_lock(&h->gate);
    h->status = status;
    h->booted = true;
    pthread_cond_broadcast(&h->changed);
    while (!status && !h->published && !h->stop)
        pthread_cond_wait(&h->changed, &h->gate);
    bool stop = h->stop;
    pthread_mutex_unlock(&h->gate);
    if (!status && !stop)
        status =
            ifn_serving_worker_bind(ifn_http_core(h->http), a, model, session) == IFN_SERVING_OK
                ? IFN_OK
                : IFN_INVALID_ARGUMENT;
    pthread_mutex_lock(&h->gate);
    h->status = status;
    h->bound = true;
    pthread_cond_broadcast(&h->changed);
    pthread_mutex_unlock(&h->gate);
    if (!status && !stop) {
        for (;;) {
            pthread_mutex_lock(&h->gate);
            while (!h->work && !h->stop)
                pthread_cond_wait(&h->changed, &h->gate);
            stop = h->stop;
            h->work = false;
            pthread_mutex_unlock(&h->gate);
            if (stop)
                break;
            if (ifn_serving_worker_step(ifn_http_core(h->http)) == IFN_SERVING_PROVIDER_ERROR)
                ifn_http_stop(h->http);
        }
        if (ifn_serving_worker_unbind(ifn_http_core(h->http)) != IFN_SERVING_OK)
            status = IFN_BUSY;
    }
    if (!status && a->session_close(&session, &error))
        status = IFN_GPU_ERROR;
    if (!status && a->model_close(&model, &error))
        status = IFN_GPU_ERROR;
    /* On failed native cleanup keep the module mapped until process fencing. */
    pthread_mutex_lock(&h->gate);
    h->status = status;
    pthread_mutex_unlock(&h->gate);
    return NULL;
}

static void *ifn_serve_signals(void *context) {
    ifn_serve_host *h = context;
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    int signal_number;
    /* The first signal closes admission and lets admitted requests finish;
     * a second cancels them. main wakes this thread once the loop has ended. */
    for (unsigned received = 0; received < 2 && !sigwait(&set, &signal_number); received++) {
        pthread_mutex_lock(&h->gate);
        bool finished = h->finished;
        pthread_mutex_unlock(&h->gate);
        if (finished)
            break;
        if (h->service)
            (void)ifn_serve_notify(received ? "STATUS=Cancelling active requests"
                                            : "STOPPING=1\nSTATUS=Finishing admitted requests");
        ifn_http_stop(h->http);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        printf("Inkleberry Finn serving %s\n", IFN_VERSION_STRING);
        return 0;
    }
    ifn_serve_options options;
    ifn_serve_options_defaults(&options);
    bool service = argc == 2 && (!strcmp(argv[1], "--serve") || !strcmp(argv[1], "--check-config"));
    char paired[4096];
    if (service) {
#ifdef __linux__
        ssize_t n = readlink("/proc/self/exe", paired, sizeof paired - 1);
        if (n <= 0 || (size_t)n >= sizeof paired - 1)
            return 2;
        paired[n] = 0;
        char *name = strrchr(paired, '/');
        if (!name)
            return 2;
        *name = 0;
        name = strrchr(paired, '/');
        if (!name)
            return 2;
        const char suffix[] = "/lib/libinkleberry_backend.so.1";
        if ((size_t)(name - paired) + sizeof suffix > sizeof paired)
            return 2;
        memcpy(name, suffix, sizeof suffix);
#else
        fputs("Packaged service mode requires Linux\n", stderr);
        return 2;
#endif
        if (ifn_serve_options_environment(&options, paired))
            return 2;
        if (!strcmp(argv[1], "--check-config")) {
            printf("{\"status\":\"valid\",\"port\":%u,\"profile\":\"%s\",\"context_tokens\":%u,"
                   "\"mode\":\"%s\",\"bind_address\":\"%s\"}\n",
                   options.port, options.profile->name, options.context_tokens,
                   options.gateway_managed ? "gateway-managed" : "standalone",
                   options.bind_address);
            return 0;
        }
    } else {
        if (argc < 3 || argc > 5) {
            fprintf(stderr,
                    "usage: %s MODEL_DIRECTORY PROVIDER_LIBRARY [PORT] "
                    "[ar|fixed|adaptive|mtp1|small|small-vision]\n"
                    "       %s --serve | --check-config | --version\n",
                    argv[0], argv[0]);
            return 2;
        }
        char *end = NULL;
        unsigned long port = argc > 3 ? strtoul(argv[3], &end, 10) : 8080;
        if (port > 65535 || (argc > 3 && (!*argv[3] || *end)))
            return 2;
        options.port = (uint32_t)port;
        options.model = argv[1];
        options.provider = argv[2];
        if (argc > 4)
            options.profile = ifn_serve_profile_find(argv[4]);
        if (!options.profile)
            return 2;
        if (ifn_serve_options_hashes(options.profile))
            return 2;
        /* Only the experimental Small CLI opts into the service trust boundary. */
        if (options.profile->model->cli_gateway && getenv("INKLEBERRY_SERVE_MODE") &&
            strcmp(getenv("INKLEBERRY_SERVE_MODE"), "standalone")) {
            if (ifn_serve_option_mode(&options))
                return 2;
        }
        options.key = getenv("INKLEBERRY_API_KEY");
        if (options.key && (!*options.key || strlen(options.key) > 256))
            return 2;
    }
    if (ifn_serve_options_context(&options) || ifn_serve_options_policy(&options))
        return 2;
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    if (pthread_sigmask(SIG_BLOCK, &signals, NULL))
        return 1;
    void *module = dlopen(options.provider, RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fputs("Cannot load provider library\n", stderr);
        return 1;
    }
    void *symbol = dlsym(module, "ifn_infer_get_api");
    typedef ifn_status(IFN_INFER_CALL * ifn_serve_get_api)(uint32_t, uint32_t, const void **);
    ifn_serve_get_api get_api = NULL;
    _Static_assert(sizeof get_api == sizeof symbol, "POSIX function pointer size");
    memcpy(&get_api, &symbol, sizeof get_api);
    const void *table = NULL;
    if (!get_api || get_api(1, 1, &table) != IFN_OK) {
        dlclose(module);
        return 1;
    }
    ifn_serve_host host = {0};
    host.api = table;
    if (!host.api ||
        host.api->struct_size <
            offsetof(ifn_infer_api_v1, request_close) + sizeof host.api->request_close ||
        host.api->abi_major != 1 || host.api->abi_minor < 1 || !host.api->defaults ||
        !host.api->model_create || !host.api->model_load || !host.api->session_create ||
        !host.api->session_prepare || !host.api->session_close || !host.api->model_close) {
        dlclose(module);
        return 1;
    }
    host.directory = options.model;
    host.key = options.key;
    host.options = &options;
    host.service = service;
    if (pthread_mutex_init(&host.gate, NULL) || pthread_cond_init(&host.changed, NULL)) {
        dlclose(module);
        return 1;
    }
    const ifn_serve_adapter *adapter = options.profile->model->adapter;
    if (!adapter || !adapter->format_id || !adapter->open ||
        adapter->open(&options, getenv("INKLEBERRY_TOKENIZER_SHA256"), &host.io)) {
        fputs("Cannot load verified CPU tokenizer\n", stderr);
        dlclose(module);
        return 1;
    }
    pthread_t worker;
    if (pthread_create(&worker, NULL, ifn_serve_worker, &host)) {
        host.io.close(host.io.context);
        dlclose(module);
        return 1;
    }
    pthread_mutex_lock(&host.gate);
    while (!host.booted)
        pthread_cond_wait(&host.changed, &host.gate);
    ifn_status boot = host.status;
    pthread_mutex_unlock(&host.gate);
    if (boot) {
        pthread_join(worker, NULL);
        host.io.close(host.io.context);
        return 1;
    }
    char request_namespace[33];
    if (ifn_serve_log_namespace(request_namespace)) {
        fputs("Cannot establish request identity namespace\n", stderr);
        return 1;
    }
    ifn_serve_log *log = ifn_serve_log_start(STDERR_FILENO);
    ifn_http_config config = {0};
    config.struct_size = sizeof config;
    config.serving.struct_size = sizeof config.serving;
    config.serving.retained = options.retained;
    config.serving.queued = options.queued;
    config.serving.per_principal = options.per_principal;
    config.serving.prefix_cache = options.prefix_cache;
    config.serving.refill = options.refill;
    config.serving.prefill_slices = options.prefill_slices;
    config.serving.policy = options.throughput ? IFN_SERVING_THROUGHPUT : IFN_SERVING_LATENCY;
    if (options.throughput)
        snprintf(config.serving.execution_profile, sizeof config.serving.execution_profile, "%s",
                 options.profile->batch_profile);
    config.serving.cohort_wait_ns =
        options.throughput ? (uint64_t)options.cohort_wait_ms * 1000000 : 0;
    config.serving.ring_slots = 64;
    config.serving.event_bytes = 4096;
    config.serving.max_envelope_bytes =
        (options.vision  ? (options.vision_cells > IFN_INFER_VISION_DEFAULT_CELLS ? 448u : 256u)
         : options.tools ? 4u
                         : 2u) *
        1024 * 1024;
    config.serving.queue_wait_ns = (uint64_t)options.queue_ms * 1000000;
    config.serving.allocator = (ifn_infer_allocator){NULL, ifn_serve_allocate, ifn_serve_release};
    config.serving.now_ns = ifn_serve_now;
    config.request_defaults = host.defaults;
    config.answer_bytes = 1024 * 1024;
    config.transport.struct_size = sizeof config.transport;
    config.transport.bind_address = options.bind_address;
    config.transport.port = (uint16_t)options.port;
    config.transport.connections = options.connections;
    config.transport.body_bytes = (options.vision ? 5u : 1u) * 1024 * 1024;
    config.transport.output_bytes = 256 * 1024;
    config.transport.read_timeout_ms = 10000;
    config.transport.request_timeout_ms = options.deadline_ms;
    config.transport.tick_ms = 5;
    config.network = ifn_transport_keel_api(); /* The only concrete-backend selection. */
    config.model_alias = options.profile->model->alias;
    config.max_top_k = options.profile->model->adapter->max_top_k;
    config.request_namespace = request_namespace;
    config.build_id = options.build_id;
    if (!config.build_id)
        config.build_id = IFN_VERSION_STRING;
    config.model_id = getenv("INKLEBERRY_WEIGHTS_SHA256");
    if (!config.model_id)
        config.model_id = "unverified";
    config.observe = ifn_serve_log_observe;
    config.observation_context = log;
    config.tools = options.profile->tools ? host.io.tools : NULL;
    config.tools_codec = host.io.worker;
    config.images = host.io.images;
    if (options.vision)
        config.image_tokens = options.vision_cells;
    config.count_tokens = host.io.count;
    config.tokenizer_context = host.io.context;
    config.count_codec = host.io.loop;
    config.context_tokens = options.context_tokens;
    config.deadline_ns = (uint64_t)options.deadline_ms * 1000000;
    config.stall_ns = (uint64_t)options.stall_ms * 1000000;
    config.shutdown_ns = (uint64_t)options.shutdown_ms * 1000000;
    config.dispatch = ifn_serve_signal_work;
    config.worker_context = &host;
    config.listening = ifn_serve_listening;
    config.pulse = ifn_serve_pulse;
    config.authorize = ifn_serve_authorize;
    config.authorization_context = &host;
    ifn_serving_status status = ifn_http_create(&config, &host.http);
    pthread_mutex_lock(&host.gate);
    host.published = status == IFN_SERVING_OK;
    host.stop = status != IFN_SERVING_OK;
    pthread_cond_broadcast(&host.changed);
    while (status == IFN_SERVING_OK && !host.bound)
        pthread_cond_wait(&host.changed, &host.gate);
    boot = host.status;
    pthread_mutex_unlock(&host.gate);
    if (status != IFN_SERVING_OK || boot) {
        pthread_join(worker, NULL);
        (void)ifn_serve_log_stop(&log);
        return 1;
    }
    pthread_t signal_thread;
    /* The loop is not running on these exits, so the log producer is quiescent:
     * flush what it recorded, including the failure, before exiting. */
    if (pthread_create(&signal_thread, NULL, ifn_serve_signals, &host)) {
        (void)ifn_serve_log_stop(&log);
        return 1;
    }
    status = ifn_http_run(host.http);
    if (status != IFN_SERVING_OK) {
        fputs(ifn_http_unusable(host.http)
                  ? "Provider session unusable; exiting so the process is restarted\n"
                  : "Serving stopped with incomplete/failed lifecycle; process restart required\n",
              stderr);
        (void)ifn_serve_log_stop(&log);
        return 1;
    }
    pthread_mutex_lock(&host.gate);
    host.finished = true;
    pthread_mutex_unlock(&host.gate);
    pthread_kill(signal_thread, SIGTERM);
    pthread_join(signal_thread, NULL);
    pthread_mutex_lock(&host.gate);
    host.stop = true;
    pthread_cond_signal(&host.changed);
    pthread_mutex_unlock(&host.gate);
    pthread_join(worker, NULL);
    if (host.status || ifn_http_destroy(&host.http) != IFN_SERVING_OK) {
        (void)ifn_serve_log_stop(&log);
        return 1;
    }
    host.io.close(host.io.context);
    (void)ifn_serve_log_stop(&log);
    dlclose(module);
    pthread_cond_destroy(&host.changed);
    pthread_mutex_destroy(&host.gate);
    return 0;
}
