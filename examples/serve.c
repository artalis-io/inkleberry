/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Composition root: one caller-owned provider worker, replaceable network table.
 * Model assets and expected hashes are supplied externally. POSIX only. */
#define _POSIX_C_SOURCE 200809L
#include <serving/ifn_http.h>
#include <serving/ifn_transport_keel.h>
#include <ifn_infer_inkling.h>
#include <dlfcn.h>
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
    bool booted, published, bound, work, stop;
    ifn_status status;
    const ifn_infer_api_v1 *api;
    const char *directory, *profile, *key;
    ifn_infer_request_config_v1 defaults;
    ifn_infer_inkling_request_v1 tuning;
    ifn_infer_extension_v1 extension;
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

static bool ifn_serve_hash(const char *text) {
    if (!text || strlen(text) != 64)
        return false;
    for (size_t i = 0; i < 64; i++)
        if (!((text[i] >= '0' && text[i] <= '9') || (text[i] >= 'a' && text[i] <= 'f')))
            return false;
    return true;
}

static void ifn_serve_signal_work(void *context) {
    ifn_serve_host *h = context;
    pthread_mutex_lock(&h->gate);
    h->work = true;
    pthread_cond_signal(&h->changed);
    pthread_mutex_unlock(&h->gate);
}

static void ifn_serve_listening(void *context, uint16_t port) {
    (void)context;
    printf("{\"port\":%u}\n", port);
    fflush(stdout);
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

static void *ifn_serve_worker(void *context) {
    ifn_serve_host *h = context;
    const ifn_infer_api_v1 *a = h->api;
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
    if (strcmp(h->profile, "ar"))
        manifest.mtp_sha256 = ifn_serve_bytes(getenv("INKLEBERRY_MTP_SHA256"));
    verification.id = IFN_INFER_EXT_ARTIFACT_MANIFEST;
    verification.version = 1;
    verification.payload = &manifest;
    verification.payload_bytes = sizeof manifest;
    mc.extensions = (ifn_infer_array){&verification, 1, sizeof verification, 0};
    if (strcmp(h->profile, "ar")) {
        mc.weight_profile = ifn_serve_bytes("nvfp4-mtp");
        IFN_INFER_INIT(h->tuning);
        IFN_INFER_INIT(h->extension);
        h->tuning.draft_tokens = !strcmp(h->profile, "adaptive") ? 7 : 4;
        h->tuning.adaptive = !strcmp(h->profile, "adaptive");
        h->tuning.prompt_lookup = h->tuning.adaptive;
        h->tuning.spec_threshold = .8f;
        h->extension.id = IFN_INFER_EXT_INKLING_REQUEST;
        h->extension.version = 1;
        h->extension.payload = &h->tuning;
        h->extension.payload_bytes = sizeof h->tuning;
        h->defaults.extensions = (ifn_infer_array){&h->extension, 1, sizeof h->extension, 0};
    }
    source.directory = ifn_serve_bytes(h->directory);
    source.format_id = ifn_serve_bytes("inkling-safetensors");
    if (!status)
        status = a->model_create(&mc, &model, &error);
    if (!status)
        status = a->model_load(model, &source, &error);
    if (!status)
        status = a->session_create(model, &sc, &session, &error);
    if (!status)
        status = a->session_prepare(session, &error);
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
    if (!sigwait(&set, &signal_number))
        ifn_http_stop(h->http);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s MODEL_DIRECTORY PROVIDER_LIBRARY [PORT] [ar|fixed|adaptive]\n",
                argv[0]);
        return 2;
    }
    char *end = NULL;
    unsigned long port = argc > 3 ? strtoul(argv[3], &end, 10) : 8080;
    if (port > 65535 || (argc > 3 && (!*argv[3] || *end)))
        return 2;
    const char *profile = argc > 4 ? argv[4] : "ar";
    if (strcmp(profile, "ar") && strcmp(profile, "fixed") && strcmp(profile, "adaptive"))
        return 2;
    if (!ifn_serve_hash(getenv("INKLEBERRY_TOKENIZER_SHA256")) ||
        !ifn_serve_hash(getenv("INKLEBERRY_WEIGHTS_SHA256")) ||
        (strcmp(profile, "ar") && !ifn_serve_hash(getenv("INKLEBERRY_MTP_SHA256")))) {
        fputs("Supply verified external model SHA256 environment values (see deployment "
              "documentation).\n",
              stderr);
        return 2;
    }
    const char *key = getenv("INKLEBERRY_API_KEY");
    if (key && (!*key || strlen(key) > 256))
        return 2;
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    sigaddset(&signals, SIGINT);
    if (pthread_sigmask(SIG_BLOCK, &signals, NULL))
        return 1;
    void *module = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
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
    host.directory = argv[1];
    host.profile = profile;
    host.key = key;
    if (pthread_mutex_init(&host.gate, NULL) || pthread_cond_init(&host.changed, NULL)) {
        dlclose(module);
        return 1;
    }
    pthread_t worker;
    if (pthread_create(&worker, NULL, ifn_serve_worker, &host)) {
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
        return 1;
    }
    ifn_http_config config = {0};
    config.struct_size = sizeof config;
    config.serving.struct_size = sizeof config.serving;
    config.serving.retained = 16;
    config.serving.queued = 8;
    config.serving.per_principal = 2;
    config.serving.ring_slots = 64;
    config.serving.event_bytes = 4096;
    config.serving.max_envelope_bytes = 2 * 1024 * 1024;
    config.serving.queue_wait_ns = UINT64_C(30000000000);
    config.serving.allocator = (ifn_infer_allocator){NULL, ifn_serve_allocate, ifn_serve_release};
    config.serving.now_ns = ifn_serve_now;
    config.request_defaults = host.defaults;
    config.answer_bytes = 1024 * 1024;
    config.transport.struct_size = sizeof config.transport;
    config.transport.bind_address = "127.0.0.1";
    config.transport.port = (uint16_t)port;
    config.transport.connections = 64;
    config.transport.body_bytes = 1024 * 1024;
    config.transport.output_bytes = 256 * 1024;
    config.transport.read_timeout_ms = 10000;
    config.transport.request_timeout_ms = 120000;
    config.transport.tick_ms = 5;
    config.network = ifn_transport_keel_api(); /* The only concrete-backend selection. */
    config.model_alias = "inkling-mini";
    config.deadline_ns = UINT64_C(120000000000);
    config.stall_ns = UINT64_C(5000000000);
    config.shutdown_ns = UINT64_C(30000000000);
    config.dispatch = ifn_serve_signal_work;
    config.worker_context = &host;
    config.listening = ifn_serve_listening;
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
        return 1;
    }
    pthread_t signal_thread;
    if (pthread_create(&signal_thread, NULL, ifn_serve_signals, &host))
        return 1;
    status = ifn_http_run(host.http);
    if (status != IFN_SERVING_OK) {
        fputs("Serving stopped with incomplete/failed lifecycle; process restart required\n",
              stderr);
        return 1;
    }
    pthread_kill(signal_thread, SIGTERM);
    pthread_join(signal_thread, NULL);
    pthread_mutex_lock(&host.gate);
    host.stop = true;
    pthread_cond_signal(&host.changed);
    pthread_mutex_unlock(&host.gate);
    pthread_join(worker, NULL);
    if (host.status || ifn_http_destroy(&host.http) != IFN_SERVING_OK)
        return 1;
    dlclose(module);
    pthread_cond_destroy(&host.changed);
    pthread_mutex_destroy(&host.gate);
    return 0;
}
