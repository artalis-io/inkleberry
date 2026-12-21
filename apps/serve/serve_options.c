/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "serve_options.h"
#include "serve_tokenizer.h"
#include "ifn_infer_vision.h"
#include "ifn_infer_batch.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

extern char **environ;

/* Resolve once at startup. A missing batch profile disables throughput.
 * A non-null aggregate ID requires provider-side checkpoint verification. */
static const ifn_serve_model ifn_mini = {.adapter = &ifn_serve_inkling,
                                         .alias = "inkling-mini",
                                         .packaged = true,
                                         .batch_request = true};
static const ifn_serve_model ifn_small = {.adapter = &ifn_serve_inkling,
                                          .alias = "inkling-small",
                                          .aggregate_id = "Inkling-2-Small",
                                          .cli_gateway = true,
                                          .require_auth = true};

static const ifn_serve_profile ifn_profiles[] = {
    {.name = "ar",
     .model = &ifn_mini,
     .batch_profile = IFN_INFER_BATCH_PROFILE_MMA_V1,
     .latency = true,
     .vision = true,
     .refill = true,
     .slices = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "fixed",
     .model = &ifn_mini,
     .mtp_weight_profile = "nvfp4-mtp",
     .draft_tokens = 4,
     .latency = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "adaptive",
     .model = &ifn_mini,
     .mtp_weight_profile = "nvfp4-mtp",
     .draft_tokens = 7,
     .adaptive = true,
     .latency = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "mtp1",
     .model = &ifn_mini,
     .batch_profile = IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1,
     .mtp_weight_profile = "nvfp4-mtp",
     .tools = true},
    {.name = "small",
     .model = &ifn_small,
     .batch_profile = "small-bf16-nvfp4x4-review-v1",
     .max_context = 8704,
     .refill = true,
     .require_refill = true}};

const ifn_serve_profile *ifn_serve_profile_find(const char *name) {
    if (name)
        for (size_t i = 0; i < sizeof ifn_profiles / sizeof ifn_profiles[0]; ++i)
            if (!strcmp(name, ifn_profiles[i].name))
                return &ifn_profiles[i];
    return NULL;
}

void ifn_serve_options_defaults(ifn_serve_options *o) {
    *o = (ifn_serve_options){.profile = ifn_serve_profile_find("ar"),
                             .bind_address = "127.0.0.1",
                             .port = 8080,
                             .cohort_wait_ms = 2,
                             .context_tokens = 8192,
                             .vision_cells = IFN_INFER_VISION_DEFAULT_CELLS,
                             .connections = 64,
                             .retained = 16,
                             .queued = 8,
                             .per_principal = 2,
                             .queue_ms = 30000,
                             .deadline_ms = 120000,
                             .stall_ms = 5000,
                             .shutdown_ms = 30000};
}

static int ifn_serve_option_error(const char *name) {
    fprintf(stderr, "Invalid or missing service configuration: %s\n", name);
    return -1;
}

static int ifn_serve_option_number(const char *name, uint32_t *out, uint32_t maximum) {
    const char *s = getenv(name);
    if (!s)
        return 0;
    uint32_t value = 0;
    if (!*s)
        return ifn_serve_option_error(name);
    for (; *s; s++) {
        if (*s < '0' || *s > '9' || value > maximum / 10 ||
            (value == maximum / 10 && (uint32_t)(*s - '0') > maximum % 10))
            return ifn_serve_option_error(name);
        value = value * 10 + (uint32_t)(*s - '0');
    }
    if (!value)
        return ifn_serve_option_error(name);
    *out = value;
    return 0;
}

int ifn_serve_options_context(ifn_serve_options *o) {
    if (ifn_serve_option_number("INKLEBERRY_SERVE_CONTEXT_TOKENS", &o->context_tokens, 1048576) ||
        o->context_tokens < 64)
        return ifn_serve_option_error("INKLEBERRY_SERVE_CONTEXT_TOKENS");
    if (o->vision_cells > IFN_INFER_VISION_DEFAULT_CELLS && o->vision_cells >= o->context_tokens)
        return ifn_serve_option_error("INKLEBERRY_SERVE_CONTEXT_TOKENS must exceed VISION_CELLS");
    return 0;
}

static int ifn_serve_option_hash(const char *name) {
    const char *s = getenv(name);
    if (!s || strlen(s) != 64)
        return ifn_serve_option_error(name);
    for (unsigned i = 0; i < 64; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f')))
            return ifn_serve_option_error(name);
    return 0;
}

int ifn_serve_options_hashes(const ifn_serve_profile *profile) {
    return ifn_serve_option_hash("INKLEBERRY_TOKENIZER_SHA256") ||
           ifn_serve_option_hash("INKLEBERRY_WEIGHTS_SHA256") ||
           (profile->mtp_weight_profile && ifn_serve_option_hash("INKLEBERRY_MTP_SHA256"));
}

static int ifn_serve_option_regular(const char *path) {
    struct stat st;
    return path && path[0] == '/' && !stat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
           !access(path, R_OK);
}

static int ifn_serve_option_key(ifn_serve_options *o) {
    const char *path = getenv("INKLEBERRY_API_KEY_FILE");
    char credential_path[4096];
    if (!path) {
        const char *directory = getenv("CREDENTIALS_DIRECTORY");
        if (directory && directory[0] == '/') {
            int n = snprintf(credential_path, sizeof credential_path, "%s/api-key", directory);
            if (n > 0 && (size_t)n < sizeof credential_path)
                path = credential_path;
        }
    }
    if (!path || path[0] != '/' || getenv("INKLEBERRY_API_KEY"))
        return ifn_serve_option_error(
            "INKLEBERRY_API_KEY_FILE (use a private file, not an environment key)");
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        return ifn_serve_option_error("INKLEBERRY_API_KEY_FILE");
    struct stat st;
    int valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && !(st.st_mode & 077) &&
                (st.st_uid == geteuid() || st.st_uid == 0) && st.st_size > 0 && st.st_size <= 257;
    char key[258];
    size_t used = 0;
    while (valid && used < sizeof key) {
        ssize_t n = read(fd, key + used, sizeof key - used);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0) {
            valid = 0;
            break;
        }
        if (!n)
            break;
        used += (size_t)n;
    }
    close(fd);
    if (used && key[used - 1] == '\n')
        used--;
    if (!valid || !used || used > 256)
        return ifn_serve_option_error("INKLEBERRY_API_KEY_FILE");
    for (size_t i = 0; i < used; i++)
        if ((unsigned char)key[i] < 33 || (unsigned char)key[i] > 126)
            return ifn_serve_option_error("INKLEBERRY_API_KEY_FILE");
    memcpy(o->credential, key, used);
    o->credential[used] = 0;
    o->key = o->credential;
    return 0;
}

int ifn_serve_options_policy(ifn_serve_options *o) {
    const char *policy = getenv("INKLEBERRY_SERVE_POLICY");
    if (policy && strcmp(policy, "latency") && strcmp(policy, "throughput"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_POLICY");
    o->throughput = policy && !strcmp(policy, "throughput");
    if (ifn_serve_option_number("INKLEBERRY_SERVE_COHORT_WAIT_MS", &o->cohort_wait_ms, 100))
        return -1;
    const char *refill = getenv("INKLEBERRY_SERVE_REFILL");
    if (refill && strcmp(refill, "0") && strcmp(refill, "1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_REFILL");
    o->refill = refill ? !strcmp(refill, "1") : 0;
    const char *slices = getenv("INKLEBERRY_SERVE_PREFILL_SLICES");
    if (slices && strcmp(slices, "0") && strcmp(slices, "1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_PREFILL_SLICES");
    o->prefill_slices = slices ? !strcmp(slices, "1") : o->refill;
    if (o->prefill_slices && !o->refill)
        return ifn_serve_option_error("prefill slices require refill");
    if (o->refill && !o->throughput)
        return ifn_serve_option_error("refill requires throughput policy");
    const ifn_serve_profile *p = o->profile;
    if (!p)
        return ifn_serve_option_error("INKLEBERRY_SERVE_PROFILE");
    if (o->throughput ? (!p->batch_profile || o->prefix_cache) : !p->latency)
        return ifn_serve_option_error("unsupported policy or prefix cache for profile");
    if ((o->refill && !p->refill) || (!o->refill && p->require_refill) ||
        (o->prefill_slices && !p->slices))
        return ifn_serve_option_error("unsupported refill or prefill slicing for profile");
    if (o->vision && (!p->vision || o->throughput || o->prefix_cache))
        return ifn_serve_option_error("vision requires ar, latency, no prefix/refill");
    if ((o->tools && !p->tools) || (o->prefix_cache && !p->prefix_cache))
        return ifn_serve_option_error("unsupported tools or prefix cache for profile");
    if (p->max_context && o->context_tokens > p->max_context)
        return ifn_serve_option_error("context exceeds profile limit");
    if (p->model->require_auth && !o->key && !o->gateway_managed)
        return ifn_serve_option_error("profile requires a key or explicit gateway mode");
    return 0;
}

/* Authentication belongs to the composition root. Never infer trust from a
 * missing credential, hostname resolution, or a forwarded client header. */
int ifn_serve_option_mode(ifn_serve_options *o) {
    const char *mode = getenv("INKLEBERRY_SERVE_MODE");
    const char *bind = getenv("INKLEBERRY_SERVE_BIND_ADDRESS");
    if (mode && strcmp(mode, "standalone") && strcmp(mode, "gateway-managed"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_MODE");
    o->gateway_managed = mode && !strcmp(mode, "gateway-managed");
    if (o->gateway_managed) {
        /* Deliberately only one numeric IPv4 address in this milestone. No DNS,
         * IPv6, wildcard, or ambiguous textual loopback representations. */
        if (!bind || strcmp(bind, "127.0.0.1"))
            return ifn_serve_option_error("gateway-managed requires BIND_ADDRESS=127.0.0.1");
        if (getenv("INKLEBERRY_API_KEY") || getenv("INKLEBERRY_API_KEY_FILE") ||
            getenv("CREDENTIALS_DIRECTORY"))
            return ifn_serve_option_error("gateway-managed must not configure backend credentials");
        o->bind_address = bind;
        return 0;
    }
    if (bind && strcmp(bind, "127.0.0.1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_BIND_ADDRESS");
    return ifn_serve_option_key(o);
}

int ifn_serve_options_environment(ifn_serve_options *o, const char *provider) {
    static const char *const names[] = {"CONTEXT_TOKENS",  "TOOLS",
                                        "VISION",          "VISION_HISTORY",
                                        "VISION_CELLS",    "MODEL",
                                        "PROFILE",         "PORT",
                                        "CONNECTIONS",     "RETAINED",
                                        "QUEUED",          "PER_PRINCIPAL",
                                        "QUEUE_MS",        "DEADLINE_MS",
                                        "STALL_MS",        "SHUTDOWN_MS",
                                        "BUILD_ID",        "PREFIX_CACHE",
                                        "HOST_BUDGET_MIB", "POLICY",
                                        "COHORT_WAIT_MS",  "REFILL",
                                        "PREFILL_SLICES",  "MODE",
                                        "BIND_ADDRESS",    NULL};
    const char prefix[] = "INKLEBERRY_SERVE_";
    for (char **entry = environ; *entry; entry++) {
        if (strncmp(*entry, prefix, sizeof prefix - 1))
            continue;
        const char *name = *entry + sizeof prefix - 1;
        int known = 0;
        for (unsigned i = 0; names[i]; i++)
            if (!strncmp(name, names[i], strlen(names[i])) && name[strlen(names[i])] == '=')
                known = 1;
        if (!known)
            return ifn_serve_option_error("unknown INKLEBERRY_SERVE_ field");
    }
    o->build_id = getenv("INKLEBERRY_SERVE_BUILD_ID");
    if (o->build_id) {
        size_t n = strnlen(o->build_id, 65);
        if (!n || n == 65)
            return ifn_serve_option_error("INKLEBERRY_SERVE_BUILD_ID");
        for (size_t i = 0; i < n; i++) {
            char c = o->build_id[i];
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '-' || c == '_' || c == '.'))
                return ifn_serve_option_error("INKLEBERRY_SERVE_BUILD_ID");
        }
    }
    const char *vision = getenv("INKLEBERRY_SERVE_VISION");
    if (vision && strcmp(vision, "0") && strcmp(vision, "1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_VISION");
    o->vision = vision && !strcmp(vision, "1");
    const char *vision_cells = getenv("INKLEBERRY_SERVE_VISION_CELLS");
    if (vision_cells && (!o->vision ||
                         ifn_serve_option_number("INKLEBERRY_SERVE_VISION_CELLS", &o->vision_cells,
                                                 IFN_INFER_VISION_MAX_CELLS) ||
                         !o->vision_cells))
        return ifn_serve_option_error("INKLEBERRY_SERVE_VISION_CELLS");
    const char *history = getenv("INKLEBERRY_SERVE_VISION_HISTORY");
    if (history && strcmp(history, "strict") &&
        (!o->vision || (strcmp(history, "latest") && strcmp(history, "compare"))))
        return ifn_serve_option_error("INKLEBERRY_SERVE_VISION_HISTORY");
    o->compare_images = history && !strcmp(history, "compare");
    o->latest_image = history && !strcmp(history, "latest");
    const char *tools = getenv("INKLEBERRY_SERVE_TOOLS");
    if (tools && strcmp(tools, "0") && strcmp(tools, "1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_TOOLS");
    o->tools = tools && !strcmp(tools, "1");
    const char *cache = getenv("INKLEBERRY_SERVE_PREFIX_CACHE");
    if (cache && strcmp(cache, "0") && strcmp(cache, "1"))
        return ifn_serve_option_error("INKLEBERRY_SERVE_PREFIX_CACHE");
    o->prefix_cache = cache && !strcmp(cache, "1");
    if (ifn_serve_option_number("INKLEBERRY_SERVE_HOST_BUDGET_MIB", &o->host_budget_mib, 1048576))
        return -1;
    o->model = getenv("INKLEBERRY_SERVE_MODEL");
    o->provider = provider;
    const char *profile = getenv("INKLEBERRY_SERVE_PROFILE");
    if (profile)
        o->profile = ifn_serve_profile_find(profile);
    if (!o->profile || !o->profile->model->packaged)
        return ifn_serve_option_error("INKLEBERRY_SERVE_PROFILE");
    if (ifn_serve_options_policy(o))
        return -1;
    if (ifn_serve_options_context(o))
        return 1;
    if (ifn_serve_options_hashes(o->profile) || !o->model || o->model[0] != '/')
        return ifn_serve_option_error("INKLEBERRY_SERVE_MODEL / artifact hashes");
    const char *files[] = {"tokenizer.json", "model-00001-of-00001.safetensors", "mtp.safetensors"};
    for (unsigned i = 0; i < (o->profile->mtp_weight_profile ? 3u : 2u); i++) {
        char path[4096];
        int n = snprintf(path, sizeof path, "%s/%s", o->model, files[i]);
        if (n < 0 || (size_t)n >= sizeof path || !ifn_serve_option_regular(path))
            return ifn_serve_option_error("INKLEBERRY_SERVE_MODEL files");
    }
    if (!ifn_serve_option_regular(provider))
        return ifn_serve_option_error("paired provider file");
    const char *gpu = getenv("CUDA_VISIBLE_DEVICES");
    if (!gpu || strlen(gpu) != 40 || strncmp(gpu, "GPU-", 4))
        return ifn_serve_option_error("CUDA_VISIBLE_DEVICES (one UUID)");
    for (unsigned i = 4; i < 40; i++) {
        int separator = i == 12 || i == 17 || i == 22 || i == 27;
        if (separator ? gpu[i] != '-'
                      : !((gpu[i] >= '0' && gpu[i] <= '9') || (gpu[i] >= 'a' && gpu[i] <= 'f')))
            return ifn_serve_option_error("CUDA_VISIBLE_DEVICES (one UUID)");
    }
    if (ifn_serve_option_mode(o) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_PORT", &o->port, 65535) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_CONNECTIONS", &o->connections, 1024) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_RETAINED", &o->retained, 1024) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_QUEUED", &o->queued, 1024) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_PER_PRINCIPAL", &o->per_principal, 1024) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_QUEUE_MS", &o->queue_ms, 600000) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_DEADLINE_MS", &o->deadline_ms, 3600000) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_STALL_MS", &o->stall_ms, 600000) ||
        ifn_serve_option_number("INKLEBERRY_SERVE_SHUTDOWN_MS", &o->shutdown_ms, 60000))
        return -1;
    if (o->queued > o->retained || o->per_principal > o->retained || o->queue_ms > o->deadline_ms)
        return ifn_serve_option_error("capacity/deadline relationship");
    if (o->prefix_cache && (!o->key || !o->host_budget_mib))
        return ifn_serve_option_error("prefix cache requires credentials and HOST_BUDGET_MIB");
    const char *watchdog = getenv("WATCHDOG_USEC");
    if (watchdog) {
        uint32_t usec = 0;
        if (ifn_serve_option_number("WATCHDOG_USEC", &usec, UINT32_MAX))
            return -1;
        o->watchdog_ns = (uint64_t)usec * 1000 / 2;
    }
    return 0;
}

int ifn_serve_notify(const char *message) {
    const char *path = getenv("NOTIFY_SOCKET");
    if (!path)
        return 0;
    struct sockaddr_un address;
    memset(&address, 0, sizeof address);
    address.sun_family = AF_UNIX;
    size_t n = strlen(path);
    if (!n || n >= sizeof address.sun_path || (path[0] != '/' && path[0] != '@'))
        return -1;
    memcpy(address.sun_path, path, n + 1);
    if (path[0] == '@')
        address.sun_path[0] = 0;
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0)
        return -1;
    int flags = fcntl(fd, F_GETFL);
    int result = -1;
    if (flags >= 0 && !fcntl(fd, F_SETFL, flags | O_NONBLOCK) && !fcntl(fd, F_SETFD, FD_CLOEXEC)) {
        socklen_t bytes =
            (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + (path[0] == '@' ? 0 : 1));
        ssize_t sent = sendto(fd, message, strlen(message), 0, (struct sockaddr *)&address, bytes);
        result = sent == (ssize_t)strlen(message) ? 0 : -1;
    }
    close(fd);
    return result;
}
