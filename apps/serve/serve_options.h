/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Composition-root policy only; no native engine or concrete transport types. */
#ifndef IFN_SERVE_OPTIONS_H
#define IFN_SERVE_OPTIONS_H
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

/* Static host policy. The loaded provider still owns readiness and ABI capabilities. */
typedef struct {
    const struct ifn_serve_adapter *adapter;
    const char *alias, *aggregate_id;
    bool packaged, cli_gateway, require_auth, batch_request;
} ifn_serve_model;

typedef struct {
    const char *name;
    const ifn_serve_model *model;
    const char *batch_profile, *mtp_weight_profile;
    const char *vision_execution, *required_vision_profile;
    uint32_t draft_tokens, max_context, max_cells;
    bool adaptive, latency, vision, refill, require_refill, slices, tools, prefix_cache;
} ifn_serve_profile;

/* Linked by the application. The returned table has static lifetime. */
const ifn_serve_profile *ifn_serve_profiles(size_t *count);
const ifn_serve_profile *ifn_serve_profile_find(const char *name);

typedef struct {
    const ifn_serve_profile *profile;
    const char *model, *provider, *key, *build_id, *bind_address;
    uint32_t gateway_managed;
    char credential[257];
    uint32_t compare_images, latest_image, vision, tools, context_tokens, prefix_cache,
        host_budget_mib, vision_cells;
    uint32_t throughput, cohort_wait_ms, refill, prefill_slices;
    uint32_t port, connections, retained, queued, per_principal;
    uint32_t queue_ms, deadline_ms, stall_ms, shutdown_ms;
    uint64_t watchdog_ns, notified_at;
} ifn_serve_options;

void ifn_serve_options_defaults(ifn_serve_options *);
int ifn_serve_option_mode(ifn_serve_options *);
int ifn_serve_options_context(ifn_serve_options *);
int ifn_serve_options_policy(ifn_serve_options *);
/* Caller supplies the immutable paired provider path; no GPU/library is loaded. */
int ifn_serve_options_environment(ifn_serve_options *, const char *provider);
int ifn_serve_options_hashes(const ifn_serve_profile *profile);
/* Nonblocking datagram, no libsystemd dependency. Missing NOTIFY_SOCKET is a no-op. */
int ifn_serve_notify(const char *message);
#endif
