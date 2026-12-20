/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Composition-root policy only; no native engine or concrete transport types. */
#ifndef IFN_SERVE_OPTIONS_H
#define IFN_SERVE_OPTIONS_H
#include <stdint.h>
#include <stddef.h>

typedef struct {
    const char *model, *provider, *profile, *key, *build_id, *bind_address;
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
int ifn_serve_options_hashes(const char *profile);
/* Nonblocking datagram, no libsystemd dependency. Missing NOTIFY_SOCKET is a no-op. */
int ifn_serve_notify(const char *message);
#endif
