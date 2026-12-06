/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SERVE_LOG_H
#define IFN_SERVE_LOG_H
#include <serving/ifn_http.h>
typedef struct ifn_serve_log ifn_serve_log;
/* Composition-root sink, not a serving/provider dependency. fd is borrowed.
 * One serialized loop calls observe; one owned writer consumes the SPSC queue.
 * stop requires the producer to be quiescent. */
ifn_serve_log *ifn_serve_log_start(int fd);
int ifn_serve_log_observe(void *, const ifn_http_observation *);
/* Best-effort 100ms flush, then cancel/join only the diagnostics writer at its
 * write cancellation point. No GPU/request resources enter that thread. Never
 * free live writer state. Call after the serving sink can no longer be invoked. */
int ifn_serve_log_stop(ifn_serve_log **);
/* Pure bounded JSONL formatter. Zero rejects invalid labels or insufficient space. */
size_t ifn_serve_log_format(const ifn_http_observation *, char *, size_t);
int ifn_serve_log_namespace(char out[33]);
#endif
