/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SYNTHETIC_PROVIDER_H
#define IFN_SYNTHETIC_PROVIDER_H
#include <ifn_infer.h>

extern const ifn_infer_api_v1 ifn_synthetic_api;

/* Synchronous probes for the test client only, between table calls. */
typedef struct {
    unsigned runs, resets;
    uint64_t owned;
} ifn_synthetic_stats;

ifn_synthetic_stats ifn_synthetic_observe(ifn_infer_session *);
void ifn_synthetic_fail_reset(ifn_infer_session *);
void ifn_synthetic_fail_close(ifn_infer_session *);
int ifn_synthetic_check_admission(ifn_infer_session *, const ifn_infer_input_v1 *,
                                  const ifn_infer_request_config_v1 *);
#endif
