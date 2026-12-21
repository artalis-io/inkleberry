/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_LIFECYCLE_H
#define IFN_INFER_LIFECYCLE_H

#include "infer_internal.h"

/* Provider storage starts with the shared handle. Charge the complete object,
 * including private fields, before exposing its nested allocator. */
ifn_status ifn_infer_resolve_allocator(ifn_infer_allocator, ifn_options *);
ifn_status ifn_infer_allocate_model(const ifn_infer_model_config_v1 *, const ifn_options *, size_t,
                                    ifn_infer_model **);

/* Caller holds model->busy through admission, attachment and initialization
 * of private fields. No fallible work after a successful attachment. */
ifn_status ifn_infer_attach_session_locked(ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                           size_t, ifn_infer_session **);

/* Cleanup runs under the handle and (for sessions) parent gates. It releases
 * only provider resources. On failure it must leave them safe to retry.
 * Session cleanup receives the state immediately preceding this close. */
typedef ifn_status (*ifn_infer_model_cleanup)(ifn_infer_model *);
typedef ifn_status (*ifn_infer_session_cleanup)(ifn_infer_session *, uint32_t);
ifn_status ifn_infer_release_model(ifn_infer_model **, ifn_infer_error_v1 *,
                                   ifn_infer_model_cleanup);
ifn_status ifn_infer_release_session(ifn_infer_session **, ifn_infer_error_v1 *,
                                     ifn_infer_session_cleanup);
#endif
