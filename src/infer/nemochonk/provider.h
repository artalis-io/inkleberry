/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_PROVIDER_H
#define IFN_NANO_PROVIDER_H
#include "ifn_infer.h"

/* Private static qualification image. The execution owner serializes
 * access and holds the device scope through the last close retry.
 * No installed provider entry point or process-wide device state. */
ifn_status IFN_INFER_CALL ifn_nano_get_api(uint32_t, uint32_t, const void **);
/* Exactly one session adapter is linked into each qualification image. */
const char *ifn_nano_provider_profile(void);
ifn_status ifn_nano_bind_session(ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                 ifn_infer_session **);
#endif
