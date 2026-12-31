/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_CPU_EXECUTOR_H
#define IFN_NANO_CPU_EXECUTOR_H
#include "infer/nemochonk/request.h"
ifn_status ifn_nano_session_open(ifn_infer_model *, uint64_t, ifn_infer_session **);
ifn_status ifn_nano_session_configure(ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                      ifn_infer_session **);
#endif
