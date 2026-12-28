/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/nemochonk/provider.h"
#include "executor.h"

const char *ifn_nano_provider_profile(void) {
    return "nano-cpu-ordered-v1";
}

ifn_status ifn_nano_bind_session(ifn_infer_model *model, const ifn_infer_session_config_v1 *cfg,
                                 ifn_infer_session **out) {
    return ifn_nano_session_configure(model, cfg, out);
}
