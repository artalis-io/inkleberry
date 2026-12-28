/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "provider.h"
#include "device_session.h"
#include "extension.h"

const char *ifn_nano_provider_profile(void) {
    return "nano-device-ordered-v1";
}

ifn_status ifn_nano_bind_session(ifn_infer_model *model, const ifn_infer_session_config_v1 *cfg,
                                 ifn_infer_session **out) {
    ifn_status rc = ifn_infer_input(cfg, sizeof *cfg);
    ifn_nano_device_binding_v1 binding;
    if (!rc)
        rc = ifn_nano_extension(cfg->extensions, IFN_NANO_EXT_DEVICE, &binding, sizeof binding);
    if (!rc) {
        ifn_infer_session_config_v1 local = *cfg;
        local.hdr.struct_size = sizeof local;
        local.extensions = (ifn_infer_array){0};
        rc = ifn_nano_device_session_configure(model, &local, &binding.backend, binding.stream,
                                               binding.fill, out);
    }
    return rc;
}
