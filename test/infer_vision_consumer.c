/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Installed C/C++ consumer. No private headers or GPU required. */
#include <ifn_infer_vision.h>
#include <stddef.h>
#include <stdio.h>
#ifdef __cplusplus
#define IFN_ASSERT static_assert
#else
#define IFN_ASSERT _Static_assert
#endif
IFN_ASSERT(sizeof(ifn_infer_image_v1) == 48, "image ABI");
IFN_ASSERT(sizeof(ifn_infer_image_span_v1) == 32, "span ABI");
IFN_ASSERT(sizeof(ifn_infer_vision_model_v1) == 104, "model ABI");
IFN_ASSERT(sizeof(ifn_infer_vision_capabilities_v1) == 72, "capabilities ABI");
IFN_ASSERT(sizeof(ifn_infer_vision_plan_v1) == 48, "plan ABI");
IFN_ASSERT(offsetof(ifn_infer_image_v1, pixels) == 32, "pixel offset");

int main(void) {
    const void *table = NULL;
    if (ifn_infer_get_api(1, 0, &table))
        return 1;
    const ifn_infer_api_v1 *api = (const ifn_infer_api_v1 *)table;
    if (api->query_extension(IFN_INFER_EXT_VISION_API, 1, &table, NULL))
        return 2;
    const ifn_infer_vision_api_v1 *vision = (const ifn_infer_vision_api_v1 *)table;
    ifn_infer_vision_model_v1 options;
    IFN_INFER_INIT(options);
    if (vision->defaults(&options, NULL) || options.max_images != 1 ||
        options.max_image_tokens != 512 || !options.processor_sha256.bytes)
        return 3;
    ifn_infer_model_config_v1 config;
    IFN_INFER_INIT(config);
    if (api->defaults(IFN_DEFAULT_MODEL, &config, NULL))
        return 4;
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_INFER_EXT_VISION_MODEL;
    ext.version = 1;
    ext.payload = &options;
    ext.payload_bytes = sizeof options;
    config.extensions.data = &ext;
    config.extensions.count = 1;
    config.extensions.stride = sizeof ext;
    config.required_features = IFN_INFER_CAP_IMAGE_INPUT;
    ifn_infer_model *model = NULL;
    if (api->model_create(&config, &model, NULL))
        return 5;
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    if (api->model_info(model, &info, NULL) ||
        !(info.supported_features & IFN_INFER_CAP_IMAGE_INPUT) || info.enabled_features)
        return 6;
    if (api->model_close(&model, NULL) || model)
        return 7;
    puts("installed vision API: C/C++ layout, discovery, explicit configuration and ownership "
         "passed");
    return 0;
}
