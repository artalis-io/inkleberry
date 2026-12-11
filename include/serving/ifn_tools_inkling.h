/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TOOLS_INKLING_H
#define IFN_TOOLS_INKLING_H
#include <serving/ifn_tools.h>
#include <serving/ifn_tools_images.h>
#ifdef __cplusplus
extern "C" {
#endif
const ifn_tool_api *ifn_inkling_tools_api(void);
const ifn_tool_image_api *ifn_inkling_images_api(void);
/* Replace older images in tool-enabled history with a text marker. */
const ifn_tool_image_api *ifn_inkling_latest_image_api(void);
const ifn_tool_image_api *ifn_inkling_compare_images_api(void);
#ifdef __cplusplus
}
#endif
#endif
