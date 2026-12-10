/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_TOOLS_IMAGES_H
#define IFN_TOOLS_IMAGES_H
#include <serving/ifn_tools.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Optional media companion, preserving the existing text/tools table layout.
 * create copies compressed inline input and probes bounded metadata. base.prepare
 * only renders/counts tokens; decode belongs to the worker before provider create.
 * extensions returns borrowed typed image records owned by this same turn. All
 * storage/reservations are included in create's owned byte count. No URL fetch. */
typedef struct {
    size_t struct_size;
    const ifn_tool_api *base;
    ifn_status (*create)(const ifn_tool_codec *, ifn_infer_allocator, ifn_infer_bytes, uint32_t,
                         uint64_t, ifn_tool_turn **, size_t *);
    ifn_status (*decode)(ifn_tool_turn *);
    ifn_status (*extensions)(ifn_tool_turn *, ifn_infer_array *);
} ifn_tool_image_api;
#ifdef __cplusplus
}
#endif
#endif
