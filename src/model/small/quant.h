/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_QUANT_H
#define IFN_SMALL_QUANT_H
#include "geometry.h"
#include "../../core/quant_blocks.h"

/* Original checkpoint layout. The accelerated compute profile leaves
 * both banks in their original representation. */
#define IFN_SMALL_NV_LAYERS 40
#define IFN_SMALL_MX_LAYERS (IFN_SMALL_MODEL_LAYERS - IFN_SMALL_NV_LAYERS)

#define IFN_SMALL_NVFP4_LAYER(layer) ((layer) < IFN_SMALL_NV_LAYERS)
#endif
