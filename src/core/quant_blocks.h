/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_QUANT_BLOCKS_H
#define IFN_QUANT_BLOCKS_H

/* Stored expert weights only. One scale byte per complete block.
 * These extents exclude auxiliary per-expert and per-bank scale metadata. */
#define IFN_NVFP4_VALUES_PER_BYTE 2
#define IFN_NVFP4_BLOCK_VALUES 16
#define IFN_MXFP8_BLOCK_VALUES 32
#endif
