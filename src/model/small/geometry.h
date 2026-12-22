/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_GEOMETRY_H
#define IFN_SMALL_GEOMETRY_H

/* Pinned Small checkpoint. Keep shard count, per-layer tensor slots and
 * the two-device split independent even when their values coincide. */
#define IFN_SMALL_MODEL_SHARDS 24
#define IFN_SMALL_MODEL_LAYER_WEIGHTS 24
#define IFN_SMALL_MODEL_LAYERS 48
#define IFN_SMALL_MODEL_BLOCK 6
#define IFN_SMALL_MODEL_HIDDEN 4608
#define IFN_SMALL_MODEL_HEADS 48
#define IFN_SMALL_MODEL_HEAD 128
#define IFN_SMALL_MODEL_KV (8 * IFN_SMALL_MODEL_HEAD)
#define IFN_SMALL_MODEL_REL 16
#define IFN_SMALL_MODEL_WINDOW 1024
#define IFN_SMALL_MODEL_EXPERTS 384
#define IFN_SMALL_MODEL_TOP 8
#define IFN_SMALL_MODEL_INTERMEDIATE 2304
#define IFN_SMALL_MODEL_VOCAB 200058
#define IFN_SMALL_MODEL_VOCAB_PADDED 201024
#define IFN_SMALL_GLOBAL_LAYER(layer) ((layer) % IFN_SMALL_MODEL_BLOCK == IFN_SMALL_MODEL_BLOCK - 1)
#endif
