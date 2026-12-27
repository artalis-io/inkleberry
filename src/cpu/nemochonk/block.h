/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_BLOCK_H
#define IFN_NANO_BLOCK_H
#include "residual.h"
#include "routed.h"
#include <stdbool.h>

typedef struct {
    ifn_nano_streams mixed;
    float feed[3072], hidden[12288], scratch[12288], shared[3072];
    float shortcut[3072], logits[512], latent[768], normalized[768], routed[3072];
    ifn_nano_routed experts;
} ifn_nano_feed;

/* Finish one validated mixer using the original streams for the shortcut.
 * Caller owns disjoint scratch. Output may overwrite input on success. */
ifn_status ifn_nano_finish(const ifn_nano_checkpoint *, const ifn_nano_block *,
                           const ifn_nano_streams *, const float update[3072], ifn_nano_feed *,
                           ifn_nano_streams *, bool cancelled);
#endif
