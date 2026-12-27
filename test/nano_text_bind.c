/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/text.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    ifn_nano_checkpoint owner = {0};
    ifn_nano_text text;
    if (ifn_nano_bind_text(NULL, &text) != IFN_INVALID_ARGUMENT || text.owner)
        return 1;
    if (ifn_nano_configure(1, 1, &owner.config) || !ifn_nano_bind_text(&owner, &text) || text.owner)
        return 1;
    owner.config.pattern = "M-E";
    if (ifn_nano_bind_text(&owner, &text) != IFN_FORMAT || text.owner)
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2)
        return 1;
    ifn_status status = ifn_nano_open(argv[1], 8192, NULL, &owner);
    if (!status)
        status = ifn_nano_bind_text(&owner, &text);
    if (!status) {
        size_t gdp = 0, moe = 0, dense = 0, sparse = 0;
        for (size_t i = 0; i < 40; i++) {
            const ifn_nano_block *b = text.blocks + i;
            gdp += b->gdp.q != NULL;
            sparse += b->sparse.q.weight != NULL;
            moe += b->router.gate != NULL;
            dense += b->w1.rows == 12288;
        }
        if (gdp != 32 || sparse != 8 || moe != 28 || dense != 4 || text.blocks[0].layer != 0 ||
            text.blocks[3].layer != 5 || text.blocks[3].ffn != 'E' || text.blocks[39].layer != 70)
            status = IFN_FORMAT;
    }
    if (status)
        fprintf(stderr, "text binding failed (%u) %s\n", (unsigned)status, ifn_last_error());
    else
        puts("40 mixers, 32 GDP, 8 sparse, 28 routed, 4 dense bound");
    ifn_nano_close(&owner);
    return status != IFN_OK;
}
