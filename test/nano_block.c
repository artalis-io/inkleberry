/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/block.h"
#include <stdlib.h>
#include <math.h>

int main(void) {
    ifn_nano_checkpoint owner = {0};
    ifn_nano_block b = {0};
    ifn_nano_feed *w = calloc(1, sizeof *w);
    if (!w)
        return 1;
    uint8_t zero[6] = {0};
    b.attention.write = b.attention.retention = zero;
    ifn_nano_streams streams = {0};
    float update[3072] = {1};
    int bad = ifn_nano_finish(&owner, &b, &streams, update, w, &streams, true) != IFN_CANCELLED ||
              streams.x[0][0] != 0 ||
              ifn_nano_finish(&owner, &b, &streams, update, w, &streams, false) ||
              streams.x[2][0] != 1;
    update[3071] = NAN;
    bad |= ifn_nano_finish(&owner, &b, &streams, update, w, &streams, false) != IFN_FORMAT ||
           streams.x[0][0] != 1;
    update[3071] = 1;
    b.ffn = 'E';
    bad |=
        ifn_nano_finish(&owner, &b, &streams, update, w, &streams, false) != IFN_INVALID_ARGUMENT ||
        streams.x[1][0] != 1;
    b.ffn = '?';
    bad |= ifn_nano_finish(&owner, &b, &streams, update, w, &streams, false) != IFN_FORMAT;
    free(w);
    return bad;
}
