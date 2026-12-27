/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/residual.h"
#include "cpu/nemochonk/round.h"
#include <math.h>
#include <string.h>

int main(void) {
    ifn_nano_streams src, dst;
    uint8_t rows[2 * 3072 * 2] = {0};
    uint8_t *gain = rows + 6144;
    for (size_t i = 0; i < 3072; i++) {
        gain[i * 2] = 128;
        gain[i * 2 + 1] = 63;
    }
    ifn_nano_text text = {0};
    text.embedding = rows;
    if (ifn_nano_embed(&text, 262144, &src) != IFN_INVALID_ARGUMENT ||
        ifn_nano_embed(&text, 1, &src))
        return 1;
    for (size_t s = 0; s < 3; s++)
        for (size_t d = 0; d < 3072; d++)
            if (src.x[s][d] != 1)
                return 1;
    float normal[3072], update[3072] = {0}, extra[3072] = {0};
    uint8_t zero[6] = {0}, writer[6] = {0, 0, 0, 0x43, 0, 0xc3};
    ifn_nano_connection c = {zero, gain, writer, zero};
    if (ifn_nano_read(&c, &src, normal) || normal[0] != 1 || normal[3071] != 1)
        return 1;
    update[0] = 1;
    extra[0] = -0.5f;
    if (ifn_nano_write(&c, &src, update, extra, &dst))
        return 1;
    if (dst.x[0][0] != 1.453125f || dst.x[1][0] != 1.953125f || dst.x[2][0] != 0.94921875f ||
        dst.x[0][1] != 0.94921875f)
        return 1;
    if (ifn_nano_write(&c, &src, update, extra, &src) || memcmp(src.x, dst.x, sizeof src.x))
        return 1;
    if (ifn_nano_round(1.00390625f) != 1 || ifn_nano_round(1.01171875f) != 1.015625f)
        return 1;
    float small[2] = {0.001f, 0};
    if (ifn_nano_norm(small, gain, 2, small) || small[0] != 0.30859375f || small[1] != 0)
        return 1;
    extra[2] = INFINITY;
    if (ifn_nano_write(&c, &src, update, extra, &dst) != IFN_FORMAT)
        return 1;
    gain[0] = 255;
    gain[1] = 127;
    return ifn_nano_read(&c, &src, normal) != IFN_FORMAT ||
           ifn_nano_embed(&text, 1, &src) != IFN_FORMAT;
}
