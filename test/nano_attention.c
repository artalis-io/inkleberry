/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/attention.h"
#include <stdlib.h>
#include <math.h>

int main(void) {
    float input[3072] = {0}, keys[512] = {1}, values[512] = {2}, index[256] = {3};
    ifn_nano_cache c = {2, index, keys, values};
    ifn_nano_attention a = {0};
    ifn_nano_query *w = calloc(1, sizeof *w);
    if (!w)
        return 1;
    int bad = ifn_nano_attend(&a, input, 2, &c, w) != IFN_LIMIT ||
              ifn_nano_attend(&a, input, SIZE_MAX, &c, w) != IFN_LIMIT ||
              ifn_nano_attend(&a, input, 1, &c, w) != IFN_INVALID_ARGUMENT;
    uint8_t gain[6144] = {0};
    a.q_gain = a.q_bias = gain;
    input[127] = NAN;
    bad |= ifn_nano_attend(&a, input, 1, &c, w) != IFN_FORMAT || keys[0] != 1 || values[0] != 2 ||
           index[0] != 3;
    free(w);
    return bad;
}
