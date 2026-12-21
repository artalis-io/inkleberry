/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Native qualification only. Run on AVX-512F/BW hosts with contraction off. */
#include "cpu/operators.h"
#include "../experimental/small/host/inkling2_small_handoff.h"
#include <float.h>
#include <math.h>
#include <string.h>
#include "../experimental/small/host/inkling2_small_frame_gain.h"

static int ifn_compare_gain(const float *input, const uint8_t *gain, ifn_status expected) {
    float oracle[IFN_SMALL_WIDTH], output[IFN_SMALL_WIDTH + 1], copy[IFN_SMALL_WIDTH];
    memcpy(copy, input, sizeof copy);
    if (ifn_cpu_rmsnorm(input, gain, IFN_SMALL_WIDTH, oracle) != expected ||
        ifn_small_frame_gain(input, gain, IFN_SMALL_WIDTH, output + 1) != expected ||
        ifn_small_frame_gain(copy, gain, IFN_SMALL_WIDTH, copy) != expected)
        return 1;
    return expected == IFN_OK && (memcmp(oracle, output + 1, sizeof oracle) ||
                                   memcmp(oracle, copy, sizeof oracle));
}

int main(void) {
    float input[IFN_SMALL_WIDTH + 1];
    uint8_t bytes[2 * IFN_SMALL_WIDTH + 1], *gain = bytes + 1;
    for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i) {
        input[i + 1] = ((int)(i % 41) - 20) / 21.0f;
        gain[2*i] = (uint8_t)i;
        gain[2*i+1] = i % 2 ? 0xbf : 0x3f;
    }
    input[1] = -0.0f;
    if (ifn_compare_gain(input + 1, NULL, IFN_OK) || ifn_compare_gain(input + 1, gain, IFN_OK))
        return 1;
    // Cover every BF16 encoding, including signaling NaNs, at the end of the last vector.
    for (unsigned bits = 0; bits < 65536; ++bits) {
        gain[2*IFN_SMALL_WIDTH-2] = (uint8_t)bits;
        gain[2*IFN_SMALL_WIDTH-1] = (uint8_t)(bits >> 8);
        ifn_status expected = (bits & 0x7f80u) == 0x7f80u ? IFN_FORMAT : IFN_OK;
        input[IFN_SMALL_WIDTH] = -0.125f;
        if (ifn_compare_gain(input + 1, gain, expected))
            return 2;
    }
    input[IFN_SMALL_WIDTH] = FLT_MAX;
    if (ifn_compare_gain(input + 1, NULL, IFN_FORMAT))
        return 3;
    input[IFN_SMALL_WIDTH] = NAN;
    if (ifn_compare_gain(input + 1, NULL, IFN_FORMAT))
        return 4;
    input[IFN_SMALL_WIDTH] = 4;
    gain[2*IFN_SMALL_WIDTH-2] = 0x7f;
    gain[2*IFN_SMALL_WIDTH-1] = 0x7f;
    return ifn_compare_gain(input + 1, gain, IFN_FORMAT);
}
