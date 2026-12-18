/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "small/small_checkpoint.h"
#include <inttypes.h>
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    size_t count;
    const ifn_small_pin *pins = ifn_small_checkpoint_pins(&count);
    if (count != 28)
        return 1;
    ifn_small_inventory rows[28];
    ifn_status status[28];
    /* Reject wrong configuration and tokenizer before reading 363 GiB. */
    for (int i = 0; i < 4; ++i) {
        if (ifn_small_verify_file(argv[1], &pins[i], NULL, &rows[i]) != IFN_OK) {
            fprintf(stderr, "Small metadata mismatch: %s\n", pins[i].name);
            return 1;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 4; i < 28; i++)
        status[i] = ifn_small_verify_file(argv[1], &pins[i], NULL, &rows[i]);
    ifn_small_inventory sum = {0};
    for (int i = 4; i < 28; i++) {
        if (status[i] != IFN_OK) {
            fprintf(stderr, "%s: %s\n", pins[i].name, ifn_status_string(status[i]));
            return 1;
        }
        sum.tensors += rows[i].tensors;
        sum.mapped += rows[i].mapped;
        sum.payload += rows[i].payload;
    }
    if (sum.tensors != 1770 || sum.payload != UINT64_C(390056448320))
        return 1;
    printf("{\"shards\":24,\"tensors\":%" PRIu64 ",\"mapped\":%" PRIu64 ",\"payload\":%" PRIu64
           "}\n",
           sum.tensors, sum.mapped, sum.payload);
    return 0;
}
