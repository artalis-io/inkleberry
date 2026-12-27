/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "nemochonk/tekken.h"
#include <string.h>

int main(int argc, char **argv) {
    ifn_nano_vocab *v = NULL;
    if (ifn_nano_vocab_open(NULL, NULL, &v) != IFN_INVALID_ARGUMENT || v ||
        ifn_nano_rank(NULL, "x", 1) != -1)
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2 || ifn_nano_vocab_open(argv[1], NULL, &v))
        return 1;
    const void *bytes = NULL;
    size_t n = 0;
    int failed = ifn_nano_decode(v, 1, &bytes, &n) != IFN_NOT_FOUND ||
                 ifn_nano_decode(v, UINT32_MAX, &bytes, &n) != IFN_NOT_FOUND ||
                 ifn_nano_rank(v, "**", 2) != 1468;
    for (uint32_t id = 1000; !failed && id < 262144; id++) {
        failed = ifn_nano_decode(v, id, &bytes, &n) || !n ||
                 ifn_nano_rank(v, bytes, n) != (int32_t)id ||
                 (id < 1256 && (n != 1 || *(const unsigned char *)bytes != id - 1000));
    }
    ifn_nano_vocab_close(v);
    return failed;
}
