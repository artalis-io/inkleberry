/* SPDX-License-Identifier: Apache-2.0 */
/* Dedicated lab binary, no capture or file I/O in ordinary builds. */
#include <stdio.h>
#include <stdbool.h>
static FILE *trace;

static int ifn_record_picks(int layer, const int *ids, int count, bool prompt) {
    int header[] = {layer, count, prompt};
    return fwrite(header, sizeof header, 1, trace) != 1 ||
           fwrite(ids, sizeof *ids, count, trace) != (size_t)count;
}
