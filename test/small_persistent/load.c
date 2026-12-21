/* SPDX-License-Identifier: Apache-2.0 */
#define _POSIX_C_SOURCE 200809L
#include "small/mapped.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static long ifn_rss(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    long pages;
    if (!f)
        return -1;
    int ok = fscanf(f, "%*d%ld", &pages);
    fclose(f);
    return ok == 1 ? pages * sysconf(_SC_PAGESIZE) : -1;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ifn_small_mapped *m = calloc(1, sizeof *m);
    if (!m)
        return 1;
    int st = 0;
    for (int i = 0; i < 2 && !st; i++) {
        st = ifn_small_map(m, argv[1], NULL);
        long loaded = ifn_rss();
        ifn_small_unmap(m);
        ifn_small_unmap(m);
        printf("cycle=%d status=%d mapped=%ld closed=%ld\n", i, st, loaded, ifn_rss());
        fflush(stdout);
    }
    free(m);
    return st;
}
