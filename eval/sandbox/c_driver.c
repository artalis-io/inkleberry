/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
int solve(const int *a, size_t n);

int main(void) {
    unsigned cases, count;
    int before[64];
    if (scanf("%u", &cases) != 1 || cases > 100)
        return 2;
    for (unsigned c = 0; c < cases; c++) {
        if (scanf("%u", &count) != 1 || count > 64)
            return 2;
        int *a = malloc(count ? count * sizeof(int) : 1);
        if (!a)
            return 3;
        for (unsigned i = 0; i < count; i++) {
            if (scanf("%d", &a[i]) != 1) {
                free(a);
                return 2;
            }
        }
        memcpy(before, a, count * sizeof(int));
        int value = solve(a, count);
        printf("%d %d\n", value, memcmp(a, before, count * sizeof(int)) != 0);
        free(a);
    }
    return 0;
}
