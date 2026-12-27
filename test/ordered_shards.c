/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "tensor_binding.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t remaining, live;
} ifn_budget;

static void *ifn_take(void *ctx, size_t n) {
    ifn_budget *b = ctx;
    if (!b->remaining)
        return NULL;
    --b->remaining;
    void *p = malloc(n);
    if (p)
        ++b->live;
    return p;
}

static void ifn_drop(void *ctx, void *p) {
    ifn_budget *b = ctx;
    --b->live;
    free(p);
}

static int ifn_trial(unsigned char *buf, size_t count, int reverse) {
    size_t len = 8;
    buf[len++] = '{';
    for (size_t i = 0; i < count; i++) {
        size_t at = reverse ? count - i - 1 : i;
        int n = snprintf((char *)buf + len, 128,
                         "%s\"t%zu\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[%zu,%zu]}",
                         i ? "," : "", i, at, at + 1);
        if (n <= 0 || n >= 128)
            return 1;
        len += (size_t)n;
    }
    buf[len++] = '}';
    for (unsigned i = 0; i < 8; i++)
        buf[i] = (unsigned char)((uint64_t)(len - 8) >> (8 * i));
    memset(buf + len, 42, count);
    ifn_safetensors *file = NULL;
    ifn_status status = ifn_safetensors_open_memory(buf, len + count, NULL, &file);
    ifn_safetensors_close(file);
    if (status != (ifn_status)(count > IFN_MAX_TENSORS ? IFN_FORMAT : IFN_OK))
        return 1;
    for (size_t i = 0; i <= 3; i++) {
        ifn_budget b = {i, 0};
        ifn_options options = {sizeof options, IFN_API_VERSION, &b, ifn_take, ifn_drop};
        status = ifn_safetensors_open_ordered(buf, len + count, &options, &file);
        if (status != (ifn_status)(i < 3                      ? IFN_OUT_OF_MEMORY
                                   : reverse || count > 32768 ? IFN_FORMAT
                                                              : IFN_OK))
            return 1;
        if (!status) {
            /* Every entry must remain reachable after a collision. Check
             * the original offset too, since all payload bytes are equal. */
            for (size_t j = 0; j < count; j++) {
                char name[32];
                int n = snprintf(name, sizeof name, "t%zu", j);
                const ifn_tensor_info *info = NULL;
                if (n < 1 || (size_t)n >= sizeof name ||
                    ifn_safetensors_find(file, name, (size_t)n, &info) || info->offset != j) {
                    fprintf(stderr, "ordered lookup failed at %zu\n", j);
                    return 1;
                }
            }
            ifn_tensor_binding view;
            uint64_t width = 1;
            if (ifn_safetensors_count(file) != count ||
                ifn_tensor_bind(&file, 1, "t32767", IFN_U8, 1, &width, &view) || *view.data != 42)
                return 1;
        } else if (file)
            return 1;
        ifn_safetensors_close(file);
        if (b.live)
            return 1;
    }
    return 0;
}

int main(void) {
    unsigned char *buf = malloc(129 * 32769 + 16);
    int failed =
        !buf || ifn_trial(buf, 2, 1) || ifn_trial(buf, 32768, 0) || ifn_trial(buf, 32769, 0);
    free(buf);
    return failed;
}
