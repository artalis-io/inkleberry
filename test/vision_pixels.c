/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * CPU oracle bridge: input extent excludes unused padding after the last row.
 * Usage: vision-pixels WIDTH HEIGHT CHANNELS STRIDE INPUT OUTPUT */
#include "vision_input.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

static int ifn_vision_parse(const char *text, size_t *out) {
    char *end;
    if (*text < '1' || *text > '9')
        return 0;
    errno = 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno || *end || value > SIZE_MAX)
        return 0;
    *out = (size_t)value;
    return 1;
}

int main(int argc, char **argv) {
    size_t width, height, channels, stride;
    if (argc != 7 || !ifn_vision_parse(argv[1], &width) || !ifn_vision_parse(argv[2], &height) ||
        !ifn_vision_parse(argv[3], &channels) || channels > 4 ||
        !ifn_vision_parse(argv[4], &stride))
        return 2;
    unsigned char dummy = 0;
    ifn_vision_pixels p = {&dummy, SIZE_MAX, width, height, stride, (unsigned)channels};
    ifn_vision_plan v;
    if (ifn_vision_plan_pixels(&p, 16384, &v) != IFN_OK || v.pixel_bytes > 64 * 1024 * 1024 ||
        v.input_extent > 64 * 1024 * 1024)
        return 2;
    unsigned char *pixels = malloc(v.input_extent);
    float *output = malloc(v.pixel_bytes);
    if (!pixels || !output) {
        free(pixels);
        free(output);
        return 1;
    }
    FILE *f = fopen(argv[5], "rb");
    int failed = !f;
    if (f) {
        failed =
            fread(pixels, 1, v.input_extent, f) != v.input_extent || fgetc(f) != EOF || ferror(f);
        if (fclose(f))
            failed = 1;
    }
    p.data = pixels;
    p.bytes = v.input_extent;
    if (!failed)
        failed = ifn_vision_preprocess(&p, 16384, output, v.floats) != IFN_OK;
    if (!failed) {
        f = fopen(argv[6], "wb");
        failed = !f;
        if (f) {
            failed = fwrite(output, 1, v.pixel_bytes, f) != v.pixel_bytes;
            if (fclose(f))
                failed = 1;
        }
    }
    free(pixels);
    free(output);
    return failed;
}
