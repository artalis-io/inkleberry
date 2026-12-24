/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "../src/serving/media/image.h"
#include <stdlib.h>
#include <string.h>
#include <assert.h>
static size_t ifn_image_live, ifn_image_calls, ifn_image_fail;

static void *ifn_image_alloc(void *context, size_t bytes) {
    (void)context;
    if (++ifn_image_calls == ifn_image_fail)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        ++ifn_image_live;
    return p;
}

static void ifn_image_free(void *context, void *p) {
    (void)context;
    if (p) {
        assert(ifn_image_live);
        --ifn_image_live;
        free(p);
    }
}

int LLVMFuzzerTestOneInput(const unsigned char *data, size_t bytes) {
    if (bytes < 2 || bytes > 65536)
        return 0;
    ifn_image_calls = 0;
    ifn_image_fail = data[0] >> 2;
    const char *prefix = data[0] & 1 ? "data:image/png;base64," : "data:image/jpeg;base64,";
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char url[90000];
    size_t n = strlen(prefix);
    memcpy(url, prefix, n);
    for (size_t i = 1; i < bytes; i += 3) {
        uint32_t v = (uint32_t)data[i] << 16;
        if (i + 1 < bytes)
            v |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < bytes)
            v |= data[i + 2];
        url[n++] = digits[v >> 18];
        url[n++] = digits[(v >> 12) & 63];
        url[n++] = i + 1 < bytes ? digits[(v >> 6) & 63] : '=';
        url[n++] = i + 2 < bytes ? digits[v & 63] : '=';
    }
    ifn_media_image *image = NULL;
    if (!ifn_media_image_open((ifn_infer_allocator){NULL, ifn_image_alloc, ifn_image_free},
                              (ifn_infer_bytes){url, n}, 512, &image)) {
        assert(ifn_media_image_tokens(image) && ifn_media_image_reservation(image, 2304));
        assert(!ifn_media_image_reservation(image, SIZE_MAX));
        assert(ifn_media_image_reservation(image, 4608) -
                   ifn_media_image_reservation(image, 2304) ==
               ifn_media_image_tokens(image) * 2304 * sizeof(float));
        if (!ifn_media_image_decode(image)) {
            ifn_infer_image_v1 pixels;
            assert(!ifn_media_image_pixels(image, &pixels) && pixels.pixels.data);
            assert(!ifn_media_image_decode(image));
        }
        ifn_media_image_close(image);
    }
    assert(!ifn_image_live);
    return 0;
}
