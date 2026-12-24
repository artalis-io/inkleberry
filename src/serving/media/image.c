/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Bounded serving-only codec adapter. No inference or network implementation. */
#include "image.h"
#include "vision_input.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define IFN_MEDIA_URL_MAX (4u * 1024u * 1024u)
#define IFN_MEDIA_ARENA (32u * 1024u * 1024u)

typedef union {
    max_align_t alignment;
    size_t bytes;
} ifn_media_block;

typedef struct {
    unsigned char *data;
    size_t used, capacity;
    int exhausted;
} ifn_media_arena;

/* stb has no allocator-context parameter. This adapter lends a per-call bounded
 * arena through TLS and restores the previous context on every return. Nothing
 * escapes except pixels owned by that arena; no fallback/system allocation. */
static _Thread_local ifn_media_arena *ifn_media_current;

static void *ifn_media_allocate(size_t bytes) {
    ifn_media_arena *a = ifn_media_current;
    if (!a || bytes > SIZE_MAX - sizeof(ifn_media_block) - (_Alignof(max_align_t) - 1))
        return NULL;
    size_t n = (sizeof(ifn_media_block) + bytes + _Alignof(max_align_t) - 1) /
               _Alignof(max_align_t) * _Alignof(max_align_t);
    if (n > a->capacity - a->used) {
        a->exhausted = 1;
        return NULL;
    }
    ifn_media_block *p = (ifn_media_block *)(void *)(a->data + a->used);
    p->bytes = bytes;
    a->used += n;
    return p + 1;
}

static void *ifn_media_reallocate(void *old, size_t bytes) {
    void *p = ifn_media_allocate(bytes);
    if (p && old) {
        size_t n = ((ifn_media_block *)old)[-1].bytes;
        memcpy(p, old, n < bytes ? n : bytes);
    }
    return p;
}

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
/* Disable the public GIF declaration before stb processes ONLY_* internally. */
#define STBI_NO_GIF
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_NO_SIMD
#define STBI_MAX_DIMENSIONS 20480
#define STB_IMAGE_STATIC
#define STBIDEF static inline
#define STBI_MALLOC(n) ifn_media_allocate(n)
#define STBI_REALLOC(p, n) ifn_media_reallocate(p, n)
#define STBI_FREE(p) ((void)(p))
#define STBI_ASSERT(x) ((void)0)
#define STB_IMAGE_IMPLEMENTATION
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
struct ifn_media_image {
    ifn_infer_allocator allocator;
    size_t bytes, cells, arena_bytes;
    int width, height;
    void *arena;
    unsigned char *pixels;
    unsigned char compressed[];
};

static int ifn_media_digit(unsigned char c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

/* Validate the data URL envelope without allocating or inspecting compressed pixels. */
static ifn_status ifn_media_inline(ifn_infer_bytes input, size_t *offset, int *png_format) {
    if (!input.data || !input.bytes)
        return IFN_INVALID_ARGUMENT;
    if (input.bytes > IFN_MEDIA_URL_MAX)
        return IFN_LIMIT;
    const unsigned char *p = input.data;
    const char *png = "data:image/png;base64,", *jpg = "data:image/jpeg;base64,";
    size_t prefix = 0;
    int is_png = 0;
    if (input.bytes > strlen(png) && !memcmp(p, png, strlen(png))) {
        prefix = strlen(png);
        is_png = 1;
    } else if (input.bytes > strlen(jpg) && !memcmp(p, jpg, strlen(jpg)))
        prefix = strlen(jpg);
    else
        return input.bytes >= 5 && !memcmp(p, "data:", 5) ? IFN_UNSUPPORTED : IFN_INVALID_ARGUMENT;
    size_t n = (size_t)input.bytes - prefix;
    p += prefix;
    if (!n || n % 4)
        return IFN_FORMAT;
    *offset = prefix;
    *png_format = is_png;
    return IFN_OK;
}

ifn_status ifn_media_image_envelope(ifn_infer_bytes input) {
    size_t offset;
    int png;
    return ifn_media_inline(input, &offset, &png);
}

ifn_status ifn_media_image_open(ifn_infer_allocator a, ifn_infer_bytes input, size_t limit,
                                ifn_media_image **out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = NULL;
    if (!a.allocate || !a.release || !input.data || !input.bytes || !limit ||
        limit > IFN_INFER_VISION_MAX_CELLS)
        return IFN_INVALID_ARGUMENT;
    size_t prefix;
    int is_png;
    ifn_status envelope = ifn_media_inline(input, &prefix, &is_png);
    if (envelope)
        return envelope;
    const unsigned char *p = (const unsigned char *)input.data + prefix;
    size_t n = (size_t)input.bytes - prefix;
    size_t bytes = n / 4 * 3;
    if (p[n - 1] == '=')
        --bytes;
    if (p[n - 2] == '=')
        --bytes;
    if (bytes < 3)
        return IFN_FORMAT;
    ifn_media_image *image = a.allocate(a.context, sizeof *image + bytes);
    if (!image)
        return IFN_OUT_OF_MEMORY;
    memset(image, 0, sizeof *image);
    image->allocator = a;
    image->bytes = bytes;
    size_t used = 0;
    ifn_status status = IFN_OK;
    for (size_t i = 0; i < n; i += 4) {
        int x = ifn_media_digit(p[i]), y = ifn_media_digit(p[i + 1]);
        int z = p[i + 2] == '=' ? 0 : ifn_media_digit(p[i + 2]);
        int w = p[i + 3] == '=' ? 0 : ifn_media_digit(p[i + 3]);
        int pad = (p[i + 2] == '=') + (p[i + 3] == '=');
        if (x < 0 || y < 0 || z < 0 || w < 0 || (pad && i + 4 != n) ||
            (p[i + 2] == '=' && p[i + 3] != '=') || (pad == 2 && (y & 15)) ||
            (pad == 1 && (z & 3))) {
            status = IFN_FORMAT;
            break;
        }
        uint32_t v = ((uint32_t)x << 18) | ((uint32_t)y << 12) | ((uint32_t)z << 6) | (uint32_t)w;
        image->compressed[used++] = (unsigned char)(v >> 16);
        if (p[i + 2] != '=')
            image->compressed[used++] = (unsigned char)(v >> 8);
        if (p[i + 3] != '=')
            image->compressed[used++] = (unsigned char)v;
    }
    if (status || used != bytes) {
        ifn_media_image_close(image);
        return IFN_FORMAT;
    }
    static const unsigned char signature[] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (is_png) {
        if (bytes < 33 || memcmp(image->compressed, signature, 8) ||
            memcmp(image->compressed + 12, "IHDR", 4))
            status = IFN_FORMAT;
        else if (image->compressed[24] != 8 ||
                 (image->compressed[25] != 2 && image->compressed[25] != 6))
            status = IFN_UNSUPPORTED;
    } else if (image->compressed[0] != 255 || image->compressed[1] != 216)
        status = IFN_FORMAT;
    if (!status) {
        union {
            max_align_t alignment;
            unsigned char bytes[65536];
        } scratch;

        ifn_media_arena arena = {scratch.bytes, 0, sizeof scratch.bytes, 0};
        ifn_media_arena *previous = ifn_media_current;
        ifn_media_current = &arena;
        int components = 0;
        int ok = stbi_info_from_memory(image->compressed, (int)bytes, &image->width, &image->height,
                                       &components);
        ifn_media_current = previous;
        if (!ok || image->width <= 0 || image->height <= 0)
            status = arena.exhausted ? IFN_LIMIT : IFN_FORMAT;
        else if (components != 3 && (components != 4 || !is_png))
            status = IFN_UNSUPPORTED;
        else {
            ifn_vision_plan plan = {0};
            status = ifn_vision_plan_dimensions((size_t)image->width, (size_t)image->height, limit,
                                                &plan);
            image->cells = plan.tokens;
            /* Preserve the small-image budget. Larger images need room for
             * inflate scratch and intermediate RGB/RGBA buffers as well as output. */
            image->arena_bytes = IFN_MEDIA_ARENA;
            if (plan.tokens > IFN_INFER_VISION_DEFAULT_CELLS)
                image->arena_bytes += plan.tokens * 24u * 1024u;
        }
    }
    if (status) {
        ifn_media_image_close(image);
        return status;
    }
    *out = image;
    return IFN_OK;
}

size_t ifn_media_image_tokens(const ifn_media_image *p) {
    return p ? p->cells : 0;
}

size_t ifn_media_image_reservation(const ifn_media_image *p, size_t width) {
    if (!p || !width || width > SIZE_MAX / sizeof(float) - 4800)
        return 0;
    /* Open bounds the compressed input and decoder arena independently. */
    size_t fixed = sizeof *p + p->bytes + p->arena_bytes + 256;
    size_t per_cell = (4800 + width) * sizeof(float);
    return p->cells > (SIZE_MAX - fixed) / per_cell ? 0 : fixed + p->cells * per_cell;
}

ifn_status ifn_media_image_decode(ifn_media_image *p) {
    if (!p)
        return IFN_INVALID_ARGUMENT;
    if (p->pixels)
        return IFN_OK;
    if (p->arena)
        return IFN_INFER_INVALID_STATE;
    p->arena = p->allocator.allocate(p->allocator.context, p->arena_bytes);
    if (!p->arena)
        return IFN_OUT_OF_MEMORY;
    ifn_media_arena arena = {p->arena, 0, p->arena_bytes, 0};
    ifn_media_arena *previous = ifn_media_current;
    ifn_media_current = &arena;
    int w = 0, h = 0, components = 0;
    unsigned char *pixels =
        stbi_load_from_memory(p->compressed, (int)p->bytes, &w, &h, &components, 4);
    ifn_media_current = previous;
    if (!pixels)
        return arena.exhausted ? IFN_LIMIT : IFN_FORMAT;
    if (w != p->width || h != p->height || (components != 3 && components != 4))
        return IFN_FORMAT;
    p->pixels = pixels;
    return IFN_OK;
}

ifn_status ifn_media_image_pixels(const ifn_media_image *p, ifn_infer_image_v1 *out) {
    if (!p || !out || !p->pixels)
        return IFN_INFER_NOT_READY;
    IFN_INFER_INIT(*out);
    out->width = (uint32_t)p->width;
    out->height = (uint32_t)p->height;
    out->row_stride = (uint64_t)p->width * 4;
    out->pixel_format = IFN_INFER_IMAGE_RGBA8;
    out->pixels = (ifn_infer_bytes){p->pixels, (uint64_t)p->width * (uint64_t)p->height * 4};
    return IFN_OK;
}

void ifn_media_image_close(ifn_media_image *p) {
    if (p) {
        ifn_infer_allocator a = p->allocator;
        if (p->arena)
            a.release(a.context, p->arena);
        a.release(a.context, p);
    }
}
