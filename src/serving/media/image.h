/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_MEDIA_IMAGE_H
#define IFN_MEDIA_IMAGE_H
#include <ifn_infer_vision.h>
typedef struct ifn_media_image ifn_media_image;
/* Inline PNG/JPEG only. Open copies compressed bytes and probes bounded metadata;
 * full decoding belongs to the worker. No URL fetch, files or GPU operations. */
ifn_status ifn_media_image_envelope(ifn_infer_bytes);
ifn_status ifn_media_image_open(ifn_infer_allocator, ifn_infer_bytes, size_t, ifn_media_image **);
size_t ifn_media_image_tokens(const ifn_media_image *);
size_t ifn_media_image_reservation(const ifn_media_image *, size_t feature_width);
ifn_status ifn_media_image_decode(ifn_media_image *);
ifn_status ifn_media_image_pixels(const ifn_media_image *, ifn_infer_image_v1 *);
void ifn_media_image_close(ifn_media_image *);
#endif
