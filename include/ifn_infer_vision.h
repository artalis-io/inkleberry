/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_VISION_H
#define IFN_INFER_VISION_H
#include "ifn_infer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Namespace-qualified additive ABI. No codec, path, URL, device pointer or HTTP types. */
#define IFN_INFER_CAP_IMAGE_INPUT (UINT64_C(1) << 11)
#define IFN_INFER_EXT_VISION_API UINT64_C(8)
#define IFN_INFER_EXT_IMAGE_INPUT UINT64_C(9)
#define IFN_INFER_EXT_VISION_MODEL UINT64_C(4)
#define IFN_INFER_VISION_FP32_V1 "inkling2-vision-fp32-v1"
#define IFN_INFER_VISION_PROCESSOR_V1 "inkling2-rgb-rgba-v1"

#define IFN_INFER_VISION_DEFAULT_CELLS 512u
#define IFN_INFER_VISION_MAX_CELLS 5184u

enum { IFN_INFER_IMAGE_RGB8 = 3, IFN_INFER_IMAGE_RGBA8 = 4 };

typedef struct {
    ifn_infer_in hdr;
    uint32_t width, height, pixel_format, reserved;
    uint64_t row_stride;
    ifn_infer_bytes pixels;
} ifn_infer_image_v1;

typedef struct {
    ifn_infer_in hdr;
    uint64_t first_token, token_count;
    uint32_t image_index, reserved;
} ifn_infer_image_span_v1;

typedef struct {
    ifn_infer_in hdr;
    ifn_infer_array images, spans;
} ifn_infer_image_input_v1;

typedef struct {
    ifn_infer_in hdr;
    uint64_t max_image_tokens;
    uint32_t max_images, reserved;
    ifn_infer_bytes numerical_profile, processor_profile;
    ifn_infer_bytes config_sha256, processor_sha256, template_sha256;
} ifn_infer_vision_model_v1;

typedef struct {
    ifn_infer_out hdr;
    uint64_t max_image_tokens, context_tokens;
    uint32_t enabled, max_images, pixel_formats, reserved;
    ifn_infer_bytes numerical_profile, processor_profile;
} ifn_infer_vision_capabilities_v1;

typedef struct {
    ifn_infer_out hdr;
    uint64_t image_tokens, prompt_tokens, canonical_pixel_bytes;
    uint64_t additional_owned_host_bytes, unknown_fields;
} ifn_infer_vision_plan_v1;

/* Enable explicitly with the model extension. Accepts one image by default or two with
 * max_images=2. Raw-token prompt, eager AR, bounded aggregate cells, RGB/RGBA
 * top-left oriented host pixels.
 * Spans cover every canonical placeholder and nothing else. Creation owns a
 * canonical copy before returning; all caller buffers may then be released.
 * Existing create/run/cancel/progress/result/close and terminal ownership apply.
 * Planning is CPU-only, allocation-free and does not dereference pixel contents.
 * Capabilities/plan serialize on the session; callbacks must not reenter it.
 * No graphs, prefix reuse, batches or speculation on image requests. These
 * restrictions never silently alter a text request's numerical profile. */
typedef struct {
    uint32_t struct_size, version, reserved[2];
    ifn_status(IFN_INFER_CALL *defaults)(ifn_infer_vision_model_v1 *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *capabilities)(ifn_infer_session *,
                                             ifn_infer_vision_capabilities_v1 *,
                                             ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *plan)(ifn_infer_session *, const ifn_infer_input_v1 *,
                                     const ifn_infer_request_config_v1 *,
                                     ifn_infer_vision_plan_v1 *, ifn_infer_error_v1 *);
} ifn_infer_vision_api_v1;
#ifdef __cplusplus
}
#endif
#endif
