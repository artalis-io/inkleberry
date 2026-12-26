/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serve_tokenizer.h"
#include "ifn_infer_batch.h"

/* Resolve once at startup. A missing batch profile disables throughput.
 * A non-null aggregate ID requires provider-side checkpoint verification. */
static const ifn_serve_model ifn_mini = {.adapter = &ifn_serve_inkling,
                                         .alias = "inkling-mini",
                                         .packaged = true,
                                         .batch_request = true};
static const ifn_serve_model ifn_small = {.adapter = &ifn_serve_inkling,
                                          .alias = "inkling-small",
                                          .aggregate_id = "Inkling-2-Small",
                                          .cli_gateway = true,
                                          .require_auth = true};

static const ifn_serve_profile ifn_profiles[] = {
    {.name = "ar",
     .model = &ifn_mini,
     .batch_profile = IFN_INFER_BATCH_PROFILE_MMA_V1,
     .latency = true,
     .vision = true,
     .vision_execution = "fp8-eager",
     .refill = true,
     .slices = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "fixed",
     .model = &ifn_mini,
     .mtp_weight_profile = "nvfp4-mtp",
     .draft_tokens = 4,
     .latency = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "adaptive",
     .model = &ifn_mini,
     .mtp_weight_profile = "nvfp4-mtp",
     .draft_tokens = 7,
     .adaptive = true,
     .latency = true,
     .tools = true,
     .prefix_cache = true},
    {.name = "mtp1",
     .model = &ifn_mini,
     .batch_profile = IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1,
     .mtp_weight_profile = "nvfp4-mtp",
     .tools = true},
    {.name = "small-vision",
     .model = &ifn_small,
     .latency = true,
     .vision = true,
     .required_vision_profile = "small-vision-native-fp32-v1",
     .max_context = 8704,
     .max_cells = 512},
    {.name = "small",
     .model = &ifn_small,
     .batch_profile = "small-bf16-nvfp4x4-review-v1",
     .max_context = 8704,
     .refill = true,
     .require_refill = true}};

const ifn_serve_profile *ifn_serve_profiles(size_t *count) {
    *count = sizeof ifn_profiles / sizeof ifn_profiles[0];
    return ifn_profiles;
}
