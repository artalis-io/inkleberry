/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_CPU_OPERATORS_H
#define IFN_CPU_OPERATORS_H
#include "simd.h"
#include "weights.h"

/* Borrowed operands and caller-owned scratch. Callers select dimensions,
 * activation order and expert count before entering these operations. */
ifn_status ifn_cpu_linear(ifn_cpu_bf16_dot_fn dot, const uint8_t *, size_t rows, const float *,
                          size_t cols, float *);
float ifn_cpu_dot(const float *, const float *, size_t);
float ifn_cpu_sigmoid(float);
/* Each input row has already undergone gain-free RMS normalization. */
ifn_status ifn_cpu_depth_normalized(const uint8_t *, const float *const *, size_t, size_t, float,
                                    float *, float *, float *);
/* Scores may alias logits. Ranks are separate scratch. Correction biases
 * affect selection only. The caller owns normalization and output scaling. */
ifn_status ifn_cpu_route_sigmoid(const uint8_t *bias, const float *logits, size_t experts,
                                 size_t count, float *scores, float *ranks, size_t *chosen,
                                 float *sum);
void ifn_cpu_route_select(float *, size_t, size_t, size_t *);
ifn_status ifn_cpu_expert_project(ifn_cpu_nvfp4_fn, const ifn_cpu_expert_view *,
                                  const ifn_cpu_expert_view *, size_t, const float *, size_t,
                                  size_t, float *, float *);
ifn_status ifn_cpu_rmsnorm(const float *input, const uint8_t *gain, size_t count, float *out);

/* Four channel-major BF16 taps, oldest first. History holds three width-sized
 * slots, private to one lane and visit. Call at consecutive positions,
 * starting at zero. History, input and output are disjoint. On failure only
 * output may be partially written. */
ifn_status ifn_cpu_static_conv(const uint8_t *taps, size_t tap_bytes, float *history,
                               size_t history_count, const float *input, size_t width,
                               size_t position, float *out);
#endif
