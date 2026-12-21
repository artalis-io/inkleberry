/* SPDX-License-Identifier: Apache-2.0 */
/* Private links to the fixed, experimental Small CUDA and staging libraries. */
#ifndef IFN_SMALL_DEVICE_H
#define IFN_SMALL_DEVICE_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int ids[8];
    float coefficients[8];
    unsigned missing;
} ifn_small_route;

typedef struct {
    const void *addresses[4];
    float scale[2];
    int nv;
} ifn_small_descriptor;

typedef int ifn_small_post(void *, int, int, int, const uint8_t *, int, const float *, float *,
                           void *);
int ifn_small_cuda_mlp_post(void *, int, int, int, const uint8_t *, int, const float *, float *,
                            void *);
struct ifn_small_frames;
int ifn_small_frames_length(struct ifn_small_frames *, int);
size_t ifn_small_gate_pinned(const void *);
int ifn_small_sequence_abort(void *, int, int, int);
int ifn_small_sequence_reset(void *, int);
int ifn_small_cuda_sequence_create_range(int, int, int, int, int, void **);
int ifn_small_cuda_sequence_destroy(void *);
int ifn_small_cuda_attention_post(void *);
int ifn_small_cuda_dense_bind_constants(void *, void **);
int ifn_small_cuda_dense_release(void **);
int ifn_small_cuda_attention_step(void *, const uint8_t *const *, const float *const *, int, int,
                                  float *);
int ifn_small_cuda_attention_device_rows(void *, const uint8_t *const *, const float *const *, int,
                                         int, float *, int);
int ifn_small_cuda_expert_create(int, void **);
int ifn_small_cuda_expert_destroy(void *);
int ifn_small_cuda_routes_enable(void *);
int ifn_small_cuda_prompt_reuse(void *, int);
int ifn_small_cuda_fixed_algorithm(void *, int);
int ifn_small_cuda_head(void *, const uint8_t *, size_t, const float *, float *);
int ifn_small_cuda_prompt_device_routes(void *, int, const uint8_t *, const uint8_t *,
                                        const float *, ifn_small_route *, int);
int ifn_small_cuda_ep_begin(void *, void *, const uint8_t *);
const int *ifn_small_cuda_ep_picks(void *, int, int);
int ifn_small_cuda_ep_join(void *, void *);
int ifn_small_cuda_prompt_device_post(void *, int, const int *, float *, int, ifn_small_post *,
                                      void *, int, const uint8_t *);
int ifn_small_cuda_solo_stripe(void *, void *, int, const uint8_t *, const uint8_t *, const float *,
                               ifn_small_route *, const uint8_t *);
int ifn_small_cuda_finish_stripes(void *, void *, int, float *, int, ifn_small_post *, void *, int,
                                  const uint8_t *);
int ifn_small_cuda_prompt_abort(void *);
int ifn_small_cuda_scan_overwrite(void *, void *, size_t, const void *const *, const size_t *,
                                  size_t);
int ifn_small_cuda_scan_drain(void *);
int ifn_small_cuda_route_update(void *, int, int, const ifn_small_descriptor *);
int ifn_small_cuda_maya_tc_picks(void *, unsigned long long *);
int ifn_stage_open(void **, const int *);
int ifn_stage_reserve(void *, int, size_t);
#ifdef IFN_SMALL_PAIR_ROWS
#include <cuda_runtime_api.h>
int ifn_stage_pack(void *, int, size_t, const void *const *, const size_t *, const void **,
                   cudaEvent_t *, double *);
int ifn_small_cuda_scan_packed(void *, void *, const void *, size_t, cudaEvent_t);
#endif
int ifn_stage_close(void *);
int ifn_stage_upload(void *, int, size_t, const void *const *, const size_t *, void **);
#endif
