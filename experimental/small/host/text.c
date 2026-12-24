/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Canonical mixed-row pilot implementation. The archived driver and
 * row-dots generator remain independent reproduction fixtures. */
#include "cpu/small_attention.h"
#include "inkling2_small_handoff.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if (defined(IFN_SMALL_PAIR_ROWS) || defined(IFN_SMALL_VERIFY_ROWS)) && !defined(IFN_SMALL_PARALLEL_ROWS)
#error "Two-row teams require IFN_SMALL_PARALLEL_ROWS"
#endif
#ifdef IFN_SMALL_PARALLEL_ROWS
#ifndef _OPENMP
#error "IFN_SMALL_PARALLEL_ROWS requires OpenMP"
#endif
#include <omp.h>

// Up to two pipeline owners can each prepare one tile. Avoid implicitly
// creating a machine-sized team on hosts without OMP_NUM_THREADS set.
#ifndef IFN_SMALL_ROW_LIMIT
#define IFN_SMALL_ROW_LIMIT 4
#endif
_Static_assert(IFN_SMALL_ROW_LIMIT >= 1 && IFN_SMALL_ROW_LIMIT <= 8, "Small row team size");

static int ifn_small_row_threads(void) {
    const int limit = omp_get_max_threads();
    return limit < IFN_SMALL_ROW_LIMIT ? limit : IFN_SMALL_ROW_LIMIT;
}
#endif

_Static_assert((int)IFN_SMALL_WIDTH == (int)IFN_SMALL_MODEL_HIDDEN, "Small hidden width");

enum {
    IFN_SMALL_INTERMEDIATE = IFN_SMALL_MODEL_INTERMEDIATE,
    IFN_SMALL_VOCAB = IFN_SMALL_MODEL_VOCAB,
    IFN_SMALL_MAX_CONTEXT = 1024,
    IFN_SMALL_EXPERTS = IFN_SMALL_MODEL_EXPERTS,
    IFN_SMALL_TOP = IFN_SMALL_MODEL_TOP,
    IFN_SMALL_LAYER_WEIGHTS = IFN_SMALL_MODEL_LAYER_WEIGHTS
};

ifn_status ifn_small_probe_route(const uint8_t *, const uint8_t *, const float *, float *, size_t *,
                                 float *);

ifn_status ifn_small_probe_rank(const uint8_t *, const float *, size_t *, float *);

typedef struct {
    ifn_cpu_attention_state attention;
    float attn_conv[3 * IFN_SMALL_WIDTH];
    float mlp_conv[3 * IFN_SMALL_WIDTH];
} ifn_small_history;

typedef struct {
    ifn_small_history *history;
    float *kv;
    size_t first, end;
} ifn_small_stage;

// A grouped result includes the sequence convolution. A miss returns
// only the ordered route and leaves the ordinary scalar path responsible.
typedef ifn_status (*ifn_small_decode_post_fn)(void *, size_t, const uint8_t *, const uint8_t *,
                                              const float *, size_t *, float *, float *, int *,
                                              const uint8_t *, size_t);
typedef ifn_status (*ifn_small_prompt_post_fn)(void *, size_t, const uint8_t *, const uint8_t *,
                                                float *, size_t, const uint8_t *, size_t);
typedef ifn_status (*ifn_small_prompt_moe_fn)(void *, size_t, const uint8_t *, const uint8_t *,
                                               float *, size_t);

typedef struct {
    ifn_small_stage stages[2];
    ifn_small_prompt_moe_fn prompt_moe;
    ifn_small_prompt_post_fn prompt_post;
    ifn_small_decode_post_fn decode_post;
    const ifn_cpu_profile *profile;
    size_t capacity, position, committed;
    bool failed, device_attention, attention_post;
    float *taps;
#ifdef IFN_SMALL_RESIDENT_FRAMES
    struct ifn_small_frames *resident;
#endif
    float *attention_rows;
    size_t attention_capacity;
#ifdef IFN_SMALL_VISION_PROBE
    /* Borrowed only for one singleton prefill in the qualification build. */
    ifn_status (*image_rows)(void *, ifn_small_frame *, size_t);
    void *image_context;
#endif
} ifn_small_text_lane;

typedef struct {
    const uint8_t *embed_row, *embed_norm, *final_query, *final_norm, *unembed;
} ifn_small_text_weights;

typedef ifn_status (*ifn_small_load_layer_fn)(void *, size_t, const uint8_t **);
typedef ifn_status (*ifn_small_load_expert_fn)(void *, size_t, size_t, ifn_cpu_expert_view *);
typedef ifn_status (*ifn_small_project_expert_fn)(void *, const ifn_cpu_expert_view *,
                                                  const float *, float *);

typedef ifn_status (*ifn_small_attention_fn)(void *, const uint8_t *const *, const float *const *,
                                             size_t, size_t, float *);
typedef ifn_status (*ifn_small_attention_rows_fn)(void *, const uint8_t *const *, const float *const *,
                                                  size_t, size_t, float *, size_t);
typedef ifn_status (*ifn_small_conv_fn)(void *, const uint8_t *, const float *, size_t, size_t,
                                        size_t, float *);

typedef ifn_status (*ifn_small_routed_fn)(void *, size_t, size_t, const float *, float *);
typedef ifn_status (*ifn_small_resident_group_fn)(void *, size_t, const size_t *, const float *,
                                                   const float *, float *, int *);
typedef ifn_status (*ifn_small_device_route_fn)(void *, size_t, const uint8_t *, const uint8_t *,
                                                 const float *, float *, size_t *, float *,
                                                 float *, int *);
typedef ifn_status (*ifn_small_head_fn)(void *, const uint8_t *, size_t, const float *, float *);
typedef ifn_status (*ifn_small_handoff_fn)(void *, const void *, void *, size_t);

typedef struct {
    ifn_small_project_expert_fn expert;
    ifn_cpu_attention_linear_fn linear;
    ifn_small_attention_fn attention;
    ifn_small_conv_fn convolution;
    ifn_small_routed_fn routed;
    ifn_small_head_fn head;
    ifn_small_handoff_fn handoff;
    ifn_small_resident_group_fn resident_group;
    ifn_small_device_route_fn device_route;
    ifn_small_attention_rows_fn attention_rows;
} ifn_small_projection_ops;

typedef ifn_status (*ifn_small_observe_fn)(void *, const float *, const float *, const size_t *,
                                           const float *, size_t);

static bool ifn_small_stage_init(ifn_small_stage *stage, size_t first, size_t end, size_t capacity,
                                 bool device_attention) {
    const size_t count = end - first, stride = capacity * IFN_SMALL_MODEL_KV;
    stage->first = first;
    stage->end = end;
    if (!count || device_attention)
        return true;
    stage->history = calloc(count, sizeof *stage->history);
    stage->kv = calloc(2 * count * stride, sizeof *stage->kv);
    if (!stage->history || !stage->kv)
        return false;
    for (size_t layer = 0; layer < count; ++layer) {
        ifn_cpu_attention_state *state = &stage->history[layer].attention;
        state->keys = stage->kv + 2 * layer * stride;
        state->values = state->keys + stride;
        state->capacity = capacity;
    }
    return true;
}

#ifdef IFN_SMALL_ATTENTION_TILE
__attribute__((visibility("default"))) int ifn_small_text_attention_tile(void) {
    return IFN_SMALL_ATTENTION_ROWS;
}
#endif

/* Tensor-core GEMM selection depends on the number of rows routed
 * together. Expose the compiled window to the qualification driver. */
__attribute__((visibility("default"))) int ifn_small_text_prompt_rows(void) {
    return IFN_SMALL_PROMPT_ROWS;
}

__attribute__((visibility("default"))) void ifn_small_text_destroy(ifn_small_text_lane *lane) {
    if (!lane)
        return;
    for (size_t i = 0; i < 2; ++i) {
        free(lane->stages[i].kv);
        free(lane->stages[i].history);
    }
    free(lane->attention_rows);
    free(lane);
}

__attribute__((visibility("default"))) ifn_small_text_lane *
ifn_small_text_create(size_t capacity, const char *profile_name, size_t cut,
                      bool device_attention) {
    if (!profile_name || !capacity || capacity > (device_attention ? IFN_SMALL_MAX_DEVICE_CONTEXT : IFN_SMALL_MAX_CONTEXT) ||
        !cut ||
        cut > IFN_SMALL_LAYERS || cut % IFN_SMALL_BLOCK)
        return NULL;
    const ifn_cpu_profile *profile = ifn_cpu_profile_find(profile_name, strlen(profile_name));
    if (!profile)
        return NULL;
    ifn_small_text_lane *lane = calloc(1, sizeof *lane);
    if (!lane)
        return NULL;
    if (!ifn_small_stage_init(&lane->stages[0], 0, cut, capacity, device_attention) ||
        !ifn_small_stage_init(&lane->stages[1], cut, IFN_SMALL_LAYERS, capacity,
                              device_attention)) {
        ifn_small_text_destroy(lane);
        return NULL;
    }
    lane->capacity = capacity;
    lane->profile = profile;
    lane->device_attention = device_attention;
    return lane;
}

// The device callback returns the post-convolution row. Keep this
// contract fixed across scalar, temporal and paired visits of a lane.
__attribute__((visibility("default"))) ifn_small_text_lane *
ifn_small_text_create_post(size_t capacity, const char *profile_name, size_t cut) {
    ifn_small_text_lane *lane = ifn_small_text_create(capacity, profile_name, cut, true);
    if (lane)
        lane->attention_post = true;
    return lane;
}

#include "inkling2_small_frame_gain.h"
__attribute__((target("avx512f")))
static void ifn_small_frame_mix(float *out, const float *const *rows,
                                const float *scores, float total, size_t count) {
    _Static_assert(IFN_SMALL_WIDTH % 64 == 0, "Complete depth vectors");
    float weights[IFN_SMALL_BLOCKS + 1];
    for (size_t k = 0; k < count; ++k)
        weights[k] = scores[k] / total;
    for (size_t d = 0; d < IFN_SMALL_WIDTH; d += 64) {
        __m512 sum[4] = {0};
        for (size_t k = 0; k < count; ++k) {
            const __m512 w = _mm512_set1_ps(weights[k]);
            for (size_t j = 0; j < 4; ++j) {
                const __m512 x = _mm512_loadu_ps(rows[k] + d + j * 16);
                sum[j] = _mm512_add_ps(sum[j], _mm512_mul_ps(w, x));
            }
        }
        for (size_t j = 0; j < 4; ++j)
            _mm512_storeu_ps(out + d + j * 16, sum[j]);
    }
}


static ifn_status ifn_small_depth(const uint8_t *query, const float *const *states, size_t count,
                                  float *out) {
    // Archived rows are immutable. Only the live residual needs normalization.
    float live[IFN_SMALL_WIDTH], scores[IFN_SMALL_BLOCKS + 1], decoded[IFN_SMALL_WIDTH];
    const float *rows[IFN_SMALL_BLOCKS + 1];
    if (!count || count > IFN_SMALL_BLOCKS + 1)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_small_frame_gain(states[count - 1], NULL, IFN_SMALL_WIDTH, live);
    if (status)
        return status;
    for (size_t i = 0; i + 1 < count; ++i)
        rows[i] = states[i];
    rows[count - 1] = live;
#ifdef IFN_SMALL_ROW_DOTS
    const float scale = 1.0f / sqrtf(IFN_SMALL_WIDTH);
    (void)decoded;
    memset(scores, 0, sizeof scores);
    switch (count) {
    case 1: {
        float a0=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d];
        }
        scores[0]=a0;
        break;
    }
    case 2: {
        float a0=0; float a1=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d];
        }
        scores[0]=a0; scores[1]=a1;
        break;
    }
    case 3: {
        float a0=0; float a1=0; float a2=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2;
        break;
    }
    case 4: {
        float a0=0; float a1=0; float a2=0; float a3=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3;
        break;
    }
    case 5: {
        float a0=0; float a1=0; float a2=0; float a3=0; float a4=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d]; a4+=q*rows[4][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3; scores[4]=a4;
        break;
    }
    case 6: {
        float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d]; a4+=q*rows[4][d]; a5+=q*rows[5][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3; scores[4]=a4; scores[5]=a5;
        break;
    }
    case 7: {
        float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0; float a6=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d]; a4+=q*rows[4][d]; a5+=q*rows[5][d]; a6+=q*rows[6][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3; scores[4]=a4; scores[5]=a5; scores[6]=a6;
        break;
    }
    case 8: {
        float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0; float a6=0; float a7=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d]; a4+=q*rows[4][d]; a5+=q*rows[5][d]; a6+=q*rows[6][d]; a7+=q*rows[7][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3; scores[4]=a4; scores[5]=a5; scores[6]=a6; scores[7]=a7;
        break;
    }
    case 9: {
        float a0=0; float a1=0; float a2=0; float a3=0; float a4=0; float a5=0; float a6=0; float a7=0; float a8=0;
        for (size_t d=0; d<IFN_SMALL_WIDTH; ++d) {
            float q;
            memcpy(&q, query+4*d, 4);
            if (!isfinite(q)) return IFN_FORMAT;
            a0+=q*rows[0][d]; a1+=q*rows[1][d]; a2+=q*rows[2][d]; a3+=q*rows[3][d]; a4+=q*rows[4][d]; a5+=q*rows[5][d]; a6+=q*rows[6][d]; a7+=q*rows[7][d]; a8+=q*rows[8][d];
        }
        scores[0]=a0; scores[1]=a1; scores[2]=a2; scores[3]=a3; scores[4]=a4; scores[5]=a5; scores[6]=a6; scores[7]=a7; scores[8]=a8;
        break;
    }
    default: return IFN_INVALID_ARGUMENT;
    }
    float max=-INFINITY,total=0;
    for(size_t k=0;k<count;++k) {
        scores[k]*=scale;
        max=fmaxf(max,scores[k]);
    }
    for(size_t k=0;k<count;++k) {
        scores[k]=expf(scores[k]-max);
        total+=scores[k];
    }
    ifn_small_frame_mix(out, rows, scores, total, count);
    return IFN_OK;
#else
    return ifn_cpu_depth_normalized(query, rows, count, IFN_SMALL_WIDTH,
                                    1.0f / sqrtf(IFN_SMALL_WIDTH), scores, decoded, out);
#endif
}

static ifn_status ifn_small_attention_inputs(const uint8_t *const *w, size_t index,
                                              const ifn_small_frame *frame, float *out,
                                              size_t stride) {
    const size_t blocks = (index + IFN_SMALL_BLOCK - 1) / IFN_SMALL_BLOCK;
    const float *depth[IFN_SMALL_BLOCKS + 1];
    for (size_t i = 0; i < blocks; ++i)
        depth[i] = frame->normalized_blocks[i];
    depth[blocks] = frame->hidden;
    for (size_t i = 0; i < (w[12] ? 3u : 1u); ++i) {
        float *input = out + i * stride;
        ifn_status status = IFN_OK;
        if (w[14])
            status = ifn_small_depth(w[14] + 4 * i * IFN_SMALL_WIDTH, depth, blocks + 1, input);
        else
            memcpy(input, frame->hidden, sizeof frame->hidden);
        if (!status)
            status = ifn_small_frame_gain(input, w[15 + i], IFN_SMALL_WIDTH, input);
        if (status)
            return status;
    }
    return IFN_OK;
}

// Row-private work. No CUDA, shared history or callbacks.
static ifn_status ifn_small_mlp_input(const uint8_t *const *w, size_t index,
                                      ifn_small_frame *frame, float *residual, float *mlp) {
    const size_t blocks = index / IFN_SMALL_BLOCK + 1;
    if (index % IFN_SMALL_BLOCK == 0) {
        ifn_status status = ifn_small_frame_gain(frame->hidden, NULL, IFN_SMALL_WIDTH,
                                           frame->normalized_blocks[blocks - 1]);
        if (status)
            return status;
    } else {
        for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
            residual[i] += frame->hidden[i];
    }
    const float *depth[IFN_SMALL_BLOCKS + 1];
    for (size_t i = 0; i < blocks; ++i)
        depth[i] = frame->normalized_blocks[i];
    depth[blocks] = residual;
    ifn_status status = ifn_small_depth(w[19], depth, blocks + 1, mlp);
    return status ? status : ifn_small_frame_gain(mlp, w[20], IFN_SMALL_WIDTH, mlp);
}

static ifn_status ifn_small_layer_forward(ifn_small_text_lane *lane, ifn_small_history *history,
                                          size_t index, size_t position,
                                          const uint8_t *const w[IFN_SMALL_LAYER_WEIGHTS],
                                          ifn_small_frame *frame, float *prepared,
                                          ifn_small_load_expert_fn load_expert,
                                          const ifn_small_projection_ops *ops,
                                          ifn_small_observe_fn observe, void *ctx) {
    float *hidden = frame->hidden;
    const ifn_cpu_attention_weights layer = {
        .q = w[0],
        .k = w[1],
        .v = w[2],
        .relative = w[3],
        .gate = w[4],
        .sink = w[5],
        .o = w[6],
        .q_scale = w[7],
        .rel_scale = w[8],
        .bias_table = w[9],
        .key_taps = w[10],
        .value_taps = w[11],
        .key_dynamic = w[12],
        .value_dynamic = w[13],
    };
    const uint8_t *attn_taps = w[18], *mlp_taps = w[21], *router_weights = w[22];
    const float *inputs[3];
    float attention[3 * IFN_SMALL_WIDTH], projected[IFN_SMALL_WIDTH], residual[IFN_SMALL_WIDTH];
    float scores[IFN_SMALL_MAX_CONTEXT];
    if (!prepared) {
        ifn_status status = ifn_small_attention_inputs(w, index, frame, attention, IFN_SMALL_WIDTH);
        if (status)
            return status;
        for (size_t i = 0; i < 3; ++i)
            inputs[i] = attention + (layer.key_dynamic ? i * IFN_SMALL_WIDTH : 0);
    }
    ifn_status status;
    if (lane->attention_post) {
        if (prepared) {
            memcpy(residual, prepared, sizeof residual);
            status = IFN_OK;
        } else {
            status = ops->attention(ctx, w, inputs, index, position, residual);
        }
    } else if (lane->device_attention) {
        if (!prepared) {
            status = ops->attention(ctx, w, inputs, index, position, projected);
            if (status)
                return status;
            prepared = projected;
        }
        status = ops->convolution(ctx, attn_taps, prepared, index, position, 0, residual);
    } else {
        status =
            ops && ops->linear
                ? ifn_cpu_small_attention_with_linear(ops->linear, ctx, &layer, &history->attention,
                                                      position, inputs, scores, IFN_SMALL_MAX_CONTEXT, projected)
                : ifn_cpu_small_attention(lane->profile->bf16, &layer, &history->attention,
                                          position, inputs, scores, IFN_SMALL_MAX_CONTEXT, projected);
        if (!status)
            status = ifn_cpu_static_conv(attn_taps, 8 * IFN_SMALL_WIDTH, history->attn_conv,
                                         3 * IFN_SMALL_WIDTH, projected, IFN_SMALL_WIDTH, position,
                                         residual);
    }
    if (status)
        return status;
    float *mlp = attention;
    status = ifn_small_mlp_input(w, index, frame, residual, mlp);
    if (status)
        return status;

    if (lane->prompt_moe || lane->prompt_post) {
        // The attention output is dead. Reuse its slot for the normalized
        // expert input, retaining the residual in this row's private frame.
        memcpy(prepared, mlp, sizeof frame->hidden);
        memcpy(hidden, residual, sizeof frame->hidden);
        return IFN_OK;
    }

    float router[IFN_SMALL_EXPERTS], route_weights[IFN_SMALL_TOP];
    size_t expert_ids[IFN_SMALL_TOP];
    int grouped = 0;
    if (lane->decode_post) {
        status = lane->decode_post(ctx, index, router_weights, w[23], mlp, expert_ids,
                                   route_weights, hidden, &grouped, mlp_taps, position);
        if (status)
            return status;
        if (grouped) {
            for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
                hidden[i] += residual[i];
            return IFN_OK;
        }
    } else if (ops && ops->device_route) {
        status = ops->device_route(ctx, index, router_weights, w[23], mlp,
                                   observe ? router : NULL, expert_ids, route_weights,
                                   projected, &grouped);
        if (status)
            return status;
    } else {
        if (ops && ops->linear) {
            status = ops->linear(ctx, router_weights, IFN_SMALL_EXPERTS, mlp, IFN_SMALL_WIDTH, router);
            if (!status)
                status = ifn_small_probe_rank(w[23], router, expert_ids, route_weights);
        } else {
            status = ifn_small_probe_route(router_weights, w[23], mlp, router, expert_ids, route_weights);
        }
        if (status)
            return status;
        for (size_t slot = 0; slot < IFN_SMALL_TOP; ++slot) {
            size_t first = slot;
            for (size_t i = slot + 1; i < IFN_SMALL_TOP; ++i)
                if (expert_ids[i] < expert_ids[first])
                    first = i;
            size_t expert = expert_ids[first];
            expert_ids[first] = expert_ids[slot];
            expert_ids[slot] = expert;
            float weight = route_weights[first];
            route_weights[first] = route_weights[slot];
            route_weights[slot] = weight;
        }
        if (ops && ops->resident_group) {
            status = ops->resident_group(ctx, index, expert_ids, route_weights, mlp, projected, &grouped);
            if (status)
                return status;
        }
    }
    if (!grouped)
        memset(projected, 0, sizeof projected);
    float activation[IFN_SMALL_INTERMEDIATE];
    for (size_t slot = 0; !grouped && slot < IFN_SMALL_TOP; ++slot) {
        const size_t expert = expert_ids[slot];
        const float weight = route_weights[slot];
        float *result = attention + IFN_SMALL_WIDTH;
        if (ops && ops->routed) {
            status = ops->routed(ctx, index, expert, mlp, result);
        } else {
            ifn_cpu_expert_view views[2];
            status = load_expert(ctx, index, expert, views);
            if (!status && ops && ops->expert)
                status = ops->expert(ctx, views, mlp, result);
            else if (!status)
                status = ifn_cpu_expert_project(lane->profile->nvfp4, views, views + 1, 0, mlp,
                                                IFN_SMALL_WIDTH, IFN_SMALL_INTERMEDIATE, activation,
                                                result);
        }
        if (status)
            return status;
        for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
            projected[i] += result[i] * weight;
    }
    if (lane->device_attention)
        status = ops->convolution(ctx, mlp_taps, projected, index, position, 1, hidden);
    else
        status =
            ifn_cpu_static_conv(mlp_taps, 8 * IFN_SMALL_WIDTH, history->mlp_conv,
                                3 * IFN_SMALL_WIDTH, projected, IFN_SMALL_WIDTH, position, hidden);
    if (status)
        return status;
    for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
        hidden[i] += residual[i];
    return observe ? observe(ctx, hidden, router, expert_ids, route_weights, index) : IFN_OK;
}

/* Optional caller-owned tap archive, valid until the lane is destroyed.
 * Only positions below lane->position have committed. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_attach_taps(ifn_small_text_lane *lane, float *rows, size_t elements) {
    if (!lane || !rows || lane->position || lane->failed || lane->taps ||
        elements != lane->capacity * 8 * IFN_SMALL_WIDTH)
        return IFN_INVALID_ARGUMENT;
    lane->taps = rows;
    return IFN_OK;
}

typedef ifn_status (*ifn_small_pair_attention_fn)(void *, const uint8_t *const *,
                                                  const float *const *, size_t, size_t, size_t,
                                                  float *);

// The leader supplies immutable weights, stage caches and shared scratch.
// Only the peer's cursors and stateful callbacks belong to the second row.
typedef struct {
    ifn_small_text_lane *lane;
    ifn_small_pair_attention_fn attention;
    ifn_small_projection_ops ops;
} ifn_small_peer;


#ifdef IFN_SMALL_RESIDENT_FRAMES
#include "inkling2_small_resident.h"
#endif

static ifn_status ifn_small_layer_window(ifn_small_text_lane *lane, ifn_small_stage *stage,
                                         size_t index, const uint8_t *const *weights,
                                         ifn_small_frame *frames, size_t count, size_t base_position,
                                         ifn_small_load_expert_fn load_expert,
                                         const ifn_small_projection_ops *ops,
                                         ifn_small_observe_fn observe, void *ctx,
                                         const ifn_small_peer *peer) {
    ifn_status status;
#ifdef IFN_SMALL_RESIDENT_FRAMES
    if (lane->resident)
        return ifn_small_resident_window(lane, index, weights, frames, count, base_position, ops, ctx);
#endif
    // Two independent decode histories may share the row-private
    // preparation loops. Keep all device calls on the execution owner.
    bool paired_rows = false;
#ifdef IFN_SMALL_PAIR_ROWS
    paired_rows = peer && count == 2 && lane->attention_post && lane->prompt_moe;
#endif
#ifdef IFN_SMALL_VERIFY_ROWS
    // Within a temporal pair only the row-private inputs are independent.
    // Join before attention and expert callbacks advance the shared history.
    if (!peer && count == 2 && base_position && lane->attention_post && lane->prompt_post)
        paired_rows = true;
#endif
#ifdef IFN_SMALL_PARALLEL_ROWS
    const int limit = ifn_small_row_threads();
    const int workers = paired_rows && limit > 2 ? 2 : limit;
#endif
    // Tile the projections independently of the prompt MoE window.
    // Verification and paired decode already fit in a single tile.
    float *prepared = NULL;
    if (count > 1 && ops && ops->attention_rows) {
        prepared = lane->attention_rows + 3 * IFN_SMALL_ATTENTION_ROWS * IFN_SMALL_WIDTH;
        for (size_t start = 0; start < count;) {
            const size_t rows = ifn_small_attention_chunk(count - start);
            const size_t stride = rows * IFN_SMALL_WIDTH;
            float *base = lane->attention_rows;
            const float *inputs[3] = {base, base, base};
            if (weights[12]) {
                inputs[1] += stride;
                inputs[2] += 2 * stride;
            }
            ifn_status errors[IFN_SMALL_ATTENTION_ROWS];
#ifdef IFN_SMALL_PARALLEL_ROWS
#pragma omp parallel for schedule(static) num_threads(workers) if(paired_rows || (rows >= 4 && lane->prompt_post))
#endif
            for (size_t row = 0; row < rows; ++row)
                errors[row] = ifn_small_attention_inputs(weights, index, frames + start + row,
                                                         base + row * IFN_SMALL_WIDTH, stride);
            for (size_t row = 0; row < rows; ++row)
                if (errors[row])
                    return errors[row];
            if (peer)
                status = peer->attention(ctx, weights, inputs, index, base_position,
                                         peer->lane->position, prepared);
            else
                status = ops->attention_rows(ctx, weights, inputs, index, base_position + start,
                                             prepared + start * IFN_SMALL_WIDTH, rows);
            if (status)
                return status;
            start += rows;
        }
    }
    // Save draft inputs before any row updates its hidden state.
    if (lane->taps && IFN_SMALL_GLOBAL_LAYER(index) && index < IFN_SMALL_LAYERS - 1) {
        for (size_t row = 0; row < count; ++row)
            memcpy(lane->taps + ((base_position + row) * 8 + index / 6) * IFN_SMALL_WIDTH,
                   frames[row].hidden, sizeof frames[row].hidden);
    }
    if (prepared && lane->attention_post && (lane->prompt_post || paired_rows)) {
        // Convolution has already run on the device. Only these rows are
        // independent until the stage owner submits the expert window.
        ifn_status errors[IFN_SMALL_PROMPT_ROWS];
#ifdef IFN_SMALL_PARALLEL_ROWS
#pragma omp parallel for schedule(static) num_threads(workers) if(paired_rows || count >= 4)
#endif
        for (size_t row = 0; row < count; ++row) {
            float residual[IFN_SMALL_WIDTH];
            float *input = prepared + row * IFN_SMALL_WIDTH;
            memcpy(residual, input, sizeof residual);
            errors[row] = ifn_small_mlp_input(weights, index, frames + row, residual, input);
            memcpy(frames[row].hidden, residual, sizeof residual);
        }
        for (size_t row = 0; row < count; ++row)
            if (errors[row])
                return errors[row];
    } else {
        for (size_t row = 0; row < count; ++row) {
            ifn_small_frame *frame = frames + row;
            const bool other = peer && row;
            const size_t position = other ? peer->lane->position : base_position + row;
            status = ifn_small_layer_forward(
                lane, stage->history ? &stage->history[index - stage->first] : NULL, index,
                position, weights, frame, prepared ? prepared + row * IFN_SMALL_WIDTH : NULL,
                load_expert, other ? &peer->ops : ops, observe, ctx);
            if (status)
                return status;
        }
    }
    if (lane->prompt_moe || lane->prompt_post) {
        status = lane->prompt_post
            ? lane->prompt_post(ctx, index, weights[22], weights[23], prepared, count,
                                weights[21], base_position)
            : lane->prompt_moe(ctx, index, weights[22], weights[23], prepared, count);
        if (status)
            return status;
        for (size_t row = 0; row < count; ++row) {
            float out[IFN_SMALL_WIDTH];
            const float *result = prepared + row * IFN_SMALL_WIDTH;
            if (!lane->prompt_post) {
                // Independent rows share expert projections only. The second
                // convolution belongs to its own history and position.
                const bool other = peer && row;
                const size_t position = other ? peer->lane->position : base_position + row;
                const ifn_small_projection_ops *owner = other ? &peer->ops : ops;
                status = owner->convolution(ctx, weights[21], result, index, position, 1, out);
                if (status)
                    return status;
                result = out;
            }
            for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i)
                frames[row].hidden[i] = result[i] + frames[row].hidden[i];
        }
    }
    return IFN_OK;
}

static ifn_status ifn_small_stage_forward(ifn_small_text_lane *lane, ifn_small_stage *stage,
                                          ifn_small_frame *frames, size_t count,
                                          ifn_small_load_layer_fn load_layer,
                                          ifn_small_load_expert_fn load_expert,
                                          const ifn_small_projection_ops *ops,
                                          ifn_small_observe_fn observe, void *ctx,
                                          const ifn_small_peer *peer) {
    for (size_t index = stage->first; index < stage->end; ++index) {
        const uint8_t *weights[IFN_SMALL_LAYER_WEIGHTS];
        ifn_status status = load_layer(ctx, index, weights);
        if (status)
            return status;
        // Retain the layer and its expert cache across consecutive windows.
        // Advance the public cursor only after every layer has succeeded.
        for (size_t offset = 0; offset < count;) {
            size_t rows = count - offset;
            if (rows > IFN_SMALL_PROMPT_ROWS) {
                // Both grouped route callbacks require at least two rows.
                rows = IFN_SMALL_PROMPT_ROWS - (rows == IFN_SMALL_PROMPT_ROWS + 1);
            }
            status = ifn_small_layer_window(lane, stage, index, weights, frames + offset, rows,
                                             lane->position + offset, load_expert, ops, observe, ctx, peer);
            if (status)
                return status;
            offset += rows;
        }
    }
    return IFN_OK;
}

typedef ifn_status (*ifn_small_heads_fn)(void *, const uint8_t *, size_t, const float *, float *,
                                         int);

static ifn_status ifn_small_text_forward(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                    ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                    const ifn_small_projection_ops *ops, ifn_small_observe_fn observe, void *ctx,
                    float *embedding, float *final, float *logits, size_t count,
                    ifn_small_frame *first, ifn_small_frame *second, ifn_small_heads_fn heads,
                    const ifn_small_peer *peer) {
    if (!lane || !text || !load_layer || !load_expert || lane->failed ||
        (lane->device_attention != (ops && ops->attention && ops->convolution)))
        return IFN_INVALID_ARGUMENT;
    if ((peer ? 1 : count) > lane->capacity - lane->position)
        return IFN_LIMIT;
    const size_t window = count > IFN_SMALL_PROMPT_ROWS ? IFN_SMALL_PROMPT_ROWS : count;
    if (window > 1 && ops && ops->attention_rows && window > lane->attention_capacity) {
        size_t rows = 3 * IFN_SMALL_ATTENTION_ROWS + window;
#ifdef IFN_SMALL_RESIDENT_FRAMES
        if (rows < 4 * window)
            rows = 4 * window;
#endif
        float *scratch = realloc(lane->attention_rows, rows * IFN_SMALL_WIDTH * sizeof(float));
        if (!scratch)
            return IFN_LIMIT;
        lane->attention_rows = scratch;
        lane->attention_capacity = window;
    }
    if (peer)
        peer->lane->failed = true;
    lane->failed = true;
    ifn_status status;
    for (size_t row = 0; row < count; ++row) {
        float *hidden = first[row].hidden;
        for (size_t i = 0; i < IFN_SMALL_WIDTH; ++i) {
            status = ifn_cpu_decode_bf16(text[row].embed_row + 2 * i, hidden + i);
            if (status)
                return status;
        }
        status = ifn_cpu_rmsnorm(hidden, text->embed_norm, IFN_SMALL_WIDTH, hidden);
        if (status)
            return status;
    }
#ifdef IFN_SMALL_VISION_PROBE
    if (lane->image_rows) {
        if (peer || lane->position)
            return IFN_INVALID_ARGUMENT;
        status = lane->image_rows(lane->image_context, first, count);
        if (status)
            return status;
    }
#endif
    if (embedding)
        memcpy(embedding, first->hidden, sizeof first->hidden);
    status = ifn_small_stage_forward(lane, &lane->stages[0], first, count, load_layer, load_expert,
                                     ops, observe, ctx, peer);
    if (status)
        return status;
    if (lane->stages[1].first < lane->stages[1].end) {
#ifdef IFN_SMALL_RESIDENT_FRAMES
        if (!lane->resident)
#endif
        {
            const size_t bytes = ifn_small_handoff_bytes(lane->stages[1].first);
            for (size_t row = 0; row < count; ++row) {
                if (ops && ops->handoff) {
                    status = ops->handoff(ctx, first + row, second + row, bytes);
                    if (status)
                        return status;
                } else {
                    memcpy(second + row, first + row, bytes);
                }
            }
            first = second;
        }
        status = ifn_small_stage_forward(lane, &lane->stages[1], first, count, load_layer,
                                         load_expert, ops, observe, ctx, peer);
        if (status)
            return status;
    }
    // A single head predicts only from the last row. MTP still needs every tap.
    const size_t last = heads ? 0 : count - 1;
    for (size_t row = lane->taps ? 0 : last; (logits || lane->taps) && row < count; ++row) {
        if (!final)
            return IFN_INVALID_ARGUMENT;
        ifn_small_frame *frame = first + row;
        float *output = final + row * IFN_SMALL_WIDTH;
        const float *states[IFN_SMALL_BLOCKS + 1];
        for (size_t i = 0; i < IFN_SMALL_BLOCKS; ++i)
            states[i] = frame->normalized_blocks[i];
        states[IFN_SMALL_BLOCKS] = frame->hidden;
        status = ifn_small_depth(text->final_query, states, IFN_SMALL_BLOCKS + 1, output);
        if (!status)
            status = ifn_cpu_rmsnorm(output, text->final_norm, IFN_SMALL_WIDTH, output);
        if (status)
            return status;
        if (lane->taps)
            memcpy(lane->taps + ((lane->position + row) * 8 + 7) * IFN_SMALL_WIDTH, output,
                   sizeof frame->hidden);
    }
    if (logits) {
        final += last * IFN_SMALL_WIDTH;
        if (heads)
            status = heads(ctx, text->unembed, IFN_SMALL_VOCAB, final, logits, (int)count);
        else if (ops && ops->head)
            status = ops->head(ctx, text->unembed, IFN_SMALL_VOCAB, final, logits);
        else
            status = ifn_cpu_linear(lane->profile->bf16, text->unembed, IFN_SMALL_VOCAB, final,
                                    IFN_SMALL_WIDTH, logits);
        if (status)
            return status;
#if defined(IFN_SMALL_PARALLEL_ROWS) && defined(IFN_SMALL_PARALLEL_SOFTCAP)
        // Each vocabulary entry has its own scalar softcap. Keep greedy
        // tie-breaking and finite checks in the ordered scan after the join.
#pragma omp parallel for schedule(static) num_threads(ifn_small_row_threads())
#endif
        for (size_t i = 0; i < (count - last) * IFN_SMALL_VOCAB; ++i)
            logits[i] = 30.0f * tanhf(logits[i] / 30.0f);
    }
    if (peer) {
        ++peer->lane->position;
        peer->lane->failed = false;
    }
    lane->position += peer ? 1 : count;
    lane->failed = false;
    return IFN_OK;
}

/* Qualification only. The loader owns borrowed pointers until the next loader call. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_step(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                    ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                    const ifn_small_projection_ops *ops, ifn_small_observe_fn observe, void *ctx,
                    float *embedding, float *final, float *logits) {
    ifn_small_frame first, second;
    return ifn_small_text_forward(lane, text, load_layer, load_expert, ops, observe, ctx, embedding,
                                  final, logits, 1, &first, &second, NULL, NULL);
}

__attribute__((visibility("default"))) ifn_status
ifn_small_text_step_post(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                         ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                         const ifn_small_projection_ops *ops, float *final, float *logits,
                         ifn_small_decode_post_fn post) {
    if (!lane || !lane->attention_post || lane->decode_post || !post || !ops || !ops->routed)
        return IFN_INVALID_ARGUMENT;
    lane->decode_post = post;
    ifn_status status = ifn_small_text_step(lane, text, load_layer, load_expert, ops, NULL, NULL,
                                           NULL, final, logits);
    lane->decode_post = NULL;
    return status;
}

/* A predicting window leaves the final row available for the MTP seal. */
static ifn_status
ifn_small_prompt_window(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                       ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                       const ifn_small_projection_ops *ops, size_t count,
                       ifn_small_frame *scratch, size_t bytes, float *final, float *logits) {
#ifndef IFN_SMALL_LONG_PROMPT
    if (count > IFN_SMALL_PROMPT_ROWS)
        return IFN_INVALID_ARGUMENT;
#endif
    if (!lane || !lane->device_attention || !final || !count || count > IFN_SMALL_MAX_PROMPT ||
        (count > IFN_SMALL_PROMPT_ROWS && !(lane->prompt_post && lane->attention_post)) ||
        !scratch || bytes < 2 * count * sizeof(*scratch) || lane->position + count > IFN_SMALL_MAX_PROMPT ||
        lane->committed != lane->position)
        return IFN_INVALID_ARGUMENT;
#ifdef IFN_SMALL_RESIDENT_FRAMES
    bool resident = !lane->taps;
#ifdef IFN_SMALL_CAPTURE_TAPS
    resident = resident || lane->capacity <= IFN_SMALL_VERIFY_CONTEXT;
#endif
    if (count > 1 && logits && resident && lane->prompt_post && lane->attention_post &&
        ops && ops->attention_rows && lane->stages[1].first == IFN_SMALL_HALF &&
        ifn_small_frames_create(&lane->resident, (int)count))
        return IFN_LIMIT;
#endif
    ifn_status status = ifn_small_text_forward(lane, text, load_layer, load_expert, ops, NULL,
                                               NULL, NULL, final, logits, count, scratch,
                                               scratch + count, NULL, NULL);
#ifdef IFN_SMALL_RESIDENT_FRAMES
    if (ifn_small_frames_free(lane->resident)) {
        lane->failed = true;
        status = IFN_FORMAT;
    }
    lane->resident = NULL;
#endif
    if (!status)
        lane->committed = lane->position - (logits != NULL);
    return status;
}

__attribute__((visibility("default"))) ifn_status
ifn_small_text_prefill(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                       ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                       const ifn_small_projection_ops *ops, size_t count,
                       ifn_small_frame *scratch, size_t bytes, float *final) {
    return ifn_small_prompt_window(lane, text, load_layer, load_expert, ops, count,
                                   scratch, bytes, final, NULL);
}

/* Borrow the callback only for this prompt window. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_prefill_grouped(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                               ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                               const ifn_small_projection_ops *ops, size_t count,
                               ifn_small_frame *scratch, size_t bytes, float *final,
                               ifn_small_prompt_moe_fn project) {
    if (!lane || lane->prompt_moe || lane->prompt_post || !ops || !ops->attention_rows || !project || count < 2)
        return IFN_INVALID_ARGUMENT;
    lane->prompt_moe = project;
    ifn_status status = ifn_small_text_prefill(lane, text, load_layer, load_expert, ops, count,
                                               scratch, bytes, final);
    lane->prompt_moe = NULL;
    return status;
}

__attribute__((visibility("default"))) ifn_status
ifn_small_text_prompt_post(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                               ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                               const ifn_small_projection_ops *ops, size_t count,
                               ifn_small_frame *scratch, size_t bytes, float *final,
                               ifn_small_prompt_post_fn project, float *logits) {
    if (!lane || lane->prompt_moe || lane->prompt_post || !ops || !ops->attention_rows || !project || count < 2)
        return IFN_INVALID_ARGUMENT;
    lane->prompt_post = project;
    ifn_status status = ifn_small_prompt_window(lane, text, load_layer, load_expert, ops, count,
                                               scratch, bytes, final, logits);
    lane->prompt_post = NULL;
    return status;
}

__attribute__((visibility("default"))) ifn_status
ifn_small_text_prefill_grouped_post(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                               ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                               const ifn_small_projection_ops *ops, size_t count,
                               ifn_small_frame *scratch, size_t bytes, float *final,
                               ifn_small_prompt_post_fn project) {
    return ifn_small_text_prompt_post(lane, text, load_layer, load_expert, ops, count,
                                      scratch, bytes, final, project, NULL);
}

/* Two independent greedy requests. Their positions need not be equal.
 * The scheduler grants exclusive stage access to both until return. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_pair(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                    ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                    const ifn_small_projection_ops *ops, ifn_small_heads_fn heads,
                    ifn_small_text_lane *other, ifn_small_pair_attention_fn attention,
                    ifn_small_conv_fn convolution, ifn_small_frame *scratch, size_t bytes,
                    float *final, float *logits) {
    if (!lane || !other || lane == other || lane->attention_post != other->attention_post ||
        !lane->device_attention || !other->device_attention ||
        lane->taps || other->taps || other->failed || other->position >= other->capacity ||
        lane->profile != other->profile || lane->stages[0].end != other->stages[0].end ||
        !ops || !ops->attention_rows || !heads || !attention || !convolution ||
        !scratch || bytes < 4 * sizeof(*scratch) || !final || !logits)
        return IFN_INVALID_ARGUMENT;
    ifn_small_peer peer = {other, attention, *ops};
    peer.ops.convolution = convolution;
    return ifn_small_text_forward(lane, text, load_layer, load_expert, ops, NULL, NULL, NULL,
                                  final, logits, 2, scratch, scratch + 2, heads, &peer);
}

/* Reuse the prompt expert window for two independent one-token rows.
 * Never use the temporal post callback here. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_pair_grouped(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                            ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                            const ifn_small_projection_ops *ops, ifn_small_heads_fn heads,
                            ifn_small_text_lane *other, ifn_small_pair_attention_fn attention,
                            ifn_small_conv_fn convolution, ifn_small_frame *scratch, size_t bytes,
                            float *final, float *logits, ifn_small_prompt_moe_fn project) {
    if (!lane || !project || !ops || !ops->convolution || lane->prompt_moe || lane->prompt_post)
        return IFN_INVALID_ARGUMENT;
    lane->prompt_moe = project;
    ifn_status status = ifn_small_text_pair(lane, text, load_layer, load_expert, ops, heads, other,
                                            attention, convolution, scratch, bytes, final, logits);
    lane->prompt_moe = NULL;
    return status;
}

__attribute__((visibility("default"))) int ifn_small_text_verify_capacity(void) {
    return IFN_SMALL_VERIFY_CONTEXT;
}

static bool ifn_small_target_ready(const ifn_small_text_lane *lane) {
#ifdef IFN_SMALL_LOOKUP_TARGET
    return lane && !lane->taps;
#else
    return lane && lane->taps;
#endif
}

/* One outstanding temporal block. Caller owns 2 * count frames of scratch. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_verify(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                      ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                      const ifn_small_projection_ops *ops, ifn_small_heads_fn heads, size_t count,
                      ifn_small_frame *scratch, size_t bytes, float *final, float *logits) {
    if (!ifn_small_target_ready(lane) || !lane->device_attention || !heads || !logits || !final ||
        !count || count > IFN_SMALL_TEMPORAL_ROWS || !scratch || bytes < 2 * count * sizeof(*scratch) ||
        lane->committed != lane->position || lane->capacity > IFN_SMALL_VERIFY_CONTEXT)
        return IFN_INVALID_ARGUMENT;
    return ifn_small_text_forward(lane, text, load_layer, load_expert, ops, NULL, NULL, NULL,
                                  final, logits, count, scratch, scratch + count, heads, NULL);
}

/* Two consecutive positions can share one expert window. Preserve
 * the verification head and commit boundary, including on rejection. */
__attribute__((visibility("default"))) ifn_status
ifn_small_text_verify_grouped(ifn_small_text_lane *lane, const ifn_small_text_weights *text,
                              ifn_small_load_layer_fn load_layer, ifn_small_load_expert_fn load_expert,
                              const ifn_small_projection_ops *ops, ifn_small_heads_fn heads, size_t count,
                              ifn_small_frame *scratch, size_t bytes, float *final, float *logits,
                              ifn_small_prompt_post_fn post) {
    bool valid = count == 2;
#ifdef IFN_SMALL_LOOKUP_TARGET
    valid = valid || count == 4;
#endif
    if (!lane || !post || !lane->attention_post || !ops || !ops->attention_rows || !valid ||
        lane->prompt_moe || lane->prompt_post || lane->decode_post)
        return IFN_INVALID_ARGUMENT;
    lane->prompt_post = post;
    ifn_status status = ifn_small_text_verify(lane, text, load_layer, load_expert, ops, heads,
                                               count, scratch, bytes, final, logits);
    lane->prompt_post = NULL;
    return status;
}

__attribute__((visibility("default"))) ifn_status
ifn_small_text_commit(ifn_small_text_lane *lane, size_t end, size_t keep) {
    if (!ifn_small_target_ready(lane) || !lane->device_attention || lane->failed || lane->capacity > IFN_SMALL_VERIFY_CONTEXT ||
        end != lane->position || keep <= lane->committed || keep > end || end - keep > 3)
        return IFN_INVALID_ARGUMENT;
    lane->committed = lane->position = keep;
    return IFN_OK;
}

/* Greedy compatibility starts at the same post-softcap FP32 logits used by
 * the reference capture. A strict comparison preserves first-index ties. */
__attribute__((visibility("default"))) int ifn_small_text_greedy(const float *logits) {
    if (!logits)
        return -1;
    int best = 0;
    int i = 0;
#ifdef IFN_SMALL_GREEDY_LANES
    // Independent maxima avoid a dependent indexed load per vocabulary entry.
    // A block tail and equal scores across lanes still need the earliest ID.
    enum { lanes = 8 };
    int ids[lanes] = {0};
    float scores[lanes] = {0};
    unsigned invalid = 0;
    for (int j = 0; j < lanes; ++j)
        scores[j] = logits[0];
    for (; i <= IFN_SMALL_VOCAB - lanes; i += lanes) {
        for (int j = 0; j < lanes; ++j) {
            const float value = logits[i + j];
            invalid |= !isfinite(value);
            const int wins = value > scores[j];
            ids[j] = wins ? i + j : ids[j];
            scores[j] = wins ? value : scores[j];
        }
    }
    if (invalid)
        return -1;
    for (int j = 0; j < lanes; ++j) {
        if (scores[j] > logits[best] || (scores[j] == logits[best] && ids[j] < best))
            best = ids[j];
    }
#endif
    for (; i < IFN_SMALL_VOCAB; ++i) {
        if (!isfinite(logits[i]))
            return -1;
        if (logits[i] > logits[best])
            best = i;
    }
    return best;
}
