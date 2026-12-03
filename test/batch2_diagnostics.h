/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Native-client-only diagnostics; never linked into the provider or server. */
#ifndef IFN_TEST_BATCH2_DIAGNOSTICS_H
#define IFN_TEST_BATCH2_DIAGNOSTICS_H

static int ifn_batch2_diagnostic_file(const char *name, const void *data, size_t bytes) {
    const char *root = getenv("INKLEBERRY_TEST_BATCH2_OUT");
    char path[2048];
    if (!root || strlen(root) > 1500)
        return 1;
    int n = snprintf(path, sizeof path, "%s/%s", root, name);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = fwrite(data, 1, bytes, f) != bytes;
    return fclose(f) || failed;
}

/* Read-only operand evidence; independent CPU analysis never calls CUDA decode. */
static int ifn_batch2_operand_file(const char *prefix, const char *suffix, const void *device,
                                   size_t bytes) {
    char name[96];
    int n = snprintf(name, sizeof name, "projection-%s.%s", prefix, suffix);
    if (n < 0 || (size_t)n >= sizeof name || !bytes || bytes > 128 * 1024 * 1024)
        return 1;
    void *host = malloc(bytes);
    if (!host)
        return 1;
    int failed =
        ifn_cuda_memcpy_d2h(host, device, bytes) || ifn_batch2_diagnostic_file(name, host, bytes);
    free(host);
    return failed;
}

static int ifn_batch2_operand_capture(const char *name, const ifn_cuda_c_linear_weight *w,
                                      const void *input) {
    if (w->kind != 2 || w->rows <= 0 || w->rows > 6552 || w->cols <= 0 || w->cols > 9216 ||
        w->cols % 16 || !isfinite(w->global_scale) || w->global_scale <= 0)
        return 1;
    size_t count = (size_t)w->rows * (size_t)w->cols;
    if (ifn_batch2_operand_file(name, "source.bin", w->data, count / 2) ||
        ifn_batch2_operand_file(name, "scales.bin", w->scales, count / 16) ||
        ifn_batch2_operand_file(name, "x.f16", input, 2 * (size_t)w->cols * 2))
        return 1;
    uint32_t bits;
    memcpy(&bits, &w->global_scale, sizeof bits);
    char path[96], metadata[256];
    int n = snprintf(metadata, sizeof metadata,
                     "{\"rows\":%d,\"cols\":%d,\"batch\":2,\"visit\":0,\"kind\":2,"
                     "\"alpha_bits\":%u}\n",
                     w->rows, w->cols, bits);
    if (n < 0 || (size_t)n >= sizeof metadata)
        return 1;
    snprintf(path, sizeof path, "projection-%s.json", name);
    return ifn_batch2_diagnostic_file(path, metadata, (size_t)n);
}

/* Same f16 inputs and weight views: compare existing B1 and B2 QKV kernels at
 * the first visit. This diagnostic is outside throughput qualification. */
static int ifn_batch2_projection_diagnose(ifn_session *s, ifn_batch2_trial *t, unsigned vi,
                                          ifn_forward_state *state) {
    if (s->model.layers[s->schedule[vi].layer].w_qrgs.kind != 2)
        return 1;
    void *inputs[3] = {s->attn_in_h[0], s->attn_in_h[1], s->attn_in_h[2]};
    float *actual[3] = {s->qrgs, s->k_proj, s->v_proj};
    float *expected[3] = {(void *)((unsigned char *)s->arena + t->activation.qrgs),
                          (void *)((unsigned char *)s->arena + t->activation.k_proj),
                          (void *)((unsigned char *)s->arena + t->activation.v_proj)};
    size_t widths[3] = {6552, IFN_INKLING_KV, IFN_INKLING_KV};
    for (unsigned row = 0; row < 2; row++) {
        for (unsigned j = 0; j < 3; j++)
            s->attn_in_h[j] = (unsigned char *)inputs[j] + row * IFN_INKLING_HIDDEN * 2;
        s->qrgs = expected[0] + row * widths[0];
        s->k_proj = expected[1] + row * widths[1];
        s->v_proj = expected[2] + row * widths[2];
        ifn_forward_qkv(s, 1, vi, state);
    }
    for (unsigned j = 0; j < 3; j++)
        s->attn_in_h[j] = inputs[j];
    s->qrgs = actual[0];
    s->k_proj = actual[1];
    s->v_proj = actual[2];
    if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream))
        return 1;
    const char *names[] = {"qrgs", "key", "value"};
    const ifn_layer *layer = &s->model.layers[s->schedule[vi].layer];
    const ifn_cuda_c_linear_weight *weights[] = {&layer->w_qrgs, &layer->w_k, &layer->w_v};
    bool distinct = s->schedule[vi].global || (s->schedule[vi].loop && state->prior);
    for (unsigned j = 0; j < 3; j++)
        /* Local first visits use Q's normalized input for all three projections. */
        if (ifn_batch2_operand_capture(names[j], weights[j], inputs[distinct ? j : 0]))
            return 1;
    float data[2 * 6552];
    char name[80];
    for (unsigned j = 0; j < 3; j++) {
        size_t bytes = 2 * widths[j] * sizeof(float);
        snprintf(name, sizeof name, "projection-%s-b1.f32", names[j]);
        if (ifn_cuda_memcpy_d2h(data, expected[j], bytes) ||
            ifn_batch2_diagnostic_file(name, data, bytes))
            return 1;
        snprintf(name, sizeof name, "projection-%s-b2.f32", names[j]);
        if (ifn_cuda_memcpy_d2h(data, actual[j], bytes) ||
            ifn_batch2_diagnostic_file(name, data, bytes))
            return 1;
    }
    return 0;
}

static int ifn_batch2_output_projection_diagnose(ifn_session *s, ifn_batch2_trial *t, unsigned vi,
                                                 ifn_forward_state *state) {
    if (s->model.layers[s->schedule[vi].layer].w_o.kind != 2)
        return 1;
    void *input = s->attn_gated_h;
    float *actual = s->o_proj;
    float *expected = (void *)((unsigned char *)s->arena + t->activation.o_proj);
    for (unsigned row = 0; row < 2; row++) {
        s->attn_gated_h = (unsigned char *)input + row * IFN_INKLING_QUERY * 2;
        s->o_proj = expected + row * IFN_INKLING_HIDDEN;
        ifn_forward_output(s, 1, vi, state);
    }
    s->attn_gated_h = input;
    s->o_proj = actual;
    if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream))
        return 1;
    if (ifn_batch2_operand_capture("output", &s->model.layers[s->schedule[vi].layer].w_o, input))
        return 1;
    float data[2 * IFN_INKLING_HIDDEN];
    if (ifn_cuda_memcpy_d2h(data, expected, sizeof data) ||
        ifn_batch2_diagnostic_file("projection-output-b1.f32", data, sizeof data) ||
        ifn_cuda_memcpy_d2h(data, actual, sizeof data) ||
        ifn_batch2_diagnostic_file("projection-output-b2.f32", data, sizeof data))
        return 1;
    return 0;
}

/* Called only after parent pointers are restored and the execution lease is
 * released. Replays the original prompt + identical AR preceding tokens, not
 * a new large teacher-forced prefill with a different arithmetic profile. */
static int ifn_batch2_diagnose(ifn_session *s, ifn_batch2_trial *t) {
    unsigned lane = t->mismatch_lane, index = t->mismatch_index;
    if (lane >= 2 || index >= t->lane[lane].expected_count)
        return 1;
    float candidate[2 * IFN_INKLING_HIDDEN], baseline[IFN_INKLING_HIDDEN];
    float packed[2 * IFN_INKLING_HIDDEN];
    if (ifn_cuda_stream_sync(s->stream) ||
        ifn_cuda_memcpy_d2h(candidate, t->norm, sizeof candidate))
        return 1;
    int32_t output[IFN_BATCH2_OUTPUT];
    ifn_generate_stats stats = {0};
    if (ifn_session_generate(s, t->lane[lane].prompt, t->lane[lane].tokens, index + 1, output,
                             IFN_BATCH2_OUTPUT, NULL, NULL, &stats) != IFN_OK ||
        stats.generated_tokens != index + 1 ||
        memcmp(output, t->lane[lane].expected, (index + 1) * sizeof(int32_t)))
        return 1;
    size_t row = index ? 0 : (t->lane[lane].tokens - 1) % 8;
    if (ifn_cuda_memcpy_d2h(baseline, s->mlp_normed + row * IFN_INKLING_HIDDEN, sizeof baseline))
        return 1;
    if (ifn_batch2_diagnostic_file("candidate.norm.f32", candidate + lane * IFN_INKLING_HIDDEN,
                                   sizeof baseline) ||
        ifn_batch2_diagnostic_file("baseline.norm.f32", baseline, sizeof baseline) ||
        ifn_batch2_diagnostic_file("prompt.i32", t->lane[lane].prompt, t->lane[lane].tokens * 4) ||
        ifn_batch2_diagnostic_file("preceding.i32", t->lane[lane].expected, index * 4))
        return 1;
    float *logits = malloc(IFN_INKLING_VOCAB * sizeof(float));
    if (!logits)
        return 1;
    const char *names[] = {"baseline-b1.logits.f32", "baseline-b2.logits.f32",
                           "candidate-b1.logits.f32", "candidate-b2.logits.f32"};
    int32_t chosen[4] = {0};
    int failed = 0;
    if (atomic_flag_test_and_set_explicit(&s->busy, memory_order_acquire)) {
        free(logits);
        return 1;
    }
    for (unsigned kind = 0; kind < 4 && !failed; kind++) {
        memcpy(packed, candidate, sizeof packed);
        if (kind < 2)
            memcpy(packed + lane * IFN_INKLING_HIDDEN, baseline, sizeof baseline);
        if (ifn_cuda_memcpy_h2d(t->norm, packed, sizeof packed)) {
            failed = 1;
            break;
        }
        unsigned width = kind % 2 ? 2 : 1;
        const float *norm = t->norm + (width == 1 ? lane * IFN_INKLING_HIDDEN : 0);
        ifn_launch_lm_head_argmax(&s->model.unembed, norm, s->d_next_tokens, s->lm_logits,
                                  s->lm_blk_val, s->lm_blk_idx, NULL, s->d_pos, NULL, NULL, NULL,
                                  NULL, NULL, 0, (int32_t)width, s->stream);
        size_t selected_row = width == 2 ? lane : 0;
        if (ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream) ||
            ifn_cuda_memcpy_d2h(logits, s->lm_logits + selected_row * IFN_INKLING_VOCAB,
                                IFN_INKLING_VOCAB * sizeof(float)) ||
            ifn_cuda_memcpy_d2h(&chosen[kind], s->d_next_tokens + selected_row, 4) ||
            ifn_batch2_diagnostic_file(names[kind], logits, IFN_INKLING_VOCAB * sizeof(float)))
            failed = 1;
    }
    atomic_flag_clear_explicit(&s->busy, memory_order_release);
    free(logits);
    if (failed)
        return 1;
    char metadata[1024];
    int n =
        snprintf(metadata, sizeof metadata,
                 "{\"lane\":%u,\"output_index\":%u,\"prompt_tokens\":%zu,"
                 "\"expected_token\":%d,\"candidate_token\":%d,\"prefix_verified\":true,"
                 "\"baseline_b1\":%d,\"baseline_b2\":%d,\"candidate_b1\":%d,\"candidate_b2\":%d}\n",
                 lane, index, t->lane[lane].tokens, t->lane[lane].expected[index],
                 t->lane[lane].output[index], chosen[0], chosen[1], chosen[2], chosen[3]);
    return n < 0 || (size_t)n >= sizeof metadata ||
           ifn_batch2_diagnostic_file("first-divergence.json", metadata, (size_t)n);
}
#endif
