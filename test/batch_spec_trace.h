/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Read-only, bounded temporal trace. Never linked into the provider or timing client. */
#ifndef IFN_TEST_BATCH_SPEC_TRACE_H
#define IFN_TEST_BATCH_SPEC_TRACE_H
static FILE *ifn_spec_trace_data, *ifn_spec_trace_index;
static int ifn_spec_trace_lane = -2;
static unsigned ifn_spec_trace_temporal;
static size_t ifn_spec_trace_count[2], ifn_spec_trace_offset;
static unsigned char ifn_spec_trace_host[IFN_INKLING_VOCAB * 4];

static int ifn_spec_trace_open(unsigned temporal) {
    const char *root = getenv("INKLEBERRY_TEST_BATCH2_OUT");
    char path[2048];
    if (!root || strlen(root) > 1500)
        return 1;
    int n = snprintf(path, sizeof path, "%s/temporal-%u.bin", root, temporal);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    ifn_spec_trace_data = fopen(path, "wbx");
    n = snprintf(path, sizeof path, "%s/temporal-%u.jsonl", root, temporal);
    if (n < 0 || (size_t)n >= sizeof path || !ifn_spec_trace_data)
        return 1;
    ifn_spec_trace_index = fopen(path, "wbx");
    ifn_spec_trace_temporal = temporal;
    ifn_spec_trace_offset = 0;
    return !ifn_spec_trace_index;
}

static int ifn_spec_trace_close(void) {
    int failed = 0;
    if (ifn_spec_trace_data)
        failed |= fclose(ifn_spec_trace_data) != 0;
    if (ifn_spec_trace_index)
        failed |= fclose(ifn_spec_trace_index) != 0;
    ifn_spec_trace_data = ifn_spec_trace_index = NULL;
    return failed;
}

static void ifn_spec_trace_write(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                                 const void *device, size_t width, size_t element,
                                 const char *dtype) {
    if (!ifn_spec_trace_data || !ifn_spec_trace_index || ifn_spec_trace_lane == -2 ||
        ifn_spec_trace_lane == 0 || s->status != IFN_OK)
        return;
    unsigned temporal = ifn_spec_trace_temporal;
    if ((ifn_spec_trace_lane == -1 && batch != (int32_t)(2 * temporal)) ||
        (ifn_spec_trace_lane == 1 && batch != (int32_t)temporal) || !width ||
        width > sizeof ifn_spec_trace_host / element || !device) {
        s->status = IFN_INVALID_ARGUMENT;
        return;
    }
    for (unsigned row = 0; row < temporal; row++) {
        size_t position = ifn_spec_trace_count[1] + row;
        if (position > 32)
            continue;
        size_t physical = ifn_spec_trace_lane == -1 ? temporal + row : row;
        size_t bytes = width * element;
        if (ifn_cuda_stream_sync(s->stream) ||
            ifn_cuda_memcpy_d2h(ifn_spec_trace_host,
                                (const unsigned char *)device + physical * bytes, bytes) ||
            fwrite(ifn_spec_trace_host, 1, bytes, ifn_spec_trace_data) != bytes ||
            fprintf(ifn_spec_trace_index,
                    "{\"position\":%zu,\"visit\":%u,\"stage\":\"%s\",\"width\":%zu,"
                    "\"dtype\":\"%s\",\"offset\":%zu}\n",
                    position, visit, stage, width, dtype, ifn_spec_trace_offset) < 0) {
            s->status = IFN_IO;
            return;
        }
        ifn_spec_trace_offset += bytes;
    }
}

/* Isolated causal-row replay: immutable projections/KV, existing B1 attention.
 * Only scratch and a temporarily restored position are written. */
static int ifn_spec_trace_file(const char *name, const void *device, size_t bytes) {
    const char *root = getenv("INKLEBERRY_TEST_BATCH2_OUT");
    char path[2048];
    if (!root || bytes > sizeof ifn_spec_trace_host)
        return 1;
    int n = snprintf(path, sizeof path, "%s/%s", root, name);
    if (n < 0 || (size_t)n >= sizeof path ||
        ifn_cuda_memcpy_d2h(ifn_spec_trace_host, device, bytes))
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = fwrite(ifn_spec_trace_host, 1, bytes, f) != bytes;
    return fclose(f) || failed;
}

static int ifn_spec_trace_attention_replay(ifn_session *s, int32_t original) {
    int32_t position = original + 1;
    const ifn_layer *lw = &s->model.layers[0];
    if (s->schedule[0].global || ifn_cuda_memcpy_h2d(s->d_pos, &position, 4))
        return 1;
    ifn_launch_relative_attention_gated(s->qrgs + 6552, lw->rel_logits_proj, s->k_cache[0],
                                        s->v_cache[0], NULL, NULL, 0, s->split_buf, s->attn_gated,
                                        NULL, s->kv_cap[0], 1024, 1, s->d_pos, s->stream);
    int failed = ifn_cuda_launch_status() || ifn_cuda_stream_sync(s->stream) ||
                 ifn_spec_trace_file("attention-replay.f32", s->attn_gated, IFN_INKLING_QUERY * 4);
    /* Restore even when capture fails; caller still treats any failure as fatal. */
    failed |= ifn_cuda_memcpy_h2d(s->d_pos, &original, 4) != 0;
    return failed;
}

void ifn_test_numeric_trace(ifn_session *s, int32_t batch, unsigned visit, const char *stage,
                            const float *data, size_t width) {
    ifn_spec_trace_write(s, batch, visit, stage, data, width, 4, "f32");
    if (!strcmp(stage, "key_projection"))
        ifn_spec_trace_write(s, batch, visit, "value_projection", s->v_proj, IFN_INKLING_KV, 4,
                             "f32");
    if (!strcmp(stage, "router_weights"))
        ifn_spec_trace_write(s, batch, visit, "router_ids", s->route_ids, 8, 4, "i32");
}
#endif
