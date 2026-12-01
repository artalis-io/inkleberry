/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Test-only first-prefill operator operands; no device writes or new math. */
#ifndef IFN_TEST_PROJECTION_CAPTURE_H
#define IFN_TEST_PROJECTION_CAPTURE_H
static const char *ifn_projection_directory;
static unsigned ifn_projection_run, ifn_projection_calls;

static int ifn_projection_file(const char *suffix, const void *device, size_t bytes) {
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/projection-%u.%s", ifn_projection_directory,
                     ifn_projection_run, suffix);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    void *host = malloc(bytes);
    if (!host)
        return 1;
    if (ifn_cuda_memcpy_d2h(host, device, bytes)) {
        free(host);
        return 1;
    }
    FILE *f = fopen(path, "wbx");
    if (!f) {
        free(host);
        return 1;
    }
    int failed = fwrite(host, 1, bytes, f) != bytes;
    if (fclose(f))
        failed = 1;
    free(host);
    return failed;
}

static int ifn_projection_capture(ifn_session *s, int32_t batch, const float *output) {
    const ifn_cuda_c_linear_weight *w = &s->model.layers[0].w_qrgs;
    ifn_projection_calls++;
    if (ifn_projection_calls != 1 || batch != 2048 || w->rows != 6552 ||
        w->cols != IFN_INKLING_HIDDEN || (w->kind != 0 && w->kind != 2))
        return 1;
    size_t count = (size_t)w->rows * (size_t)w->cols;
    if (ifn_projection_file("x.f16", s->p_attn_in_h[0], (size_t)w->cols * 2) ||
        ifn_projection_file("weights.f16", s->p_w_f16, count * 2) ||
        ifn_projection_file("source.bin", w->data, w->kind == 2 ? count / 2 : count * 2) ||
        (w->kind == 2 && ifn_projection_file("scales.bin", w->scales, count / 16)) ||
        ifn_projection_file("y.f32", output, (size_t)w->rows * 4))
        return 1;
    float alpha = w->kind == 2 ? w->global_scale : 1.0f;
    uint32_t bits;
    memcpy(&bits, &alpha, 4);
    char path[2048];
    int n = snprintf(path, sizeof path, "%s/projection-%u.json", ifn_projection_directory,
                     ifn_projection_run);
    if (n < 0 || (size_t)n >= sizeof path)
        return 1;
    FILE *f = fopen(path, "wbx");
    if (!f)
        return 1;
    int failed = fprintf(f,
                         "{\"rows\":%d,\"cols\":%d,\"batch\":%d,\"position\":0,\"visit\":0,"
                         "\"kind\":%u,\"alpha_bits\":%u}\n",
                         w->rows, w->cols, batch, w->kind, bits) < 0;
    if (fclose(f))
        failed = 1;
    return failed;
}
#endif
