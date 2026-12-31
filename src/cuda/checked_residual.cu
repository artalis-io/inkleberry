/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked stream operators. No retained bridge changes. */
#include "../engine/ordered/residual.h"
#include "../../cuda/ordered_residual.cuh"
#include <float.h>
#include <limits.h>

static bool ifn_row_extent(unsigned width, unsigned n, void *stream) {
    return stream && width && width <= INT_MAX && n && n <= SIZE_MAX / sizeof(float) / width;
}

extern "C" int ifn_checked_broadcast(const uint16_t *row, unsigned width, unsigned n, float *out,
                                     void *s) {
    if (!row || !out || !ifn_row_extent(width, n, s))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_broadcast_row<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        row, width, n, out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_stream_mix(const float *rows, const uint16_t *logits, unsigned width,
                                      unsigned n, float *out, void *s) {
    if (!rows || !logits || !out || rows == out || !ifn_row_extent(width, n, s))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_mix_rows<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        rows, logits, width, n, out);
    return cudaGetLastError();
}

#ifdef IFN_PREPARED_READ_CONTROL
extern "C" int ifn_checked_prepared_write(const float *rows, const float *update,
                                           const float *factors, float *out, void *s) {
    const auto overlaps = [out](const float *p, unsigned n) {
        const uintptr_t x = (uintptr_t)p, y = (uintptr_t)out;
        return x <= y ? y - x < n * sizeof(float) : x - y < 9216 * sizeof(float);
    };
    if (!rows || !update || !factors || !out || !s ||
        (((uintptr_t)rows | (uintptr_t)update | (uintptr_t)factors | (uintptr_t)out) % alignof(float)) ||
        (rows != out && overlaps(rows, 9216)) || overlaps(update, 3072) || overlaps(factors, 6))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_write_rows<<<24, 128, 0, static_cast<cudaStream_t>(s)>>>(rows, update, factors, out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_prepare_read(uint16_t *read, unsigned count, void *stream) {
    if (!read || count != 3 || !stream || reinterpret_cast<uintptr_t>(read) % alignof(uint16_t))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_prepare_read<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(read);
    return cudaGetLastError();
}
#endif

#ifdef IFN_MIX_RMS_CONTROL
extern "C" int ifn_checked_mix_rms(const float *rows, const uint16_t *logits, const uint16_t *gain,
                                     unsigned width, unsigned n, float epsilon, float *out, void *s) {
    if (!rows || !logits || !gain || !out || rows == out || !s || width != 3072 || n != 3 ||
        !(epsilon > 0 && epsilon <= FLT_MAX))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_mix_rms<<<1, ifn_cuda::ifn_mix_threads, 0, static_cast<cudaStream_t>(s)>>>(rows, logits, gain, epsilon, out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_mix_rms_pair(const float *rows, const uint16_t *logits, const uint16_t *gain,
                             float *out, const uint16_t *other_logits, const uint16_t *other_gain,
                             float *other_out, unsigned width, unsigned n, float epsilon, void *s) {
    if (!rows || !logits || !gain || !out || !other_logits || !other_gain || !other_out ||
        !s || width != 3072 || n != 3 || !(epsilon > 0 && epsilon <= FLT_MAX))
        return cudaErrorInvalidValue;
    const auto overlap = [](const float *a, unsigned count, const float *b, unsigned size) {
        const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
        return x <= y ? y - x < count * sizeof(float) : x - y < size * sizeof(float);
    };
    if (overlap(rows, n * width, out, width) || overlap(rows, n * width, other_out, width) ||
        overlap(out, width, other_out, width))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_mix_rms_pair<<<2, ifn_cuda::ifn_mix_threads, 0, static_cast<cudaStream_t>(s)>>>(
        rows, logits, gain, out, other_logits, other_gain, other_out, epsilon);
    return cudaGetLastError();
}
#endif

extern "C" int ifn_checked_rms(const float *x, const uint16_t *gain, unsigned width, float epsilon,
                               float *out, void *s) {
    if (!x || !gain || !out || !(epsilon > 0 && epsilon <= FLT_MAX) || !ifn_row_extent(width, 1, s))
        return cudaErrorInvalidValue;
#ifdef IFN_RESIDUAL_PACKED_CONTROL
    if (width > 2048 && width <= 4096) {
        ifn_cuda::ifn_rms_tile<<<1, 512, 0, static_cast<cudaStream_t>(s)>>>(x, gain, width, epsilon,
                                                                           out);
        return cudaGetLastError();
    }
#endif
    ifn_cuda::ifn_rms_row<<<1, 128, 0, static_cast<cudaStream_t>(s)>>>(x, gain, width, epsilon,
                                                                       out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_stream_write(const float *rows, const float *update, const float *extra,
                                        const uint16_t *write, const uint16_t *retention,
                                        unsigned width, unsigned n, float *out, void *s) {
    if (!rows || !update || !write || !retention || !out || !ifn_row_extent(width, n, s))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_write_rows<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        rows, update, extra, write, retention, width, n, out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_layer_norm(const float *x, const uint16_t *gain, const uint16_t *bias,
                                      unsigned width, float epsilon, float *out, void *s) {
    if (!x || !gain || !bias || !out || !(epsilon > 0 && epsilon <= FLT_MAX) ||
        !ifn_row_extent(width, 1, s))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_normalize_row<<<1, 128, 0, static_cast<cudaStream_t>(s)>>>(x, gain, bias, width,
                                                                             epsilon, out);
    return cudaGetLastError();
}

extern "C" int ifn_checked_finite(const float *values, unsigned count, unsigned *invalid, void *s) {
    if (!values || !count || count > INT_MAX || !invalid || !s)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_mark_nonfinite<<<(count + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        values, count, invalid);
    return cudaGetLastError();
}
