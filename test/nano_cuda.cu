/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Single-device qualification consumer only. Run under run_cuda_smoke.py. */
#include "cuda/ordered_bf16.hpp"
#include "engine/device_cuda.h"
#include "engine/ordered/scaled.h"
#ifdef IFN_MX4_GROUP_CONTROL
#include "engine/ordered/experts.h"
#endif
#include "cuda/ordered_mx.hpp"
extern "C" {
#include "cpu/weights.h"
#ifdef IFN_BF16_OCTET_CONTROL
#include "cpu/nemochonk/round.h"
#endif
#include "cpu/mxfp4.h"
#include "cpu/mxfp8_encode.h"
#include "model/nemochonk/text.h"
}
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

struct ifn_dynamic_case {
    float x[129 * 128];
    uint8_t scales[129];
};

static int ifn_dynamic_trial(const ifn_device_backend &b, void *stream, ifn_dynamic_case *d) {
    ifn_dynamic_case host = {}, expected = {};
    for (unsigned width : {32u, 128u}) {
        for (float floor_amax : {0.0f, 1e-10f}) {
            for (unsigned i = 0; i < 129; i++) {
                float *x = host.x + i * width;
                for (unsigned j = 0; j < width; j++)
                    x[j] = std::ldexp((j % 2 ? -1.0f : 1.0f) * (float)j, (int)i - 121);
                if (i < 6) {
                    const float peaks[] = {0, 0x1p-125f, 448, 448.00003f, 447.99997f, 1};
                    for (unsigned j = 0; j < width; j++)
                        x[j] = 0;
                    x[0] = peaks[i];
                    if (i == 2) {
                        x[1] = -0.0f;
                        x[2] = 0x1p-10f;
                        x[3] = 3 * 0x1p-10f;
                        x[4] = -1.0625f;
                        x[5] = 1.1875f;
                    }
                }
                if (ifn_cpu_dynamic_fp8(x, width, floor_amax, expected.x + i * width,
                                        expected.scales + i))
                    return 1;
            }
            size_t n = 129 * width;
            auto run = [&](size_t count) {
                return ifn_cuda::ifn_ordered_dynamic_fp8(d->x, count, width, floor_amax, d->scales,
                                                         129, stream);
            };
            if (run(n - 1) != cudaErrorInvalidValue ||
                b.copy(b.context, d, &host, sizeof host, IFN_COPY_H2D, stream) ||
                run(n) != cudaSuccess ||
                b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
                b.sync(b.context, stream) || std::memcmp(host.scales, expected.scales, 129) ||
                std::memcmp(host.x, expected.x, n * sizeof(float)))
                return 1;
            host.x[0] = NAN;
            host.x[width] = FLT_MAX;
            if (b.copy(b.context, d, &host, sizeof host, IFN_COPY_H2D, stream) ||
                run(n) != cudaSuccess ||
                b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
                b.sync(b.context, stream) || host.scales[0] != 255 || host.scales[1] != 255 ||
                !std::isnan(host.x[1]) || !std::isnan(host.x[width + 1]))
                return 1;
        }
    }
    std::puts("dynamic FP8 groups 32 and 128 bitwise pass");
    return 0;
}

static int ifn_minimum_scale_trial(const ifn_device_backend &b, void *stream, ifn_dynamic_case *d) {
    // All finite E4M3 codes, including both zeros, at the smallest E8M0 scale.
    ifn_dynamic_case host = {}, expected = {};
    for (unsigned i = 0; i < 256; ++i) {
        unsigned code = i & 127u;
        if (code == 127u)
            continue;
        int exponent = (int)(code >> 3);
        float value = exponent ? std::ldexp(float(8 + code % 8), exponent - 137)
                               : std::ldexp(float(code), -136);
        host.x[i] = expected.x[i] = i & 128u ? -value : value;
    }
    host.x[256] = 0x1p-137f;
    host.x[257] = 3 * 0x1p-137f;
    expected.x[257] = 0x1p-135f;
    // The first value above the boundary selects scale 1, rounding back to the peak.
    host.x[288] = std::nextafter(448 * 0x1p-127f, 1.0f);
    expected.x[288] = 448 * 0x1p-127f;
    expected.scales[9] = 1;
    // FP32 log2 rounds this quotient to an integer before ceil.
    host.x[320] = 0x1.c00004p-14f;
    expected.x[320] = 0x1.cp-14f;
    expected.scales[10] = 106;
    ifn_dynamic_case log_input = host;
    auto run = [&](size_t n) {
        return ifn_checked_mxfp8_groups(d->x, n, d->scales, 11, stream);
    };
    if (run(351) != cudaErrorInvalidValue ||
        b.copy(b.context, d, &host, sizeof host, IFN_COPY_H2D, stream) ||
        run(352) != cudaSuccess ||
        b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
        b.sync(b.context, stream) || std::memcmp(host.scales, expected.scales, 11) ||
        std::memcmp(host.x, expected.x, 352 * sizeof(float)))
        return 1;
    expected.scales[9] = 0;
    expected.scales[10] = 105;
    if (b.copy(b.context, d, &log_input, sizeof log_input, IFN_COPY_H2D, stream) ||
        ifn_checked_log2_groups(d->x, 352, d->scales, 11, stream) != cudaSuccess ||
        b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
        b.sync(b.context, stream) || std::memcmp(host.scales, expected.scales, 11) ||
        std::memcmp(host.x, expected.x, 352 * sizeof(float)))
        return 1;
    std::puts("full E8M0 minimum scale, ties and boundary bitwise pass");
    return 0;
}

static int ifn_group_replay(const ifn_device_backend &b, void *stream, ifn_dynamic_case *d,
                            std::FILE *input, bool log_scale) {
    // All five positions, 28 routed layers, latent plus ten W2 inputs.
    constexpr size_t groups = 5 * 28 * (768 + 10 * 4096) / 32;
    ifn_dynamic_case host = {}, expected = {};
    auto convert = log_scale ? ifn_checked_log2_groups : ifn_checked_mxfp8_groups;
    size_t errors = 0, scale_errors = 0;
    for (size_t start = 0; start < groups; start += 129) {
        size_t rows = groups - start < 129 ? groups - start : 129;
        for (size_t i = 0; i < rows; ++i) {
            if (std::fread(host.x + i * 32, sizeof(float), 32, input) != 32 ||
                std::fread(expected.x + i * 32, sizeof(float), 32, input) != 32 ||
                std::fread(expected.scales + i, 1, 1, input) != 1 || expected.scales[i] == 255)
                return 1;
        }
        if (b.copy(b.context, d, &host, sizeof host, IFN_COPY_H2D, stream) ||
            convert(d->x, rows * 32, d->scales, rows, stream) != cudaSuccess ||
            b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
            b.sync(b.context, stream))
            return 1;
        for (size_t i = 0; i < rows; ++i)
            scale_errors += host.scales[i] != expected.scales[i];
        for (size_t i = 0; i < rows * 32; ++i) {
            if (!std::isfinite(expected.x[i]) ||
                std::memcmp(host.x + i, expected.x + i, sizeof(float))) {
                if (!errors)
                    std::printf("first conversion mismatch %zu %a %a\n", start * 32 + i,
                                (double)host.x[i], (double)expected.x[i]);
                ++errors;
            }
        }
    }
    if (std::fgetc(input) != EOF || std::ferror(input))
        return 1;
    std::printf("MXFP8 mismatches: %zu/%zu values, %zu/%zu scales\n", errors, groups * 32,
                scale_errors, groups);
    return errors || scale_errors;
}

static int ifn_dynamic_check(std::FILE *input, bool log_scale) {
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
                 b.allocate(b.context, &storage, sizeof(ifn_dynamic_case)) ||
                 ifn_dynamic_trial(b, stream, static_cast<ifn_dynamic_case *>(storage)) ||
                 ifn_minimum_scale_trial(b, stream, static_cast<ifn_dynamic_case *>(storage)) ||
                 (input && ifn_group_replay(b, stream, static_cast<ifn_dynamic_case *>(storage),
                                             input, log_scale));
    if (stream && b.sync(b.context, stream))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}

#if defined(IFN_MX4_SUBGROUP_CONTROL) || defined(IFN_MX8_VECTOR_CONTROL)
/* CPU replay uses the scalar decoder at unit scale. Each strided subtotal
 * consumes groups in ascending order. Fold upper halves onto lower halves
 * to obtain lane zero independently of the CUDA shuffle implementation. */
template <bool ifn_four>
static int ifn_subgroup_reference(const uint8_t *matrix, const uint8_t *scales, const float *x,
                                  size_t cols, size_t rows, float *expected) {
    const size_t lanes = ifn_four && cols <= 1024 ? 8 : 32;
    const size_t groups = cols / 32;
    const double depth = 32 + (groups + lanes - 1) / lanes + (lanes == 8 ? 3 : 5);
    const double gamma = depth / (0x1p24 - depth);
    double peak = 0, delta = 0;
    for (size_t r = 0; r < rows; ++r) {
        float partial[32] = {};
        double ref = 0, norm = 0;
        for (size_t g = 0; g < groups; ++g) {
            float values[32], dot = 0;
            size_t index = r * groups + g;
            if (scales[index] == 255 ||
                (ifn_four ? ifn_cpu_decode_mxfp4(matrix + index * 16, 127, values)
                          : ifn_cpu_decode_mxfp8(matrix + index * 32, 127, values)))
                return 1;
            float scale = std::ldexp(1.0f, (int)scales[index] - 127);
            for (size_t j = 0; j < 32; ++j) {
                float a = x[g * 32 + j];
                dot = std::fma(values[j], a, dot);
                double term = (double)values[j] * scale * a;
                ref += term;
                norm += std::abs(term);
            }
            partial[g % lanes] = std::fma(dot, scale, partial[g % lanes]);
        }
        for (size_t half = lanes / 2; half; half /= 2)
            for (size_t j = 0; j < half; ++j)
                partial[j] += partial[j + half];
        double error = std::abs(partial[0] - ref);
        if (!std::isfinite(error) || error > gamma * norm + groups * 0x1p-149)
            return 1;
        if (error > peak)
            peak = error;
        double change = std::abs((double)expected[r] - partial[0]);
        if (change > delta)
            delta = change;
        expected[r] = partial[0];
    }
    std::printf("subgroup %s FP64 max %.9g ordered delta %.9g\n",
                ifn_four ? "MXFP4" : "MXFP8", peak, delta);
    return 0;
}
#endif

#ifdef IFN_BF16_OCTET_CONTROL
/* Replay by column using the scalar BF16 decoder. Bound unrounded dots
 * against FP64 independently of both FP32 accumulation schedules. */
static int ifn_octet_reference(const uint8_t *matrix, const float *x, size_t cols, size_t rows,
                                float *expected) {
    double depth = 8 * ((cols + 255) / 256) + 5;
    double gamma = depth / (0x1p24 - depth);
    double peak = 0, delta = 0;
    for (size_t r = 0; r < rows; ++r) {
        float partial[32] = {};
        double ref = 0, norm = 0;
        for (size_t j = 0; j < cols; ++j) {
            float weight;
            if (ifn_cpu_decode_bf16(matrix + 2 * (r * cols + j), &weight))
                return 1;
            float &lane = partial[j / 8 % 32];
            lane = std::fma(weight, x[j], lane);
            double term = (double)weight * x[j];
            ref += term;
            norm += std::abs(term);
        }
        for (unsigned half = 16; half; half >>= 1)
            for (unsigned i = 0; i < half; ++i)
                partial[i] += partial[i + half];
        double error = std::abs(partial[0] - ref);
        if (!std::isfinite(error) || error > gamma * norm + (cols + 31) * 0x1p-149)
            return 1;
        peak = std::fmax(peak, error);
        delta = std::fmax(delta, std::abs((double)expected[r] - partial[0]));
        expected[r] = partial[0];
    }
    std::printf("octet BF16 FP64 max %.9g ordered delta %.9g\n", peak, delta);
    return 0;
}
#endif

#if defined(IFN_MX4_GROUP_CONTROL) && defined(IFN_MX4_SUBGROUP_CONTROL)
static int ifn_indexed_trial(const ifn_device_backend &b, void *stream,
                             const ifn_mxfp4_projection &first, size_t rows, size_t cols,
                             const float *expected) {
    struct ifn_probe {
        ifn_route_work route;
        unsigned invalid;
    } host = {};
    void *storage = nullptr;
    if (b.allocate(b.context, &storage, sizeof host))
        return 1;
    auto d = static_cast<ifn_probe *>(storage);
    ifn_mxfp4_bank bank = {first.weights, first.scales, 2 * first.weight_bytes,
                            2 * first.scale_bytes, first.weight_bytes, first.scale_bytes, 2};
    auto submit = [&](size_t inputs, size_t outputs) {
        return ifn_checked_mxfp4_indexed(&bank, &d->route, 2, first.input, inputs, first.output,
                                         outputs, cols, rows, &d->invalid, stream);
    };
    --bank.scale_bytes;
    int failed = submit(cols, 2 * rows) != cudaErrorInvalidValue;
    ++bank.scale_bytes;
    --bank.weight_bytes;
    failed |= submit(cols, 2 * rows) != cudaErrorInvalidValue;
    ++bank.weight_bytes;
    failed |= submit(cols + 1, 2 * rows) != cudaErrorInvalidValue ||
              submit(cols, 2 * rows - 1) != cudaErrorInvalidValue;
    float result[257];
    auto run = [&]() {
        return b.copy(b.context, d, &host, sizeof host, IFN_COPY_H2D, stream) ||
               submit(cols, 2 * rows) ||
               b.copy(b.context, result, first.output, 2 * rows * sizeof(float), IFN_COPY_D2H,
                      stream) ||
               b.copy(b.context, &host, d, sizeof host, IFN_COPY_D2H, stream) ||
               b.sync(b.context, stream);
    };
    host.route.ids[0] = 1;
    failed |= run() || host.invalid || std::memcmp(result, expected + rows, rows * sizeof(float)) ||
              std::memcmp(result + rows, expected, rows * sizeof(float));
    // Out-of-range ID must not touch the bank. Preserve earlier failures.
    host.route.ids[1] = 2;
    host.invalid = 2;
    failed |= run() || host.invalid != 3;
    for (size_t i = rows; !failed && i < 2 * rows; ++i)
        failed = result[i] != 0;
    host.route.ids[1] = 0;
    host.route.invalid = 1;
    host.invalid = 0;
    failed |= run() || host.invalid != 1;
    for (size_t i = 0; !failed && i < 2 * rows; ++i)
        failed = result[i] != 0;
    if (b.sync(b.context, stream) || b.release(b.context, storage))
        return 1;
    return failed;
}
#endif

static int ifn_compare(const unsigned char *matrix, size_t rows, size_t cols,
                       const uint8_t *scales = nullptr, bool fp4 = false, bool calibrate = false) {
    float x[4096], actual[257], expected[257];
    if (!matrix || !rows || rows > 257 || !cols || cols > 4096 || (scales && cols % 32))
        return 1;
    std::vector<float> divisors;
    if (calibrate) {
        if (fp4 || scales || cols % 32)
            return 1;
        divisors.resize(rows * cols / 32);
        for (size_t i = 0; i < divisors.size(); ++i) {
            double peak = 0;
            for (size_t j = 0; j < 32; ++j) {
                float value;
                if (ifn_cpu_decode_bf16(matrix + 2 * (32 * i + j), &value))
                    return 1;
                peak = std::fmax(peak, std::fabs((double)value));
            }
            divisors[i] = peak ? (float)std::exp2(std::ceil(std::log2(peak / 448))) : 1;
        }
        scales = reinterpret_cast<const uint8_t *>(divisors.data());
    }
    for (size_t j = 0; j < cols; j++)
        x[j] = (float)((int)(j % 97) - 48) / 97;
    float original[4096];
    std::memcpy(original, x, cols * sizeof(float));
    size_t bytes = rows * cols * 2;
    size_t scale_bytes = rows * cols / 32;
    std::vector<uint8_t> packed, powers;
    if (scales && fp4) {
        bytes = rows * cols / 2;
        if (ifn_cpu_mxfp4_linear(matrix, bytes, scales, scale_bytes, x, cols, expected, rows))
            return 1;
#ifdef IFN_MX4_SUBGROUP_CONTROL
        if (ifn_subgroup_reference<true>(matrix, scales, x, cols, rows, expected))
            return 1;
#endif
    } else if (scales) {
        bytes = rows * cols;
        if (scale_bytes < 2)
            return 1;
        packed.resize(bytes);
        powers.resize(scale_bytes);
        for (size_t j = 0; !calibrate && j < cols; j += 32) {
            uint8_t power;
            if (ifn_cpu_dynamic_fp8(x + j, 32, 0, x + j, &power))
                return 1;
        }
        for (size_t r = 0; r < rows; r++) {
            float sum = 0;
            for (size_t j = 0; j < cols; j += 32) {
                size_t k = r * cols + j;
                float decoded[32];
                if (ifn_cpu_pack_mxfp8(matrix + 2 * k, scales + 4 * (k / 32), packed.data() + k,
                                       &powers[k / 32]) ||
                    ifn_cpu_decode_mxfp8(packed.data() + k, powers[k / 32], decoded))
                    return 1;
                for (size_t t = 0; t < 32; t++)
                    sum += decoded[t] * x[j + t];
            }
            expected[r] = sum;
        }
#ifdef IFN_MX8_VECTOR_CONTROL
        if (ifn_subgroup_reference<false>(packed.data(), powers.data(), x, cols, rows, expected))
            return 1;
#endif

    } else {
        for (size_t i = 0; i < rows; i++)
            if (ifn_cpu_bf16_dot(matrix + i * cols * 2, cols * 2, x, cols, expected + i))
                return 1;
#ifdef IFN_BF16_OCTET_CONTROL
        if (cols % 8 == 0 && ifn_octet_reference(matrix, x, cols, rows, expected))
            return 1;
#endif
    }
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *stream = nullptr, *weights = nullptr, *input = nullptr, *output = nullptr;
    void *device_scales = nullptr, *raw = nullptr;
    std::vector<uint8_t> converted(packed.size()), codes(powers.size());
    unsigned invalid = 0;
    int failed =
        b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream) ||
        b.allocate(b.context, &weights, bytes) ||
        b.allocate(b.context, &input, cols * sizeof(float)) ||
        b.allocate(b.context, &output, rows * sizeof(float)) ||
        (packed.empty() && b.copy(b.context, weights, matrix, bytes, IFN_COPY_H2D, stream)) ||
        b.copy(b.context, input, original, cols * sizeof(float), IFN_COPY_H2D, stream);
    if (!failed && scales)
        failed =
            b.allocate(b.context, &device_scales, scale_bytes) ||
            (fp4 && b.copy(b.context, device_scales, scales, scale_bytes, IFN_COPY_H2D, stream));
    if (!failed && !packed.empty()) {
        failed = b.allocate(b.context, &raw, 2 * bytes + 4 * scale_bytes + sizeof(unsigned));
        if (!failed) {
            auto src = static_cast<uint16_t *>(raw);
            auto div = reinterpret_cast<float *>(src + bytes);
            auto flag = reinterpret_cast<unsigned *>(div + scale_bytes);
            auto pack = [&](size_t n) {
                if (calibrate)
                    return ifn_checked_calibrate_mxfp8(src, n, div, scale_bytes,
                                                       static_cast<uint8_t *>(weights),
                                                       static_cast<uint8_t *>(device_scales),
                                                       flag, stream);
                return ifn_checked_pack_mxfp8(src, n, div, scale_bytes,
                                              static_cast<uint8_t *>(weights),
                                              static_cast<uint8_t *>(device_scales), flag, stream);
            };
            auto check = [&]() {
                return pack(bytes) ||
                       b.copy(b.context, &invalid, flag, sizeof invalid, IFN_COPY_D2H, stream) ||
                       b.sync(b.context, stream);
            };
            float bad = 1.5f;
            uint16_t inf = 0x7f80;
            // Underflow and nonfinite peaks must both fail calibration.
            uint16_t tiny[32] = {1};
            if (calibrate && (b.copy(b.context, src, matrix, 2 * bytes, IFN_COPY_H2D, stream) ||
                              b.copy(b.context, src, tiny, sizeof tiny, IFN_COPY_H2D, stream) ||
                              check() || invalid != 1))
                failed = 1;
            failed = failed ||
                pack(bytes - 1) != cudaErrorInvalidValue ||
                b.copy(b.context, src, matrix, 2 * bytes, IFN_COPY_H2D, stream) ||
                b.copy(b.context, div, scales, 4 * scale_bytes, IFN_COPY_H2D, stream) ||
                b.copy(b.context, div, &bad, sizeof bad, IFN_COPY_H2D, stream) ||
                b.copy(b.context, src + 32, &inf, sizeof inf, IFN_COPY_H2D, stream) || check() ||
                invalid != (calibrate ? 1u : 3u) || b.copy(b.context, div, scales, 4, IFN_COPY_H2D, stream) ||
                b.copy(b.context, src + 32, matrix + 64, 2, IFN_COPY_H2D, stream) || check() ||
                invalid ||
                b.copy(b.context, converted.data(), weights, bytes, IFN_COPY_D2H, stream) ||
                b.copy(b.context, codes.data(), device_scales, scale_bytes, IFN_COPY_D2H, stream) ||
                b.sync(b.context, stream) || converted != packed || codes != powers;
        }
    }
    if (!failed && scales && !fp4 && !calibrate) {
        // Device output scratch can hold the temporary per-group scales only
        // when there is enough space. They expire before projection.
        failed = rows * sizeof(float) < cols / 32 ||
                 ifn_cuda::ifn_ordered_dynamic_fp8(static_cast<float *>(input), cols, 32, 0,
                                                   static_cast<uint8_t *>(output), cols / 32,
                                                   stream) != cudaSuccess ||
                 b.copy(b.context, original, input, cols * sizeof(float), IFN_COPY_D2H, stream) ||
                 b.sync(b.context, stream) || std::memcmp(original, x, cols * sizeof(float));
    }
    if (!failed) {
        auto launch = [&](size_t n) {
            if (calibrate)
                return (cudaError_t)ifn_checked_mxfp8_linear(static_cast<uint8_t *>(weights), n,
                    static_cast<uint8_t *>(device_scales), scale_bytes, static_cast<float *>(input),
                    cols, static_cast<float *>(output), rows, stream);
            if (scales)
                return ifn_cuda::ifn_ordered_mx_linear(
                    fp4 ? ifn_cuda::ifn_mx_kind::ifn_e2m1 : ifn_cuda::ifn_mx_kind::ifn_e4m3fn,
                    static_cast<uint8_t *>(weights), n, static_cast<uint8_t *>(device_scales),
                    scale_bytes, static_cast<float *>(input), cols, static_cast<float *>(output),
                    rows, stream);
            return ifn_cuda::ifn_ordered_linear(weights, n, static_cast<float *>(input), cols,
                                                static_cast<float *>(output), rows, stream);
        };
#ifdef IFN_MX4_SUBGROUP_CONTROL
        if (fp4) {
            auto reject = [&](size_t shift, size_t offset) {
                return ifn_cuda::ifn_ordered_mx_linear(
                    ifn_cuda::ifn_mx_kind::ifn_e2m1, static_cast<uint8_t *>(weights) + shift,
                    bytes, static_cast<uint8_t *>(device_scales), scale_bytes,
                    static_cast<float *>(input) + offset, cols, static_cast<float *>(output),
                    rows, stream) != cudaErrorInvalidValue;
            };
            failed = reject(1, 0) || reject(0, 1);
        }
#endif
#ifdef IFN_MX8_VECTOR_CONTROL
        if (scales && !fp4) {
            auto reject = [&](size_t shift, size_t offset) {
                return ifn_cuda::ifn_ordered_mx_linear(
                    ifn_cuda::ifn_mx_kind::ifn_e4m3fn, static_cast<uint8_t *>(weights) + shift,
                    bytes, static_cast<uint8_t *>(device_scales), scale_bytes,
                    static_cast<float *>(input) + offset, cols, static_cast<float *>(output),
                    rows, stream) != cudaErrorInvalidValue;
            };
            failed = failed || reject(1, 0) || reject(0, 1);
        }
#endif
        failed = failed || launch(bytes - 1) != cudaErrorInvalidValue || launch(bytes) != cudaSuccess ||
                 b.copy(b.context, actual, output, rows * sizeof(float), IFN_COPY_D2H, stream);
    }
    if (stream && b.sync(b.context, stream))
        failed = 1;
#ifdef IFN_BF16_OCTET_CONTROL
    if (!failed && !scales) {
        float rounded[257];
        failed = ifn_cuda::ifn_ordered_linear(weights, bytes, static_cast<float *>(input), cols,
                                               static_cast<float *>(output), rows, stream, true) ||
                 b.copy(b.context, rounded, output, rows * sizeof(float), IFN_COPY_D2H, stream) ||
                 b.sync(b.context, stream);
        for (size_t i = 0; !failed && i < rows; ++i) {
            float ref = ifn_nano_round(expected[i]);
            failed = std::memcmp(&ref, &rounded[i], sizeof ref) != 0;
        }
    }
#endif
#ifdef IFN_MX4_GROUP_CONTROL
    if (!failed && fp4 && rows >= 3) {
        // Swap two row ranges, including an incomplete last CTA. The final
        // descriptor must be validated before any part of the batch launches.
        size_t half = (rows - 1) / 2, n = half * cols;
        auto w = static_cast<const uint8_t *>(weights);
        auto sc = static_cast<const uint8_t *>(device_scales);
        auto in = static_cast<const float *>(input);
        auto y = static_cast<float *>(output);
        ifn_mxfp4_projection pair[] = {{w + n / 2, sc + n / 32, in, y, n / 2, n / 32},
                                       {w, sc, in, y + half, n / 2, n / 32}};
        auto submit = [&](unsigned count) {
            return ifn_checked_mxfp4_group(pair, count, cols, half, stream);
        };
        float swapped[257];
        pair[1].scale_bytes--;
        failed = submit(2) != cudaErrorInvalidValue || submit(0) != cudaErrorInvalidValue ||
                 submit(17) != cudaErrorInvalidValue;
        pair[1].scale_bytes++;
#ifdef IFN_MX4_SUBGROUP_CONTROL
        pair[1].input = in + 1;
        failed = failed || submit(2) != cudaErrorInvalidValue;
        pair[1].input = in;
        pair[1].weights = w + 1;
        failed = failed || submit(2) != cudaErrorInvalidValue;
        pair[1].weights = w;
#endif
        failed = failed || submit(2) ||
                 b.copy(b.context, swapped, output, 2 * half * sizeof(float), IFN_COPY_D2H, stream) ||
                 b.sync(b.context, stream) ||
                 std::memcmp(swapped, expected + half, half * sizeof(float)) ||
                 std::memcmp(swapped + half, expected, half * sizeof(float));
#ifdef IFN_MX4_SUBGROUP_CONTROL
        pair[1].output = y;
        if (!failed)
            failed = ifn_indexed_trial(b, stream, pair[1], half, cols, expected);
#endif
    }
#endif
    if (raw && b.release(b.context, raw))
        failed = 1;
    if (device_scales && b.release(b.context, device_scales))
        failed = 1;
    if (output && b.release(b.context, output))
        failed = 1;
    if (input && b.release(b.context, input))
        failed = 1;
    if (weights && b.release(b.context, weights))
        failed = 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    if (failed)
        return 1;
    for (size_t i = 0; i < rows; i++)
        if (!std::isfinite(actual[i]) || std::memcmp(actual + i, expected + i, sizeof(float))) {
            std::fprintf(stderr, "row %zu expected %.9g got %.9g\n", i, (double)expected[i],
                         (double)actual[i]);
            return 1;
        }
#ifdef IFN_MX4_SUBGROUP_CONTROL
    if (fp4) {
        std::printf("subgroup MXFP4 %zu x %zu bitwise pass\n", rows, cols);
        return 0;
    }
#endif
#ifdef IFN_BF16_OCTET_CONTROL
    if (!scales && cols % 8 == 0) {
        std::printf("octet BF16 %zu x %zu bitwise pass\n", rows, cols);
        return 0;
    }
#endif
#ifdef IFN_MX8_VECTOR_CONTROL
    if (scales && !fp4) {
        std::printf("subgroup MXFP8 %zu x %zu bitwise pass\n", rows, cols);
        return 0;
    }
#endif
    std::printf("ordered %s %zu x %zu bitwise pass\n", scales ? (fp4 ? "MXFP4" : "MXFP8") : "BF16",
                rows, cols);
    return 0;
}

int main(int argc, char **argv) {
    unsigned char matrix[257 * 33 * 2];
    for (size_t i = 0; i < sizeof matrix / 2; i++) {
        matrix[2 * i] = (unsigned char)(i * 13);
        matrix[2 * i + 1] = (unsigned char)(60 + i % 5 + (i % 7 ? 0 : 128));
    }
    bool log_scale = argc == 3 && !std::strcmp(argv[1], "--log2-groups");
    if (argc == 3 && (log_scale || !std::strcmp(argv[1], "--groups"))) {
        std::FILE *input = std::fopen(argv[2], "rb");
        if (!input)
            return 1;
        int failed = ifn_dynamic_check(input, log_scale);
        return std::fclose(input) || failed;
    }
    if (ifn_dynamic_check(nullptr, false) || ifn_compare(matrix, 257, 33))
        return 1;
#ifdef IFN_BF16_OCTET_CONTROL
    if (ifn_compare(matrix, 32, 264) || ifn_compare(matrix, 256, 8))
        return 1;
#endif
#ifdef IFN_MX8_VECTOR_CONTROL
    float divisors[8 * 32];
    for (size_t j = 0; j < 8 * 32; ++j)
        divisors[j] = std::ldexp(1.0f, (int)(j % 9) - 5);
    if (ifn_compare(matrix, 5, 96, reinterpret_cast<uint8_t *>(divisors)) ||
        ifn_compare(matrix, 8, 1024, reinterpret_cast<uint8_t *>(divisors)))
        return 1;
#endif
    uint8_t codes[256], powers[16];
    for (unsigned i = 0; i < 256; i++)
        codes[i] = (uint8_t)i;
    for (unsigned i = 0; i < 16; i++)
        powers[i] = (uint8_t)(i == 0 ? 0 : 120 + i);
    if (ifn_compare(codes, 8, 64, powers, true))
        return 1;
#ifdef IFN_DYNAMIC_WARP_CONTROL
    // Zero group, exactly 448 and the next BF16 number, opposite signs.
    uint16_t boundary[8 * 64] = {};
    boundary[32] = 0x43e0;
    boundary[64] = 0xc3e1;
    boundary[95] = 0x3f98;
    if (ifn_compare(reinterpret_cast<const uint8_t *>(boundary), 8, 64, nullptr, false, true))
        return 1;
#endif
    if (argc == 1)
        return 0;
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {};
    ifn_nano_text text = {};
    int failed = ifn_nano_open(argv[1], 1, nullptr, &owner) || ifn_nano_bind_text(&owner, &text) ||
                 ifn_compare(text.output, 257, 3072) ||
                 ifn_compare(text.blocks[0].gdp.q, 257, 3072) ||
                 ifn_compare(text.blocks[3].router.gate, 257, 3072);
#ifdef IFN_DYNAMIC_WARP_CONTROL
    if (!failed)
        failed = ifn_compare(text.output, 257, 3072, nullptr, false, true);
#endif
    ifn_nano_expert e = {};
    if (!failed)
        failed =
            ifn_nano_bind_expert(owner.shards, 4, 5, 0, &e) ||
            ifn_compare(e.w1.data, 257, 768, e.s1.data, true) ||
            ifn_compare(e.w2.data, 257, 4096, e.s2.data, true) ||
            ifn_compare(text.blocks[0].w1.weight, 257, 3072, text.blocks[0].w1.scale) ||
            ifn_compare(text.blocks[3].sparse.o.weight, 257, 4096, text.blocks[3].sparse.o.scale);
    ifn_nano_close(&owner);
    return failed;
}
