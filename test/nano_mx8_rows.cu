/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private SM120a projection trial. Compare to the separate FP32
 * projection and BF16 round on exactly the converted input. */
#include "engine/device_cuda.h"
#include "engine/ordered/scaled.h"
#ifdef IFN_MX8_WRITE_CONTROL
#include "engine/ordered/residual.h"
#endif
extern "C" {
#include "platform/host_clock.h"
}
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstring>

namespace ifn_cuda {
struct ifn_shape {
    unsigned rows, cols, copies;
};
constexpr ifn_shape ifn_shapes[] = {
    {256, 3072, 16}, {512, 3072, 8}, {4096, 3072, 36},
    {3072, 4096, 36}, {12288, 3072, 4}, {3072, 12288, 4},
};
constexpr size_t ifn_weight_count() {
    size_t total = 0;
    for (auto shape : ifn_shapes)
        total += size_t(shape.rows) * shape.cols * shape.copies;
    return total;
}
#ifdef IFN_MX8_INPUTS_CONTROL
struct ifn_two_rows {
    alignas(16) float x[2][12288], y[2][3072];
    uint8_t powers[2][384];
};
#endif
struct ifn_fixture {
#ifdef IFN_MX8_INPUTS_CONTROL
    ifn_two_rows separate, joined;
#endif
#ifdef IFN_MX8_WRITE_CONTROL
    float rows[9216], extra[3072];
    float factors[6];
    uint16_t write[3], keep[3];
#endif
    alignas(16) float input[12288], out[12288], reference[12288];
    uint8_t weights[ifn_weight_count()], scales[ifn_weight_count() / 32], powers[384];
};

static __global__ void ifn_fill(ifn_fixture *d) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 12288)
        d->input[i] = float(int(i % 27) - 13) / 8;
    for (size_t j = i; j < sizeof d->weights; j += gridDim.x * blockDim.x) {
        uint32_t bits = uint32_t(j) * 2654435761u;
        d->weights[j] = (bits >> 24) & 0xbf;
        if (j % 32 == 0)
            d->scales[j / 32] = 123 + (bits >> 29);
    }
}

#ifdef IFN_MX8_WRITE_CONTROL
static __global__ void ifn_seed_write(ifn_fixture *d) {
    unsigned i = threadIdx.x;
    for (unsigned k = i; k < 9216; k += blockDim.x)
        d->rows[k] = float(int((k * 17) % 521) - 260) / 16;
    for (unsigned k = i; k < 3072; k += blockDim.x)
        d->extra[k] = float(int(k % 33) - 16) / 8;
    if (i < 3) {
        d->write[i] = i == 1 ? 0xbf60 : 0x3f60 + 0x40 * i;
        d->keep[i] = i == 1 ? 0x3f81 : 0xbf81 - 0x40 * i;
    }
}

static int ifn_trial_write(const ifn_device_backend &b, ifn_fixture *d, void *s) {
    auto stream = static_cast<cudaStream_t>(s);
    ifn_seed_write<<<1, 128, 0, stream>>>(d);
    if (cudaGetLastError() != cudaSuccess ||
        ifn_checked_write_factors(d->write, d->keep, d->factors, s))
        return 1;
    auto run = [&](bool fused, unsigned index, size_t offset) {
        unsigned cols = index < 36 ? 4096 : 12288;
        size_t count = 3072 * cols;
        auto w = d->weights + offset, scales = d->scales + offset / 32;
        const float *extra = index < 28 ? d->extra : nullptr;
        if (!fused)
            return ifn_checked_mxfp8_project(w, count, scales, count / 32, d->input, cols,
                                              d->powers, d->reference, 3072, s) ||
                ifn_checked_stream_write(d->rows, d->reference, extra, d->write, d->keep,
                                         3072, 3, d->reference + 3072, s);
        return ifn_checked_mxfp8_write(w, count, scales, count / 32, d->input, cols,
            d->powers, d->out, 3072, d->rows, extra, d->factors, d->out + 3072, s) != 0;
    };
    if (!ifn_checked_mxfp8_write(d->weights, 4096 * 3072, d->scales, 4096 * 96, d->input,
            4096, d->powers, d->out, 3071, d->rows, nullptr, d->factors, d->out + 3072, s) ||
        !ifn_checked_write_factors(d->write, nullptr, d->factors, s))
        return 1;
    float actual[12288], expected[12288];
    for (unsigned arm = 0; arm <= 6; ++arm) {
        unsigned batch = arm ? 32 : 1;
        for (unsigned rep = 0; rep < (arm ? 8u : 1u); ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned i = 0; i < batch; ++i) {
                size_t offset = 0;
                for (unsigned j = 0; j < 40; ++j) {
                    if (run(arm % 3 == 2, j, offset))
                        return 1;
                    if (!arm && (run(true, j, offset) ||
                        b.copy(b.context, actual, d->out, sizeof actual, IFN_COPY_D2H, s) ||
                        b.copy(b.context, expected, d->reference, sizeof expected, IFN_COPY_D2H, s) ||
                        b.sync(b.context, s) || std::memcmp(actual, expected, sizeof actual)))
                        return 1;
                    offset += 3072 * (j < 36 ? 4096 : 12288);
                }
            }
            if (b.sync(b.context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                std::printf("arm %u us %.3f\n", arm, double(end - start) / 32000);
        }
    }
    std::puts("40 projections and residual writes matched");
    return 0;
}
#endif

#ifdef IFN_MX8_INPUTS_CONTROL
static int ifn_trial_inputs(const ifn_device_backend &b, ifn_fixture *d, void *s) {
    auto project = [&](bool joined, unsigned cols, unsigned rows, size_t offset) {
        auto &v = joined ? d->joined : d->separate;
        size_t n = size_t(cols) * rows;
        auto w = d->weights + offset, scales = d->scales + offset / 32;
        if (joined)
            return ifn_checked_mxfp8_inputs(w, n, scales, n / 32, v.x[0], v.x[1], cols,
                                            v.powers[0], v.powers[1], v.y[0], v.y[1], rows, s) != 0;
        for (unsigned i = 0; i < 2; ++i)
            if (ifn_checked_mxfp8_project(w, n, scales, n / 32, v.x[i], cols, v.powers[i],
                                           v.y[i], rows, s))
                return true;
        return false;
    };
    auto &v = d->joined;
    if (ifn_checked_mxfp8_inputs(d->weights, 256, d->scales, 8, v.x[0], v.x[1], 32,
                                 v.powers[0], v.powers[0], v.y[0], v.y[1], 8, s) !=
        cudaErrorInvalidValue)
        return 1;
    ifn_two_rows seed = {}, a, c;
    for (unsigned j = 0; j < 12288; ++j) {
        seed.x[0][j] = float(int(j % 29) - 14) / 17;
        seed.x[1][j] = j < 32 ? 0.f : float(int(j % 83) - 41) / 3;
    }
    // Both arms start with independent raw inputs. Compare converted rows,
    // power bytes, final projections and untouched tails on odd row counts.
    size_t matrix_offset = 0;
    for (unsigned index = 0; index < 32; ++index) {
        unsigned cols = index < 28 ? 4096 : 12288;
        for (unsigned rows : {3071u, 3072u}) {
            if (b.copy(b.context, &d->separate, &seed, sizeof seed, IFN_COPY_H2D, s) ||
                b.copy(b.context, &d->joined, &seed, sizeof seed, IFN_COPY_H2D, s) ||
                project(false, cols, rows, matrix_offset) ||
                project(true, cols, rows, matrix_offset) ||
                b.copy(b.context, &a, &d->separate, sizeof a, IFN_COPY_D2H, s) ||
                b.copy(b.context, &c, &d->joined, sizeof c, IFN_COPY_D2H, s) ||
                b.sync(b.context, s) || std::memcmp(&a, &c, sizeof a) ||
                !std::memcmp(a.y[0], a.y[1], rows * sizeof(float)))
                return 1;
            for (auto &row : a.y)
                for (float value : row)
                    if (!std::isfinite(value))
                        return 1;
        }
        matrix_offset += size_t(cols) * 3072;
    }
    std::puts("independent input conversions and 64 projections matched");
    // Same 28 shared and four dense W2 matrices for both requests.
    for (unsigned arm = 0; arm < 3; ++arm) {
        for (unsigned rep = 0; rep < 8; ++rep) {
            uint64_t start = ifn_host_now_ns();
            for (unsigned batch = 0; batch < 32; ++batch) {
                size_t offset = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    unsigned cols = i < 28 ? 4096 : 12288;
                    if (project(arm == 1, cols, 3072, offset))
                        return 1;
                    offset += size_t(cols) * 3072;
                }
            }
            if (b.sync(b.context, s))
                return 1;
            uint64_t end = ifn_host_now_ns();
            if (!start || end <= start)
                return 1;
            if (rep)
                std::printf("arm %u us %.3f\n", arm, double(end - start) / 32000);
        }
    }
    return 0;
}
#endif

static int ifn_run_projection(const ifn_device_backend &b, ifn_fixture *d, void *s) {
    ifn_fill<<<1024, 256, 0, static_cast<cudaStream_t>(s)>>>(d);
    if (cudaGetLastError() != cudaSuccess)
        return 1;
    auto project = [&](size_t offset, unsigned rows, unsigned cols) {
        size_t n = size_t(rows) * cols;
        return ifn_checked_mxfp8_project(d->weights + offset, n, d->scales + offset / 32,
                                          n / 32, d->input, cols, d->powers, d->out, rows, s);
    };
    float actual[12288], expected[12288];
    for (auto shape : ifn_shapes) {
        for (unsigned rows : {shape.rows, shape.rows - 1}) {
            size_t n = size_t(rows) * shape.cols;
            int failed = project(0, rows, shape.cols) ||
                ifn_checked_mxfp8_linear(d->weights, n, d->scales, n / 32, d->input,
                                          shape.cols, d->reference, rows, s) ||
                ifn_checked_round_row(d->reference, rows, s) ||
                b.copy(b.context, actual, d->out, rows * sizeof(float), IFN_COPY_D2H, s) ||
                b.copy(b.context, expected, d->reference, rows * sizeof(float), IFN_COPY_D2H, s);
            if (b.sync(b.context, s) || failed || std::memcmp(actual, expected, rows * sizeof(float)))
                return 1;
            for (unsigned i = 0; i < rows; ++i)
                if (!std::isfinite(actual[i]))
                    return 1;
        }
    }
    std::puts("12 projection shapes matched");
#ifdef IFN_MX8_INPUTS_CONTROL
    return ifn_trial_inputs(b, d, s);
#elif defined(IFN_MX8_WRITE_CONTROL)
    return ifn_trial_write(b, d, s);
#else
    for (unsigned rep = 0; rep < 8; ++rep) {
        uint64_t start = ifn_host_now_ns();
        for (unsigned i = 0; i < 32; ++i) {
            size_t offset = 0;
            for (auto shape : ifn_shapes)
                for (unsigned j = 0; j < shape.copies; ++j) {
                    if (project(offset, shape.rows, shape.cols))
                        return 1;
                    offset += size_t(shape.rows) * shape.cols;
                }
        }
        if (b.sync(b.context, s))
            return 1;
        uint64_t end = ifn_host_now_ns();
        if (!start || end <= start)
            return 1;
        if (rep)
            std::printf("projections us %.3f\n", double(end - start) / 32000);
    }
    return 0;
#endif
}
} // namespace ifn_cuda

int main() {
    using namespace ifn_cuda;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof(ifn_fixture)) ||
                 ifn_run_projection(b, static_cast<ifn_fixture *>(storage), s);
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed;
}
