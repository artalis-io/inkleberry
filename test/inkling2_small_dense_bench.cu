// SPDX-License-Identifier: Apache-2.0
// Isolated Small dense projections. No model or checkpoint needed.
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void ifn_require_at(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "Dense qualification failed on line %d\n", line);
        std::exit(1);
    }
}

#define IFN_REQUIRE(test) ifn_require_at((test), __LINE__)

void ifn_shape(ifn_small_cuda_sequence *s, int rows, int cols, int count) {
    const int m = rows * count, n = cols * count;
    unsigned seed = 43;
    auto sample = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return float(int(seed >> 8) - 8388608) / 8388608.f;
    };
    std::vector<__nv_bfloat16> matrix(rows * cols);
    std::vector<float> x(n), reference(m), candidate(m);
    for (auto &v : matrix)
        v = __float2bfloat16(sample() / 64.f);
    for (auto &v : x)
        v = sample();
    float *in = s->scratch, *out = in + n;
    IFN_REQUIRE(!cudaMemcpyAsync(in, x.data(), n * sizeof(float), cudaMemcpyHostToDevice, s->stream));
    IFN_REQUIRE(!cudaMemcpyAsync(s->matrix, matrix.data(), matrix.size() * 2, cudaMemcpyHostToDevice, s->stream));
    cudaEvent_t start, end;
    IFN_REQUIRE(!cudaEventCreate(&start) && !cudaEventCreate(&end));
    // Bracket a wide product with four 128-row products on identical
    // inputs. Require every projected element to match before timing use.
    std::vector<float> control;
    for (int arm : {0, 3, 1, 4, 2}) {
        if (arm >= 3 && count != 512)
            continue;
        std::vector<float> samples;
        for (int rep = -3; rep < 12; ++rep) {
            IFN_REQUIRE(!cudaEventRecord(start, s->stream));
            if (arm == 1) {
                IFN_REQUIRE(!ifn_dense_product(s->blas, s->stream, s->tc, s->matrix, in, out, rows, cols, count));
            } else if (arm >= 3) {
                for (int i = 0; i < count; i += 128)
                    IFN_REQUIRE(!ifn_dense_product(s->blas, s->stream, s->tc, s->matrix,
                                                   in + i * cols, out + i * rows, rows, cols, 128));
            } else {
                ifn_small_dense_tile<<<dim3(rows / 16, count / 16), 128, 0, s->stream>>>(
                    s->matrix, in, out, rows, cols);
                IFN_REQUIRE(!cudaGetLastError());
            }
            IFN_REQUIRE(!cudaEventRecord(end, s->stream) && !cudaEventSynchronize(end));
            float ms;
            IFN_REQUIRE(!cudaEventElapsedTime(&ms, start, end));
            if (rep >= 0)
                samples.push_back(ms);
            auto &target = arm >= 3 ? control : arm == 1 ? candidate : reference;
            std::vector<float> actual(m);
            IFN_REQUIRE(!cudaMemcpy(actual.data(), out, m * sizeof(float), cudaMemcpyDeviceToHost));
            if (rep == -3 && arm != 2 && arm != 4)
                target = actual;
            IFN_REQUIRE(target == actual);
        }
        std::sort(samples.begin(), samples.end());
        std::printf("%d %d %d %d %.6f %.6f %.6f\n", rows, cols, count, arm,
                    samples.front(), .5 * (samples[5] + samples[6]), samples.back());
    }
    if (count == 512)
        IFN_REQUIRE(control == candidate);
    IFN_REQUIRE(!cudaEventDestroy(start) && !cudaEventDestroy(end));
    double energy = 0, errors[2]{}, peak[2]{};
    // Sample all prompt positions, including both ends of each output.
    for (int b = 0; b < count; ++b) {
        for (int r = 0; r < 32; ++r) {
            const int row = r * (rows - 1) / 31;
            double dot = 0;
            for (int k = 0; k < cols; ++k)
                dot += double(__bfloat162float(matrix[row * cols + k])) * x[b * cols + k];
            energy += dot * dot;
            for (int t = 0; t < 2; ++t) {
                const double error = (t ? candidate : reference)[b * rows + row] - dot;
                errors[t] += error * error;
                peak[t] = std::max(peak[t], std::fabs(error));
            }
        }
    }
    for (int t = 0; t < 2; ++t) {
        const double l2 = std::sqrt(errors[t] / energy);
        std::printf("fp64 %d %d %d %d %.8g %.8g\n", rows, cols, count, t, l2, peak[t]);
        IFN_REQUIRE(std::isfinite(l2) && l2 < 1e-5);
    }
}
} // namespace

int main() {
    ifn_small_cuda_sequence *s = nullptr;
    IFN_REQUIRE(!ifn_small_cuda_sequence_create(0, 64, &s));
    for (int count : {16, 32, 512}) {
        if (count > IFN_SMALL_ATTENTION_ROWS)
            continue;
        for (int rows : {768, 1024, 6144})
            ifn_shape(s, rows, 4608, count);
        ifn_shape(s, 4608, 6144, count);
    }
    IFN_REQUIRE(!ifn_small_cuda_sequence_destroy(s));
}
