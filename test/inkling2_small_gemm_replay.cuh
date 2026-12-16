// SPDX-License-Identifier: Apache-2.0
// Test-only histogram parser, exact comparison and CUDA event replay.
#pragma once
#include <cstdio>
#include <vector>

#define IFN_CHECK(expr) do { if ((expr) != 0) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

namespace {
__global__ void ifn_compare(const float *ref, const float *out, int size, int *failed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && (!isfinite(out[i]) || __float_as_uint(out[i]) != __float_as_uint(ref[i])))
        atomicExch(failed, 1);
}

struct ifn_shape {
    int rows, groups;
};
static int ifn_shapes(std::vector<ifn_shape> &shapes, int limit, int layers) {
    ifn_shape shape{};
    int last = 0, rc;
    long long total = 0;
    while ((rc = std::scanf("%d%d", &shape.rows, &shape.groups)) == 2) {
        if (shape.rows <= last || shape.rows > limit || shape.groups < 1 ||
            (total += (long long)shape.rows * shape.groups) > 32768 * layers * 8)
            return 2;
        last = shape.rows;
        shapes.push_back(shape);
    }
    if (rc != EOF || shapes.empty() || !total || total % (layers * 8))
        return 2;
    std::printf("shapes=%zu picks=%lld\n", shapes.size(), total);
    return 0;
}

template <class Launch, size_t N>
static int ifn_time_shapes(const std::vector<ifn_shape> &shapes, const int (&buckets)[N], int k, int cols,
                           cudaEvent_t start, cudaEvent_t stop, Launch launch) {
    for (int pass = 0; pass < 5; ++pass) {
        int lower = 0;
        for (int upper : buckets) {
            IFN_CHECK(cudaEventRecord(start));
            for (auto s : shapes)
                if (s.rows > lower && s.rows <= upper)
                    for (int i = 0; i < s.groups; ++i)
                        IFN_CHECK(!launch(s.rows));
            IFN_CHECK(cudaEventRecord(stop));
            IFN_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            IFN_CHECK(cudaEventElapsedTime(&ms, start, stop));
            std::printf("%d %d %d %d %.5f\n", k, cols, pass, upper, ms);
            lower = upper;
        }
        std::fflush(stdout);
    }
    return 0;
}
} // namespace
