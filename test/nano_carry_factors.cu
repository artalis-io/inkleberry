/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private fixed-input diagnostic for the 26-position carry trace. */
#include "engine/device_cuda.h"
#include "ordered_gdp.cuh"
#include <cstdio>
#include <memory>

namespace ifn_cuda {
constexpr unsigned ifn_heads = 26 * 32 * 24;

struct ifn_factors {
    float inputs[ifn_heads][6];
    double outputs[ifn_heads][4];
};

static __global__ void ifn_carry_factors(ifn_factors *data) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ifn_heads)
        return;
    const auto *x = data->inputs[i];
    data->outputs[i][0] = ifn_gdp_decay(x[0], x[1], x[2]);
    for (unsigned j = 0; j < 3; j++)
        data->outputs[i][j + 1] = ifn_gdp_gate(x[j + 3]);
}
} // namespace ifn_cuda

int main() {
    auto host = std::make_unique<ifn_cuda::ifn_factors>();
    if (std::fread(host->inputs, 1, sizeof host->inputs, stdin) != sizeof host->inputs ||
        std::fgetc(stdin) != EOF || std::ferror(stdin))
        return 1;
    auto b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, nullptr};
    void *s = nullptr, *storage = nullptr;
    int failed = b.enter(b.context, 0, &scope) || b.stream_create(b.context, &s) ||
                 b.allocate(b.context, &storage, sizeof *host) ||
                 b.copy(b.context, storage, host->inputs, sizeof host->inputs, IFN_COPY_H2D, s);
    if (!failed) {
        auto *d = static_cast<ifn_cuda::ifn_factors *>(storage);
        ifn_cuda::ifn_carry_factors<<<(ifn_cuda::ifn_heads + 127) / 128, 128, 0,
                                      static_cast<cudaStream_t>(s)>>>(d);
        failed = cudaGetLastError() != cudaSuccess || b.copy(b.context, host->outputs, d->outputs,
                                                             sizeof host->outputs, IFN_COPY_D2H, s);
    }
    if (s && b.sync(b.context, s))
        failed = 1;
    if (storage && b.release(b.context, storage))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    return failed ||
           std::fwrite(host->outputs, 1, sizeof host->outputs, stdout) != sizeof host->outputs ||
           std::fflush(stdout);
}
