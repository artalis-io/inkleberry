// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void ifn_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct ifn_fixture {
    unsigned seed = 127;
    std::vector<void *> buffers;

    template<class T = float> T *make(size_t count) {
        std::vector<T> host(count);
        for (auto &x : host) {
            seed = 1664525u * seed + 1013904223u;
            x = T(float(int(seed >> 16) - 32768) / 16384);
        }
        T *ptr;
        ifn_check(cudaMalloc(&ptr, count * sizeof(T)));
        buffers.push_back(ptr);
        ifn_check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }

    ~ifn_fixture() {
        for (auto ptr : buffers)
            ifn_check(cudaFree(ptr));
    }
};
}
