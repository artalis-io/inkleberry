// SPDX-License-Identifier: Apache-2.0
// Timing sensitivity only. Frozen probabilities are specific to one input.
// Include the actual standalone kernels. Compile with --default-stream per-thread --fmad=false.
#define IFN_SMALL_SHORT_FRAME
#include "../experimental/small/cuda/inkling2_small_cuda_frame.cu"
#include <cstdlib>
#include <random>
#include <vector>

#define IFN_CHECK(expr) do { auto code = (expr); if (code != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(code)); \
    std::exit(1); } } while (0)

namespace {
struct ifn_slice {
    float state[ifn_depth * ifn_width], query[3 * ifn_width];
    uint16_t gain[3 * ifn_width];
    float logits[3 * ifn_depth], probabilities[3 * ifn_depth], norm[2], final_norm[3];
    float mixed[3 * ifn_width], result[3 * ifn_width];
};

void ifn_sweep(ifn_slice *device, int gpu, bool frozen) {
    for (int i = 0; i < 2 * IFN_SMALL_HALF; ++i) {
        auto &s = device[i];
        const int layer = gpu * IFN_SMALL_HALF + i / 2;
        const bool post = i % 2;
        const bool boundary = post && layer % IFN_SMALL_BLOCK == 0;
        const int branches = !post && layer % IFN_SMALL_BLOCK == IFN_SMALL_BLOCK - 1 ? 3 : 1;
        const int archived = (layer + IFN_SMALL_BLOCK - 1) / IFN_SMALL_BLOCK;
        const int count = archived + 1 + boundary;
        const int items = count * branches;
        const bool query = post || layer != 0;
        if (query) {
            ifn_frame_norm(s.state + archived * ifn_width, s.norm, 1, count - archived);
            ifn_frame_short<true><<<dim3(1, count, branches), 256>>>(
                s.state, s.norm, s.query, s.logits, 1, archived);
            if (!frozen) {
                float host[3 * ifn_depth];
                IFN_CHECK(cudaMemcpy(host, s.logits, items * sizeof(float), cudaMemcpyDeviceToHost));
                ifn_frame_softmax(host, 1, count, branches);
                IFN_CHECK(cudaMemcpy(s.probabilities, host, items * sizeof(float), cudaMemcpyHostToDevice));
            }
            ifn_frame_mix<<<dim3(ifn_width / 256, branches), 256>>>(
                s.state, s.norm, s.probabilities, s.mixed, 1, archived, count);
        }
        auto *input = query ? s.mixed : s.state;
        ifn_frame_norm(input, s.final_norm, 1, branches);
        ifn_frame_finish<<<dim3(ifn_width / 256, branches), 256>>>(
            input, s.final_norm, s.gain, s.result, 1);
        IFN_CHECK(cudaGetLastError());
    }
}

void ifn_bench(int gpu, bool quick) {
    IFN_CHECK(cudaSetDevice(gpu));
    std::mt19937 rng(1543 + gpu);
    std::vector<ifn_slice> initial(2 * IFN_SMALL_HALF);
    for (auto &s : initial) {
        for (auto &v : s.state)
            v = float(int(rng() % 8192) - 4096) / 4096;
        for (auto &v : s.query)
            v = float(int(rng() % 8192) - 4096) / 4096;
        for (auto &v : s.gain)
            v = uint16_t(0x3f00 + rng() % 256);
    }
    const size_t bytes = initial.size() * sizeof(ifn_slice);
    ifn_slice *device = nullptr;
    IFN_CHECK(cudaMalloc(&device, bytes));
    IFN_CHECK(cudaMemcpy(device, initial.data(), bytes, cudaMemcpyHostToDevice));
    auto reference = initial;
    ifn_sweep(device, gpu, false);
    IFN_CHECK(cudaMemcpy(reference.data(), device, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < reference.size(); ++i) {
        const auto &s = reference[i];
        const int branches = i % 12 == 10 ? 3 : 1;
        for (int j = 0; j < branches * ifn_width; ++j)
            if (!std::isfinite(s.result[j]))
                std::exit(2);
        std::memcpy(initial[i].probabilities, s.probabilities, sizeof(s.probabilities));
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    IFN_CHECK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
    ifn_sweep(device, gpu, true);
    IFN_CHECK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
    size_t nodes = 0;
    IFN_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
    if (nodes != initial.size() * 5 - (gpu ? 0 : 3))
        std::exit(3);
    IFN_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    auto output = initial;
    for (int round = -1; round < (quick ? 1 : 24); ++round) {
        for (int j = 0; j < 3; ++j) {
            const int arm = (j + round + 3) % 3;
            IFN_CHECK(cudaMemcpy(device, initial.data(), bytes, cudaMemcpyHostToDevice));
            const auto start = std::chrono::steady_clock::now();
            if (arm == 2)
                IFN_CHECK(cudaGraphLaunch(exec, cudaStreamPerThread));
            else
                ifn_sweep(device, gpu, arm == 1);
            IFN_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
            const auto elapsed = std::chrono::steady_clock::now() - start;
            IFN_CHECK(cudaMemcpy(output.data(), device, bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(reference.data(), output.data(), bytes) != 0)
                std::exit(4);
            if (round >= 0)
                std::printf("%d %d %d %.6f\n", gpu, round, arm,
                            std::chrono::duration<double, std::milli>(elapsed).count());
        }
    }
    IFN_CHECK(cudaGraphExecDestroy(exec));
    IFN_CHECK(cudaGraphDestroy(graph));
    IFN_CHECK(cudaFree(device));
}
}

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "quick") != 0))
        return 2;
    for (int gpu = 0; gpu < 2; ++gpu)
        ifn_bench(gpu, argc > 1);
}
