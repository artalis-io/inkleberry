// SPDX-License-Identifier: Apache-2.0
// Small qualification only. The peer may own all eight picks on all four rows.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <vector>

int main() {
    constexpr int picks = 4 * ifn_small_router_top;
    constexpr int width = ifn_small_width;
    constexpr size_t bytes = picks * width * sizeof(float);
    static_assert(ifn_small_trailer && ifn_small_prompt_work::decode_slots >= picks);
    static_assert(ifn_small_stripe_width(4) && !ifn_small_stripe_width(3));
    float *source = nullptr, *output = nullptr;
    int *order = nullptr;
    IFN_SMALL_CUDA_TRY(cudaMalloc(&source, bytes));
    IFN_SMALL_CUDA_TRY(cudaMalloc(&output, bytes));
    IFN_SMALL_CUDA_TRY(cudaMalloc(&order, picks * sizeof(int)));
    std::vector<float> input(picks * width), result(input.size());
    int indices[picks];
    for (int i = 0; i < picks; ++i)
        indices[i] = (13 * i + 31) % picks;
    for (int i = 0; i < picks * width; ++i)
        input[i] = float(i + 1);
    IFN_SMALL_CUDA_TRY(cudaMemcpy(source, input.data(), bytes, cudaMemcpyHostToDevice));
    IFN_SMALL_CUDA_TRY(cudaMemcpy(order, indices, sizeof(indices), cudaMemcpyHostToDevice));
    for (int n = 1; n <= picks; ++n) {
        float *packet = nullptr;
        IFN_SMALL_CUDA_TRY(cudaMalloc(&packet, n * (width + 1) * sizeof(float)));
        IFN_SMALL_CUDA_TRY(cudaMemset(output, 0, bytes));
        const dim3 grid = ifn_small_pick_grid(width / 256, n);
        ifn_small_ep_move<true, true><<<grid, 256>>>(packet, source, order, n);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        ifn_small_ep_move<false, true><<<grid, 256>>>(packet, output, nullptr, n);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost));
        IFN_SMALL_CUDA_TRY(cudaFree(packet));
        for (int i = 0; i < picks; ++i)
            for (int j = 0; j < width; ++j) {
                int k = indices[i] * width + j;
                if (result[k] != (i < n ? input[k] : 0.0f))
                    return 1;
            }
    }
    IFN_SMALL_CUDA_TRY(cudaFree(order));
    IFN_SMALL_CUDA_TRY(cudaFree(output));
    return cudaFree(source);
}
