// SPDX-License-Identifier: Apache-2.0
// Isolated shape replay. Compile instead of the projection TU, never link into the engine.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <vector>
#include <algorithm>

#define IFN_CHECK(expr) do { if ((expr) != 0) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

namespace {
constexpr int ifn_rows = 8192, ifn_slots = ifn_rows * 8, ifn_banks = 192;
static_assert(IFN_SMALL_PROMPT_ROWS == 2 * ifn_rows && ifn_small_tc_limbs == 1);

struct ifn_layer_counts {
    int index, picks[2][ifn_banks];
};

__global__ void ifn_replay_check(const float *a, const float *b, int size, int *bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot = (i / ifn_small_width) * (8 * ifn_small_width) + i % ifn_small_width;
    if (i < size && (!isfinite(a[slot]) || __float_as_uint(a[slot]) != __float_as_uint(b[slot])))
        atomicExch(bad, 1);
}

// Finite bytes for either format. Use a distinct synthetic bank per expert.
__global__ void ifn_replay_weights(uint32_t *out, int count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(count)) {
        unsigned v = (i ^ (i >> 16)) * 0x7feb352du;
        out[i] = (v ^ (v >> 15)) & 0xbfbfbfbfu;
    }
}
} // namespace

int main() {
    std::vector<ifn_layer_counts> layers;
    ifn_layer_counts layer{};
    int rc;
    while ((rc = std::scanf("%d", &layer.index)) == 1) {
        if (layer.index < 0 || layer.index >= 48 || layers.size() >= 96)
            return 2;
        for (auto &lane : layer.picks) {
            int sum = 0;
            for (int &count : lane) {
                if (std::scanf("%d", &count) != 1 || count < 0 || count > ifn_rows ||
                    (sum += count) > ifn_slots)
                    return 2;
            }
            if (!sum)
                return 2;
        }
        layers.push_back(layer);
    }
    if (rc != EOF || layers.empty())
        return 2;
    ifn_small_cuda_work *work = nullptr;
    IFN_CHECK(ifn_small_cuda_expert_create(0, &work));
    IFN_CHECK(!work->fixed[0].matches(15) || !work->fixed[1].matches(15));
    IFN_CHECK(cudaMalloc(&work->prompt, sizeof(*work->prompt)));
    auto *p = work->prompt;
    auto stream = work->stream;
    constexpr int width = ifn_small_width, up = width * width, down = up / 2;
    constexpr int stride = up + down;
    constexpr size_t weight_bytes = size_t(stride) * ifn_banks;
    uint8_t *weights = nullptr, *scales = nullptr;
    float *ref = nullptr;
    int *bad = nullptr;
    IFN_CHECK(cudaMalloc(&weights, weight_bytes));
    IFN_CHECK(cudaMalloc(&scales, weight_bytes / 16));
    IFN_CHECK(cudaMalloc(&ref, sizeof(p->output)));
    IFN_CHECK(cudaMalloc(&bad, sizeof(int)));
    IFN_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
    IFN_CHECK(cudaMalloc(&work->expert_table, ifn_banks * sizeof(ifn_small_resident_weights)));
    ifn_replay_weights<<<weight_bytes / 1024, 256, 0, stream>>>(
        reinterpret_cast<uint32_t *>(weights), weight_bytes / 4);
    IFN_CHECK(cudaGetLastError());
    std::vector<float> input(2 * ifn_rows * width);
    unsigned seed = 8543;
    for (float &v : input) {
        seed = 1664525u * seed + 1013904223u;
        v = float(int(seed >> 16) - 32768) / 32768.f;
    }
    IFN_CHECK(cudaMemcpyAsync(p->input, input.data(), sizeof(p->input), cudaMemcpyHostToDevice, stream));
    cudaEvent_t begin, end;
    IFN_CHECK(cudaEventCreate(&begin));
    IFN_CHECK(cudaEventCreate(&end));
    int format = -1;
    ifn_small_resident_weights table[ifn_banks];
    for (auto &item : layers) {
        const int nv = item.index < 40;
        if (format != nv) {
            format = nv;
            IFN_CHECK(cudaMemsetAsync(scales, nv ? 0x28 : 115, weight_bytes / 16, stream));
            for (int i = 0; i < ifn_banks; ++i) {
                auto *base = weights + size_t(i) * stride;
                auto *scale = scales + size_t(i) * (stride / 16);
                table[i] = {base, scale, base + up / (nv ? 2 : 1), scale + up / (nv ? 16 : 32),
                            0.015625f, 0.015625f, nv};
            }
            IFN_CHECK(cudaMemcpyAsync(work->expert_table, table, sizeof(table), cudaMemcpyHostToDevice, stream));
        }
        work->pending_layer = item.index;
        // Assign distinct rows within each expert. The two lanes use disjoint
        // halves of the input and scatter buffers, independent of the order.
        int total = 0, split = 0;
        for (int lane = 0; lane < 2; ++lane) {
            int slot = 0;
            for (int id = 0; id < ifn_banks; ++id) {
                for (int n = 0; n < item.picks[lane][id]; ++n, ++slot) {
                    const int index = lane * ifn_slots + (slot % ifn_rows) * 8 + slot / ifn_rows;
                    work->ids[index] = id;
                    work->order[total++] = index;
                }
            }
            if (!lane)
                split = total;
        }
        std::vector<int> separate(work->order, work->order + total), joint;
        int left = 0, right = split;
        for (int id = 0; id < ifn_banks; ++id) {
            for (int n = 0; n < item.picks[0][id]; ++n)
                joint.push_back(separate[left++]);
            for (int n = 0; n < item.picks[1][id]; ++n)
                joint.push_back(separate[right++]);
        }
        IFN_CHECK(cudaMemsetAsync(p->output, 0xff, sizeof(p->output), stream));
        for (int pass = -1; pass < 5; ++pass) {
            for (int arm = 0; arm < 2; ++arm) {
                const bool combined = (pass > 0 && pass % 2) ? !arm : arm;
                const auto &order = combined ? joint : separate;
                std::memcpy(work->order, order.data(), total * sizeof(int));
                IFN_CHECK(cudaMemcpyAsync(p->order, work->order, total * sizeof(int), cudaMemcpyHostToDevice, stream));
                work->pending_rows = combined ? 2 * ifn_rows : ifn_rows;
                IFN_CHECK(cudaEventRecord(begin, stream));
                IFN_CHECK(ifn_maya_tc_range(work, work->expert_table, 0, combined ? total : split));
                if (!combined)
                    IFN_CHECK(ifn_maya_tc_range(work, work->expert_table, split, total - split));
                IFN_CHECK(cudaEventRecord(end, stream));
                IFN_CHECK(cudaEventSynchronize(end));
                float ms = 0;
                IFN_CHECK(cudaEventElapsedTime(&ms, begin, end));
                if (pass >= 0)
                    std::printf("%d %d %d %d %.6f\n", item.index, pass, int(combined), total, ms);
                else if (!combined) {
                    IFN_CHECK(cudaMemcpyAsync(ref, p->output, sizeof(p->output), cudaMemcpyDeviceToDevice, stream));
                    IFN_CHECK(cudaMemsetAsync(p->output, 0xff, sizeof(p->output), stream));
                } else {
                    // Compare the populated slots only.
                    for (int lane = 0; lane < 2; ++lane) {
                        const int count = lane ? total - split : split;
                        for (int rank = 0; rank * ifn_rows < count; ++rank) {
                            const int rows = std::min(ifn_rows, count - rank * ifn_rows);
                            const int base = (lane * ifn_slots + rank) * width;
                            ifn_replay_check<<<rows * width / 256, 256, 0, stream>>>(
                                ref + base, p->output + base, rows * width, bad);
                            IFN_CHECK(cudaGetLastError());
                        }
                    }
                    int failed = 0;
                    IFN_CHECK(cudaMemcpyAsync(&failed, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
                    IFN_CHECK(cudaStreamSynchronize(stream));
                    IFN_CHECK(failed);
                }
            }
        }
    }
    IFN_CHECK(cudaEventDestroy(begin));
    IFN_CHECK(cudaEventDestroy(end));
    IFN_CHECK(cudaFree(weights));
    IFN_CHECK(cudaFree(scales));
    IFN_CHECK(cudaFree(ref));
    IFN_CHECK(cudaFree(bad));
    IFN_CHECK(ifn_small_cuda_expert_destroy(work));
    return 0;
}
