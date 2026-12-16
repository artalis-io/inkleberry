/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Experimental Small long-prompt storage. One owner per prompt.
 * Each window stores normalized blocks followed by the raw hidden row,
 * transposed as [depth, channel, token]. */
struct ifn_small_frames {
    int length;
    float *base[2]{};
    float *scratch[2]{};
    float scores[3 * ifn_depth * IFN_SMALL_PROMPT_ROWS];
};

namespace {
constexpr int ifn_first_depth = 1 + IFN_SMALL_HALF / IFN_SMALL_BLOCK;
constexpr int ifn_tile = IFN_SMALL_PROMPT_ROWS * ifn_width;
constexpr int ifn_scratch = 6 * ifn_tile + 6 * ifn_width +
                            (3 * ifn_depth + 5) * IFN_SMALL_PROMPT_ROWS;

__global__ void ifn_frame_update(float *hidden, const float *input, int rows, bool replace) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = (i % ifn_width) * rows + i / ifn_width;
    hidden[j] = replace ? input[i] : input[i] + hidden[j];
}

__global__ void ifn_frame_archive(float *hidden, const float *norm, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    hidden[i] *= norm[i % rows];
}

__global__ void ifn_frame_unpack(const float *state, int rows, float *output, bool last) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = last ? rows - 1 : i / ifn_width;
    output[i] = state[(i % ifn_width) * rows + r];
}
} // namespace

extern "C" int ifn_small_frames_free(ifn_small_frames *f) {
    if (!f)
        return cudaSuccess;
    int status = 0;
    for (int gpu = 0; gpu < 2; ++gpu)
        if (f->base[gpu]) {
            auto result = cudaSetDevice(gpu);
            if (!result)
                result = cudaFree(f->base[gpu]);
            if (result)
                status = result;
        }
    delete f;
    return status;
}

extern "C" int ifn_small_frames_create(ifn_small_frames **out, int length) {
    if (!out || *out || length < 2 || length > IFN_SMALL_MAX_PROMPT)
        return cudaErrorInvalidValue;
    auto *f = new (std::nothrow) ifn_small_frames;
    if (!f)
        return cudaErrorMemoryAllocation;
    f->length = length;
    for (int gpu = 0; gpu < 2; ++gpu) {
        const size_t elements = size_t(length) * ifn_width * (gpu ? ifn_depth : ifn_first_depth);
        auto status = cudaSetDevice(gpu);
        if (!status)
            status = cudaMalloc(&f->base[gpu], (elements + ifn_scratch) * sizeof(float));
        if (status) {
            ifn_small_frames_free(f);
            return status;
        }
        f->scratch[gpu] = f->base[gpu] + elements;
    }
    *out = f;
    return cudaSuccess;
}

// Only the current layer may borrow the result tile. Attention consumes
// all branches for a chunk before replacing branch zero. The expert
// callback likewise finishes reading the router input before writing.
extern "C" float *ifn_small_frames_rows(ifn_small_frames *f, int layer) {
    if (!f || layer < 0 || layer >= IFN_SMALL_LAYERS)
        return nullptr;
    return f->scratch[layer >= IFN_SMALL_HALF] + 3 * ifn_tile;
}

// Phase 0 prepares attention, 1 consumes attention and prepares experts,
// 2 adds expert output and optionally reads the frame for the CPU oracle.
extern "C" int ifn_small_frames_run(ifn_small_frames *f, int layer, int offset, int rows,
    const uint8_t *const *weights, ifn_small_frame *frames, float *data, int phase, bool check) {
    if (!f || layer < 0 || layer >= IFN_SMALL_LAYERS || offset < 0 || rows < 2 ||
        rows > IFN_SMALL_PROMPT_ROWS || offset > f->length - rows || !weights ||
        !frames || !data || phase < 0 || phase > 2)
        return cudaErrorInvalidValue;
    const int gpu = layer >= IFN_SMALL_HALF;
    IFN_FRAME_TRY(cudaSetDevice(gpu));
    const int size = rows * ifn_width;
    const int archived = (layer + IFN_SMALL_BLOCK - 1) / IFN_SMALL_BLOCK;
    const bool boundary = phase != 0 && layer % IFN_SMALL_BLOCK == 0;
    const int count = archived + 1 + boundary;
    const int branches = phase == 0 && weights[12] ? 3 : 1;
    auto *state = f->base[gpu] + size_t(offset) * ifn_width * (gpu ? ifn_depth : ifn_first_depth);
    auto *hidden = state + (count - 1) * size;
    auto *mixed = f->scratch[gpu];
    auto *result = ifn_small_frames_rows(f, layer);
    const bool borrowed = data == result;
    if (borrowed && check)
        return cudaErrorInvalidValue;
    auto *q = result + 3 * ifn_tile;
    auto *gain = reinterpret_cast<uint16_t *>(q + 3 * ifn_width);
    auto *scores = q + 6 * ifn_width;
    auto *norm = scores + 3 * ifn_depth * IFN_SMALL_PROMPT_ROWS;
    auto *final_norm = norm + 2 * IFN_SMALL_PROMPT_ROWS;
    if (phase == 0 && layer == IFN_SMALL_HALF) {
        const auto *from = f->base[0] + size_t(offset) * ifn_width * ifn_first_depth;
        IFN_FRAME_TRY(cudaMemcpyPeer(state, 1, from, 0, size_t(size) * ifn_first_depth * sizeof(float)));
    }
    if (phase || !layer) {
        if (phase && !borrowed)
            IFN_FRAME_TRY(cudaMemcpy(mixed, data, size * sizeof(float), cudaMemcpyHostToDevice));
        else if (!phase)
            IFN_FRAME_TRY(cudaMemcpy2D(mixed, ifn_width * sizeof(float), frames, sizeof(*frames),
                ifn_width * sizeof(float), rows, cudaMemcpyHostToDevice));
        ifn_frame_update<<<size / 256, 256>>>(hidden, borrowed && phase ? result : mixed, rows, !phase || (phase == 1 && boundary));
        IFN_FRAME_TRY(cudaGetLastError());
    }
    if (phase == 2) {
        const bool last = !check && layer == IFN_SMALL_LAYERS - 1 && offset + rows == f->length;
        if (check || last) {
            // Export one component at a time to the same bounded scratch.
            for (int d = 0; d < count; ++d) {
                const int src = (d + count - 1) % count;
                ifn_frame_unpack<<<(last ? ifn_width : size) / 256, 256>>>(
                    state + src * size, rows, mixed, last);
                IFN_FRAME_TRY(cudaGetLastError());
                float *out = last ? frames[rows - 1].hidden : data;
                if (!check && d)
                    out = frames[rows - 1].normalized_blocks[d - 1];
                IFN_FRAME_TRY(cudaMemcpy(out, mixed, (last ? ifn_width : size) * sizeof(float),
                                         cudaMemcpyDeviceToHost));
                if (check)
                    for (int r = 0; r < rows; ++r) {
                        auto *want = d ? frames[r].normalized_blocks[d - 1] : frames[r].hidden;
                        if (std::memcmp(data + r * ifn_width, want, ifn_width * sizeof(float)))
                            return cudaErrorInvalidValue;
                    }
            }
        }
        return cudaStreamSynchronize(nullptr);
    }
    const auto *query = weights[phase ? 19 : 14];
    if (!query && count != 1)
        return cudaErrorInvalidValue;
    if (query)
        IFN_FRAME_TRY(cudaMemcpy(q, query, branches * ifn_width * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < branches; ++i)
        IFN_FRAME_TRY(cudaMemcpy(gain + i * ifn_width, weights[phase ? 20 : 15 + i],
                                 ifn_width * sizeof(uint16_t), cudaMemcpyHostToDevice));
    IFN_FRAME_TRY(ifn_frame_project(rows, count, archived, branches, state, mixed, result,
        query ? q : nullptr, gain, scores, norm, final_norm, f->scores));
    if (boundary) {
        ifn_frame_archive<<<size / 256, 256>>>(state + archived * size, norm, rows);
        IFN_FRAME_TRY(cudaGetLastError());
    }
    // Callbacks use independent streams and synchronize before returning.
    if (borrowed)
        return cudaStreamSynchronize(nullptr);
    return cudaMemcpy(data, result, branches * size * sizeof(float), cudaMemcpyDeviceToHost);
}

#if defined(IFN_SMALL_DRAFT_256) || defined(IFN_SMALL_DRAFT_1024)
// After phase 2 the scratch tile is idle. Tap the hidden row feeding
// the next block's last layer. The eighth tap needs the CPU depth mix.
extern "C" int ifn_small_frames_capture(ifn_small_frames *f, int layer, int offset, int rows,
                                        ifn_small_frame *frames, float *taps) {
    if (!f || !frames || !taps || layer < 0 || layer >= IFN_SMALL_LAYERS ||
        offset < 0 || rows < 2 || rows > IFN_SMALL_PROMPT_ROWS ||
        offset > f->length - rows || f->length > IFN_SMALL_VERIFY_CONTEXT)
        return cudaErrorInvalidValue;
    const bool final = layer == IFN_SMALL_LAYERS - 1;
    const int block = layer / IFN_SMALL_BLOCK;
    if (!final && (layer % IFN_SMALL_BLOCK != IFN_SMALL_BLOCK - 2 || block >= IFN_SMALL_BLOCKS - 1))
        return cudaErrorInvalidValue;
    const int gpu = layer >= IFN_SMALL_HALF;
    IFN_FRAME_TRY(cudaSetDevice(gpu));
    const auto *state = f->base[gpu] + size_t(offset) * ifn_width * (gpu ? ifn_depth : ifn_first_depth);
    const int size = rows * ifn_width;
    const size_t bytes = ifn_width * sizeof(float);
    for (int d = 0; d < (final ? ifn_depth : 1); ++d) {
        const int src = d ? d - 1 : block + 1;
        ifn_frame_unpack<<<size / 256, 256>>>(state + src * size, rows, f->scratch[gpu], false);
        IFN_FRAME_TRY(cudaGetLastError());
        float *out = final ? (d ? frames->normalized_blocks[d - 1] : frames->hidden)
                           : taps + block * ifn_width;
        IFN_FRAME_TRY(cudaMemcpy2D(out, final ? sizeof(*frames) : IFN_SMALL_BLOCKS * bytes,
                                   f->scratch[gpu], bytes, bytes, rows, cudaMemcpyDeviceToHost));
    }
    return cudaSuccess;
}
#endif
