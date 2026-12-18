// SPDX-License-Identifier: Apache-2.0
// One protected scan uploader per GPU. Only pageable misses use this ring.
// The owner drains its upload stream before releasing either slot.
struct ifn_small_scan_stage {
    static constexpr size_t capacity = 32u << 20;
    struct slot {
        void *data;
        cudaEvent_t ready;
    } slots[2]{};
    unsigned next = 0;

    cudaError_t upload(cudaStream_t stream, void *target, size_t bytes,
                       const void *const *chunks, const size_t *sizes) {
        if (bytes > capacity)
            return cudaErrorInvalidValue;
        auto &s = slots[next];
        if (!s.data)
            IFN_SMALL_CUDA_TRY(cudaHostAlloc(&s.data, capacity, cudaHostAllocPortable));
        if (!s.ready)
            IFN_SMALL_CUDA_TRY(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
        else
            IFN_SMALL_CUDA_TRY(cudaEventSynchronize(s.ready));

        // The caller has validated the four extents against the destination.
        auto *dst = static_cast<uint8_t *>(s.data);
        for (int i = 0; i < 4; ++i) {
            std::memcpy(dst, chunks[i], sizes[i]);
            dst += sizes[i];
        }
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(target, s.data, bytes, cudaMemcpyHostToDevice, stream));
        IFN_SMALL_CUDA_TRY(cudaEventRecord(s.ready, stream));
        next ^= 1u;
        return cudaSuccess;
    }

    cudaError_t release() {
        cudaError_t result = cudaSuccess;
        for (auto &s : slots) {
            if (s.ready) {
                const auto status = cudaEventDestroy(s.ready);
                if (result == cudaSuccess)
                    result = status;
            }
            if (s.data) {
                const auto status = cudaFreeHost(s.data);
                if (result == cudaSuccess)
                    result = status;
            }
            s = {};
        }
        return result;
    }
};
