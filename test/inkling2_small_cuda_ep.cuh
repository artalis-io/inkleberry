// Qualification only. Both executors are exclusively reserved for one
// prompt. The layer owner keeps the router, history and ordered reduction.
#ifndef IFN_SMALL_PROMPT_WAVES
#error "Striped prompt execution requires refill waves"
#endif

namespace {
#ifdef IFN_SMALL_EP_SUM
// Experimental order: ascending expert ID per stripe, then one FP32
// addition. Never read uninitialized slots belonging to the other GPU.
__global__ void ifn_small_ep_reduce(float *sum, const float *out, const ifn_small_route *routes,
                                    int gpu, const float *peer) {
    const int row = blockIdx.y;
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = row * ifn_small_width + channel;
    float value = 0.0f;
    for (int slot = 0; slot < ifn_small_router_top; ++slot) {
        if ((routes[row].ids[slot] & 1) == gpu)
            value += out[(row * ifn_small_router_top + slot) * ifn_small_width + channel] *
                     routes[row].coefficients[slot];
    }
    sum[index] = peer ? value + peer[index] : value;
}
#else
// Recycle the dead gate/up rows as a packed return buffer on each GPU.
template<bool gather>
__global__ void ifn_small_ep_move(float *packed, float *slots, const int *order) {
    const int row = ifn_small_pick_row();
    const int col = ifn_small_pick_column() * blockDim.x + threadIdx.x;
    const int src = row * ifn_small_width + col;
    const int dst = order[row] * ifn_small_width + col;
    if constexpr (gather)
        packed[src] = slots[dst];
    else
        slots[dst] = packed[src];
}

#endif

cudaError_t ifn_small_ep_wave(ifn_small_cuda_work *work) {
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    work->waves = true;
    return ifn_small_flush_wave(work);
}
} // namespace

#ifdef IFN_SMALL_EP_SUM
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_ep_sum_version() {
    return 1;
}
#endif

// Borrow the validated host selection only during this owner's current
// prompt. The controller snapshots it before staging can change slots.
extern "C" __attribute__((visibility("default"))) const int *
ifn_small_cuda_ep_picks(const ifn_small_cuda_work *owner, int layer, int rows) {
    if (!owner || rows < 2 || rows > IFN_SMALL_PROMPT_ROWS || owner->pending_rows != rows ||
        owner->pending_layer != layer || !owner->waves)
        return nullptr;
    return owner->ids;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_ep_begin(ifn_small_cuda_work *owner, ifn_small_cuda_work *peer,
                         const uint8_t *resident) {
    if (!owner || !peer || !resident || owner->pending_rows < 2 || owner->waves ||
        owner->early || peer->pending_rows || !peer->expert_table ||
        owner->reuse != 4 || peer->reuse != 4 || (owner->gpu ^ peer->gpu) != 1 ||
        peer->gpu > 1)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(peer->gpu));
    if (!peer->prompt)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&peer->prompt, sizeof(ifn_small_prompt_work)));
    const int rows = owner->pending_rows;
    peer->pending_rows = rows;
    peer->pending_layer = owner->pending_layer;
    // The owner synchronizes routing before exposing the selected IDs.
    IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(peer->prompt->input, peer->gpu,
        owner->prompt->input, owner->gpu, rows * ifn_small_width * sizeof(float), peer->stream));
    IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(peer->prompt->routes, peer->gpu,
        owner->prompt->routes, owner->gpu, rows * sizeof(ifn_small_route), peer->stream));
    for (int i = 0; i < rows * ifn_small_router_top; ++i)
        peer->ids[i] = owner->ids[i];
    for (int id = 0; id < ifn_small_router_experts; ++id) {
        peer->pending_slots[id] = 0;
        if ((id & 1) == peer->gpu && owner->pending_slots[id]) {
            peer->pending_slots[id] = resident[id] ? 2 : 1;
            owner->pending_slots[id] = 0;
        }
    }
    IFN_SMALL_CUDA_TRY(ifn_small_ep_wave(peer));
    return ifn_small_ep_wave(owner);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_ep_join(ifn_small_cuda_work *owner, ifn_small_cuda_work *peer) {
    if (!owner || !peer || owner == peer || !owner->waves || !peer->waves ||
        owner->pending_rows != peer->pending_rows || owner->pending_layer != peer->pending_layer)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_ep_wave(owner));
    IFN_SMALL_CUDA_TRY(ifn_small_ep_wave(peer));
    const int picks = owner->pending_rows * ifn_small_router_top;
    const int remote = peer->wave_done;
    if (owner->wave_done + remote != picks)
        return cudaErrorInvalidValue;
    if (remote) {
        auto *p = peer->prompt;
        auto *q = owner->prompt;
#ifdef IFN_SMALL_EP_SUM
        const int rows = owner->pending_rows;
        ifn_small_ep_reduce<<<dim3(ifn_small_width / 128, rows), 128, 0, peer->stream>>>(
            p->up, p->output, p->routes, peer->gpu, nullptr);
#else
        static_assert(ifn_small_width % 256 == 0);
        const dim3 grid = ifn_small_pick_grid(ifn_small_width / 256, remote);
        ifn_small_ep_move<true><<<grid, 256, 0, peer->stream>>>(p->up, p->output, p->order);
#endif
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(peer->stream));
        IFN_SMALL_CUDA_TRY(cudaSetDevice(owner->gpu));
        // Stream order retires all local users of order and up before reuse.
#ifdef IFN_SMALL_EP_SUM
        IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(q->up, owner->gpu, p->up,
            peer->gpu, rows * ifn_small_width * sizeof(float), owner->stream));
        owner->peer_sum = true;
#else
        IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(q->order, owner->gpu, p->order,
            peer->gpu, remote * sizeof(int), owner->stream));
        IFN_SMALL_CUDA_TRY(cudaMemcpyPeerAsync(q->up, owner->gpu, p->up,
            peer->gpu, remote * ifn_small_width * sizeof(float), owner->stream));
        ifn_small_ep_move<false><<<grid, 256, 0, owner->stream>>>(q->up, q->output, q->order);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
#endif
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(owner->stream));
    }
    IFN_SMALL_CUDA_TRY(ifn_small_cuda_prompt_abort(peer));
    // All picks have been projected before finish_prompt. No late range.
    owner->early = owner->wave_done = picks;
    return cudaSuccess;
}
