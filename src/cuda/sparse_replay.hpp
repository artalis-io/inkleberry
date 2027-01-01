/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Same translation unit as the captured sparse kernels for function identity. */
#include "../engine/ordered/replay.h"

namespace ifn_cuda {
/* Logit scratch is dead until the final readout. Both integers are exactly
 * representable in FP32 and consumed before that overwrite. */
static __global__ void ifn_step_inputs(ifn_replay_inputs *params, unsigned token, unsigned position) {
#ifdef IFN_FIXED_REPLAY_CONTROL
    params->inputs[0] = (float)token;
    params->inputs[1] = (float)position;
    params->visible = position + 1;
    params->span = 1u << (32 - __clz(position));
#else
    params[0] = (float)token;
    params[1] = (float)position;
#endif
}
static __global__ void ifn_table_broadcast(const uint16_t *table, const float *params, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = __uint_as_float((unsigned)table[(unsigned)params[0] * 3072 + i] << 16);
    for (unsigned j = 0; j < 3; j++)
        out[j * 3072 + i] = x;
}

#ifndef IFN_FIXED_REPLAY_CONTROL
static int ifn_sparse_nodes(ifn_ordered_replay *p, cudaGraph_t graph) {
    cudaGraphNode_t nodes[2048];
    size_t n = 0;
    if (cudaGraphGetNodes(graph, nullptr, &n) || !n || n > 2048 ||
        cudaGraphGetNodes(graph, nodes, &n))
        return 1;
    unsigned a = 0, b = 0, c = 0;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(nodes[i], &type))
            return 1;
        if (type != cudaGraphNodeTypeKernel)
            continue;
        cudaKernelNodeParams k{};
        if (cudaGraphKernelNodeGetParams(nodes[i], &k))
            return 1;
        if (k.func == (void *)ifn_index_warp_scores) {
            if (a == 8) return 1;
            p->index[a++] = nodes[i];
        } else if (k.func == (void *)ifn_bitonic_indices) {
            if (b == 8) return 1;
            p->select[b++] = nodes[i];
        } else if (k.func == (void *)ifn_head_softmax<0> ||
                   k.func == (void *)ifn_head_softmax<32>) {
            if (c == 8) return 1;
            p->attention[c++] = nodes[i];
        }
    }
    return a != 8 || b != 8 || c != 8;
}

static int ifn_sparse_patch(ifn_ordered_replay *p, unsigned visible) {
    auto exec = static_cast<cudaGraphExec_t>(p->exec);
    unsigned count = visible > 2048 ? 2048 : visible, span = 1;
    while (span < visible)
        span *= 2;
    for (unsigned i = 0; i < 8; ++i) {
        auto index = static_cast<cudaGraphNode_t>(p->index[i]);
        auto select = static_cast<cudaGraphNode_t>(p->select[i]);
        auto attention = static_cast<cudaGraphNode_t>(p->attention[i]);
        cudaKernelNodeParams k{};
        if (cudaGraphKernelNodeGetParams(index, &k))
            return 1;
        k.gridDim.x = visible;
        if (cudaGraphExecKernelNodeSetParams(exec, index, &k) ||
            cudaGraphKernelNodeGetParams(select, &k) || !k.kernelParams)
            return 1;
        void *args[] = {&visible, &count, &span, k.kernelParams[3]};
        k.kernelParams = args;
        k.sharedMemBytes = span * sizeof(unsigned);
        if (cudaGraphExecKernelNodeSetParams(exec, select, &k) ||
            cudaGraphKernelNodeGetParams(attention, &k) || !k.kernelParams)
            return 1;
        void **v = k.kernelParams;
        void *head[] = {v[0], v[1], &count, v[3], v[4], v[5]};
        k.kernelParams = head;
        k.func = count <= 128 ? (void *)ifn_head_softmax<0> : (void *)ifn_head_softmax<32>;
        if (cudaGraphExecKernelNodeSetParams(exec, attention, &k))
            return 1;
    }
    return 0;
}
#endif
} // namespace ifn_cuda

extern "C" int ifn_checked_capture_begin(void *stream) {
    return cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal);
}
extern "C" int ifn_checked_capture_end(ifn_ordered_replay *p, void *stream, int discard) {
    cudaGraph_t graph = nullptr;
    auto err = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph);
    p->graph = graph;
    if (err || !graph || discard)
        return 1;
#ifndef IFN_FIXED_REPLAY_CONTROL
    if (ifn_cuda::ifn_sparse_nodes(p, graph))
        return 1;
#endif
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    p->exec = exec;
    return err || !exec;
}
extern "C" int ifn_checked_capture_embed(const uint16_t *table, const float *params,
                                         float *rows, void *stream) {
    ifn_cuda::ifn_table_broadcast<<<12, 256, 0, static_cast<cudaStream_t>(stream)>>>(table, params, rows);
    return cudaGetLastError();
}
extern "C" int ifn_checked_replay(ifn_ordered_replay *p, ifn_replay_inputs *params, unsigned token,
                                  unsigned position, void *stream) {
    if (!p || !p->exec || !params || !stream || token >= 262144 || position >= 8192)
        return 1;
#ifndef IFN_FIXED_REPLAY_CONTROL
    if (ifn_cuda::ifn_sparse_patch(p, position + 1))
        return 1;
#endif
    auto s = static_cast<cudaStream_t>(stream);
    ifn_cuda::ifn_step_inputs<<<1, 1, 0, s>>>(params, token, position);
    if (cudaGetLastError() || cudaGraphLaunch(static_cast<cudaGraphExec_t>(p->exec), s))
        return 1;
    ++p->launches;
    return 0;
}
extern "C" int ifn_checked_release_exec(void *p) {
    return cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(p));
}
extern "C" int ifn_checked_release_graph(void *p) {
    return cudaGraphDestroy(static_cast<cudaGraph_t>(p));
}
