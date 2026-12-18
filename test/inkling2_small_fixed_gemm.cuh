// SPDX-License-Identifier: Apache-2.0
// Private Small diagnostic. Select once per projection and device at a
// fixed reference shape. Only the number of input columns may vary.
#pragma once
#include <cublasLt.h>
#include <cstdint>

struct ifn_small_fixed_gemm {
    cublasLtMatmulDescOpaque_t op{};
    cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
    cublasLtMatmulAlgo_t algo{};
    int id = -1;

    bool prepare(cublasLtHandle_t handle, int width, int k, uint64_t columns = 128) {
        cublasLtMatmulPreferenceOpaque_t preference{};
        cublasLtMatmulHeuristicResult_t choice{};
        int count = 0;
        const cublasOperation_t trans = CUBLAS_OP_T;
        int32_t split = 0;
        if (cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) ||
            cublasLtMatrixLayoutInit(&a, CUDA_R_16F, k, width, k) ||
            cublasLtMatrixLayoutInit(&b, CUDA_R_16F, k, columns, k) ||
            cublasLtMatrixLayoutInit(&c, CUDA_R_32F, width, columns, width) ||
            cublasLtMatmulPreferenceInit(&preference) ||
            cublasLtMatmulAlgoGetHeuristic(handle, &op, &a, &b, &c, &c, &preference, 1, &choice, &count) ||
            count != 1 || choice.state || choice.workspaceSize ||
            cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &split, sizeof(split), nullptr) || split > 1 ||
            cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_ID,
                                                 &id, sizeof(id), nullptr))
            return false;
        algo = choice.algo;
        return true;
    }

    bool matches(int expected_tile) const {
        int tile = 0, stages = 0;
        return id == 67 &&
               !cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                      &tile, sizeof(tile), nullptr) &&
               !cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                      &stages, sizeof(stages), nullptr) &&
               tile == expected_tile && stages == 35;
    }

    bool run(cublasLtHandle_t handle, uint64_t columns, const void *weights, const void *inputs,
             float *output, cudaStream_t stream) {
        const float one = 1.f, zero = 0.f;
        return !cublasLtMatrixLayoutSetAttribute(&b, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) &&
               !cublasLtMatrixLayoutSetAttribute(&c, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) &&
               !cublasLtMatmul(handle, &op, &one, weights, &a, inputs, &b, &zero, output, &c, output, &c,
                               &algo, nullptr, 0, stream);
    }
};
