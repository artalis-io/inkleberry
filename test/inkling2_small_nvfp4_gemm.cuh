// SPDX-License-Identifier: Apache-2.0
#pragma once

struct ifn_small_nvfp4_gemm {
    cublasLtMatmulDescOpaque_t op{};
    cublasLtMatrixLayoutOpaque_t a{}, b{}, c{};
    cublasLtMatmulHeuristicResult_t choice{};

    bool prepare(cublasLtHandle_t handle, int k, int width, int padded, uint8_t *ws, uint8_t *xs) {
        const auto trans = CUBLAS_OP_T;
        const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if (cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F)) return false;
        if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))) return false;
        if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode))) return false;
        if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode))) return false;
        if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws))) return false;
        if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs))) return false;
        if (cublasLtMatrixLayoutInit(&a, CUDA_R_4F_E2M1, k, width, k)) return false;
        if (cublasLtMatrixLayoutInit(&b, CUDA_R_4F_E2M1, k, padded, k)) return false;
        if (cublasLtMatrixLayoutInit(&c, CUDA_R_32F, width, padded, width)) return false;
        cublasLtMatmulPreferenceOpaque_t pref{};
        int count = 0;
        if (cublasLtMatmulPreferenceInit(&pref)) return false;
        if (cublasLtMatmulAlgoGetHeuristic(handle, &op, &a, &b, &c, &c, &pref, 1, &choice, &count)) return false;
        if (count != 1 || choice.state || choice.workspaceSize) return false;
        int split = 0;
        return !cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                     &split, sizeof(split), nullptr) && split <= 1;
    }

    bool matches(int tile, int stages) const {
        int value = 0;
        auto same = [&](cublasLtMatmulAlgoConfigAttributes_t key, int expected) {
            return !cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, key, &value, sizeof(value), nullptr) &&
                   value == expected;
        };
        return same(CUBLASLT_ALGO_CONFIG_ID, 67) && same(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) &&
               same(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages);
    }

    bool run(cublasLtHandle_t handle, int padded, const uint8_t *w, const uint8_t *q, float *y,
             cudaStream_t stream, float alpha = 1.f/16.f, float beta = 0.f) {
        const uint64_t columns = padded;
        return !cublasLtMatrixLayoutSetAttribute(&b, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) &&
               !cublasLtMatrixLayoutSetAttribute(&c, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) &&
               !cublasLtMatmul(handle, &op, &alpha, w, &a, q, &b, &beta, y, &c, y, &c,
                               &choice.algo, nullptr, 0, stream);
    }

    // q and xs contain four complete planes. The 128-row alignment
    // keeps every component on a scale tile boundary.
    bool accumulate(cublasLtHandle_t handle, int rows, int k, const uint8_t *w, const uint8_t *q,
                    uint8_t *xs, float *y, cudaStream_t stream) {
        if (rows <= 0 || rows % 128) return false;
        float alpha = 1.f/16.f;
        for (int j=0; j<4; ++j, alpha *= 0.125f) {
            auto *scale = xs+j*rows*k/16;
            if (cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale, sizeof(scale)) ||
                !run(handle, rows, w, q+j*rows*k/2, y, stream, alpha, j ? 1.f : 0.f))
                return false;
        }
        return !cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs));
    }
};
