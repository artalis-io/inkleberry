/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Same frozen precision probe, with optional first-Q/R/G/S replacement only.
 * Extra arguments: mode ('none', 'nvfp4-replay', 'bf16') and BF16 operands. */
#define IFN_TEST_PRECISION_EMBEDDED 1
#include "precision_probe.c"
#include "projection_override.h"

int main(int argc, char **argv) {
    if (argc != 8)
        return 2;
    unsigned mode = !strcmp(argv[6], "none") ? 0u : !strcmp(argv[6], "nvfp4-replay") ? 1u : 2u;
    if (mode == 2 && strcmp(argv[6], "bf16"))
        return 2;
    int enabled = mode != 0;
    if (enabled && (strcmp(argv[4], "nvfp4") || strcmp(argv[5], "fp8")))
        return 2;
    char hash[65] = "";
    int failed = 0;
    if (enabled) {
        const size_t bytes = (size_t)6552 * 2304 * 2;
        unsigned char *host = malloc(bytes);
        FILE *input = fopen(argv[7], "rb");
        if (!host || !input) {
            free(host);
            if (input)
                fclose(input);
            return 1;
        }
        failed = fread(host, 1, bytes, input) != bytes || fgetc(input) != EOF || ferror(input);
        if (fclose(input))
            failed = 1;
        for (size_t i = 0; !failed && i < bytes; i += 2) {
            uint16_t bits = (uint16_t)host[i] | (uint16_t)host[i + 1] << 8;
            if ((bits & 0x7f80u) == 0x7f80u)
                failed = 1;
        }
        if (!failed) {
            void *device = NULL;
            ifn_sha256 digest;
            unsigned char sum[32];
            ifn_sha256_init(&digest);
            failed = !ifn_sha256_update(&digest, host, bytes);
            ifn_sha256_final(&digest, sum);
            ifn_sha256_hex(sum, hash);
            ifn_projection_bf16.kind = 0;
            ifn_projection_bf16.rows = 6552;
            ifn_projection_bf16.cols = 2304;
            ifn_projection_bf16.global_scale = 1;
            if (!failed)
                failed = ifn_cuda_malloc(&device, bytes) != 0;
            ifn_projection_bf16.data = device;
            if (!failed)
                failed = ifn_cuda_memcpy_h2d((void *)ifn_projection_bf16.data, host, bytes) != 0;
        }
        free(host);
    }
    ifn_projection_enabled = mode;
    if (!failed)
        failed = ifn_precision_probe_main(6, argv);
    if (ifn_projection_bf16.data && ifn_cuda_free((void *)ifn_projection_bf16.data))
        failed = 1;
    if (!failed && enabled && (!ifn_projection_prefill_calls || !ifn_projection_forward_calls))
        failed = 1;
    if (!failed)
        printf("{\"kind\":\"projection-intervention\",\"mode\":\"%s\",\"source_sha256\":\"%s\","
               "\"prefill_hook_calls\":%u,\"forward_hook_calls\":%u,"
               "\"model_descriptors_unchanged\":true,\"input\":\"existing-fp16\"}\n",
               argv[6], hash, ifn_projection_prefill_calls, ifn_projection_forward_calls);
    return failed;
}
