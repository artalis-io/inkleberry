/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* External comparison only. Build with the audited MIT spark.cu tree
 * outside this project. Never link to the library or launch a server. */
#include "model.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void ifn_save(FILE *file, const void *device, size_t count, bool fp32) {
    if (!device || !count || count > 262144)
        throw std::runtime_error("invalid tap extent");
    size_t width = fp32 ? 4 : 2;
    std::vector<unsigned char> data(count * width);
    if (cudaMemcpy(data.data(), device, data.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
        std::fwrite(data.data(), width, count, file) != count)
        throw std::runtime_error("capture failed");
}

static void ifn_capture(FILE *file, const char *path) {
    chonk::EngineOptions options;
    options.use_h2_fp8 = false;
    options.enable_cuda_graph = false;
    options.enable_prefix_cache = false;
    options.prefix_cache_slots = 0;
    options.load_mtp = false;
    options.use_int8_wideres_prefill = false;
    options.max_seq_len = 8192;
    options.kv_pool_tokens = 8192;
    options.verbose = false;
    chonk::NemoChonkEngine engine;
    engine.load(path, options);
    if (engine.config().vocab_size != 262144 || engine.config().dim != 3072)
        throw std::runtime_error("unexpected configuration");
    const int32_t tokens[] = {1, 42, 17, 42, 2047};
    // The tap disables some fusion. Keep ordinary logits on each side.
    for (int pass = 0; pass < 3; ++pass) {
        engine.reset_state();
        for (int pos = 0; pos < 5; ++pos) {
            chonk::LayerTapFn tap;
            if (pass == 1) {
                tap = [file](const std::string &name, const void *data, bool fp32, size_t n) {
                    if (name.size() > 80 ||
                        std::fprintf(file, "%s %d %zu\n", name.c_str(), int(fp32), n) < 0)
                        throw std::runtime_error("tap header failed");
                    ifn_save(file, data, n, fp32);
                };
            }
            engine.forward_trunk(tokens + pos, 1, pos, true, true, false, tap);
            if (cudaStreamSynchronize(engine.stream()) != cudaSuccess ||
                engine.slot_seq_len(0) != pos + 1)
                throw std::runtime_error("incomplete forward step");
            ifn_save(file, engine.d_logits(), 262144, true);
        }
    }
}

int main(int argc, char **argv) {
    const char *uuid = std::getenv("INKLEBERRY_TEST_GPU_UUID");
    const char *visible = std::getenv("CUDA_VISIBLE_DEVICES");
    int count = 0;
    if (argc != 3 || !uuid || !visible || std::strncmp(uuid, "GPU-", 4) ||
        std::strcmp(uuid, visible) || !std::getenv("SPARK_LEGACY_INDEXER") ||
        std::getenv("SPARK_SHORTLIST") || cudaGetDeviceCount(&count) != cudaSuccess || count != 1)
        return 1;
    FILE *file = std::fopen(argv[2], "wbx");
    if (!file)
        return 1;
    int failed = 0;
    try {
        ifn_capture(file, argv[1]);
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        failed = 1;
    }
    return std::fclose(file) != 0 || failed;
}
