// SPDX-License-Identifier: Apache-2.0
#ifdef IFN_SMALL_SHARED_EXPERT
// Simulate in-place packing of the late slice after an odd resident prefix.
void ifn_check_shared_tails() {
    ifn_small_cuda_work work{};
    work.reuse = 4;
    int *order = work.order + 3;
    for (int layer : {0, ifn_small_nvfp4_layers}) {
        work.pending_layer = layer;
        for (int n = 0; n <= 63; ++n) {
            const int count = 19 + n;
            work.order[2] = order[count] = -1;
            for (int i = 0; i < count; ++i) {
                order[i] = count - i - 1;
                work.ids[order[i]] = i < 19 ? 0 : 1;
            }
            const auto tiles = ifn_small_pack_tiles(&work, order, count, order);
            if (tiles.full != (layer ? 0 : 1 + n / 16) || tiles.quads != 4 + n / 4 ||
                tiles.pairs != 1 + (n % 4) / 2 || work.order[2] != -1 || order[count] != -1)
                std::exit(1);
            bool seen[82] = {};
            for (int i = 0; i < count;) {
                const int width = i < tiles.full * 16 ? 16 : i < tiles.quads * 4 ? 4 :
                    i < tiles.quads * 4 + tiles.pairs * 2 ? 2 : 1;
                for (int j = 0; j < width; ++j) {
                    const int pick = order[i + j];
                    if (pick < 0 || pick >= count || seen[pick] || work.ids[pick] != work.ids[order[i]])
                        std::exit(1);
                    seen[pick] = true;
                }
                i += width;
            }
        }
    }
}
#endif

void ifn_shared_screen(cudaStream_t stream, bool measure) {
#ifdef IFN_SMALL_SHARED_EXPERT
    ifn_check_shared_tails();
#endif
    constexpr int rows = 16, picks = rows * 8, elements = picks * ifn_small_width;
    ifn_panel panel(true, true, rows, rows, stream);
    auto *p = panel.work.prompt;
    if (panel.tiles.quads != picks / 4 || panel.unique != 8)
        std::exit(1);
    ifn_randomize_panel(panel);
    std::vector<float> control(elements), trial(elements);
    cudaEvent_t begin, end;
    ifn_check(cudaEventCreate(&begin));
    ifn_check(cudaEventCreate(&end));
    ifn_check(cudaDeviceSynchronize());
    std::puts("down,steps,rep,us");
    for (bool down : {false, true}) {
        auto *out = down ? p->output : p->up;
        auto launch = [&](int steps, int index) {
            const auto *table = panel.table + (index * 8) % ifn_banks;
            const dim3 grid(ifn_small_width / 4, picks / 16), block(32, 4);
            switch (steps) {
            case 0:
                ifn_check(ifn_small_prompt_linear<true, 4>(p, table, p->order, picks / 4, down, stream));
                return;
            case 1: ifn_shared_projection<1><<<grid, block, 0, stream>>>(p, table, p->order, down, out); break;
            case 2: ifn_shared_projection<2><<<grid, block, 0, stream>>>(p, table, p->order, down, out); break;
            case 4: ifn_shared_projection<4><<<grid, block, 0, stream>>>(p, table, p->order, down, out); break;
            default: std::exit(1);
            }
            ifn_check(cudaGetLastError());
        };
        for (int steps : {0, 1, 2, 4}) {
            ifn_check(cudaMemsetAsync(out, 0xff, elements * sizeof(float), stream));
            launch(steps, 0);
            ifn_check(cudaStreamSynchronize(stream));
            auto &dst = steps ? trial : control;
            ifn_check(cudaMemcpy(dst.data(), out, elements * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < elements; ++i)
                if (!std::isfinite(dst[i]) || std::memcmp(&dst[i], &control[i], sizeof(float))) {
                    std::fprintf(stderr, "Mismatch down=%d steps=%d at %d\n", down, steps, i);
                    std::exit(1);
                }
        }
        if (!measure)
            continue;
        for (int rep = -3; rep < 12; ++rep) {
            for (int steps : {0, 1, 0, 2, 0, 4, 0}) {
                ifn_check(cudaEventRecord(begin, stream));
                for (int i = 0; i < ifn_steps; ++i)
                    launch(steps, i);
                ifn_check(cudaEventRecord(end, stream));
                ifn_check(cudaEventSynchronize(end));
                float ms;
                ifn_check(cudaEventElapsedTime(&ms, begin, end));
                if (rep >= 0)
                    std::printf("%d,%d,%d,%.6f\n", down, steps, rep, 1000 * ms / ifn_steps);
            }
        }
    }
    ifn_check(cudaEventDestroy(begin));
    ifn_check(cudaEventDestroy(end));
}
