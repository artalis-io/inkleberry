// SPDX-License-Identifier: Apache-2.0
// The full window has populated both placement maps. Time the same
// eight rows in smaller groups, without replaying checkpoint transfers.
void ifn_measure_rows(ifn_device &owner, ifn_device &peer, int window, const int maps[][48][384],
                      const std::vector<ifn_small_route> &routes, const std::vector<float> &inputs,
                      const std::vector<float> &expected) {
    constexpr int lanes = 8;
    const int layer = window / 8;
    const ifn_host_layer resident{};
    std::vector<float> x(lanes * width), result(lanes * width), reference(lanes * width);
    std::vector<ifn_small_route> sample(lanes);
    for (int j = 0; j < lanes; ++j) {
        const int row = rows == lanes ? j : j * (rows / lanes) + 37;
        sample[j] = routes[row];
        std::copy_n(inputs.data() + row * width, width, x.data() + j * width);
        std::copy_n(expected.data() + row * width, width, reference.data() + j * width);
    }
    for (int rep = -1; rep < 6; ++rep) {
        for (int arm = 0; arm < 4; ++arm) {
            const int batch = 1 << ((window + rep + 1 + arm) % 4);
            for (int side = 0; side < 2; ++side) {
                const int policy = (window + rep + 1 + side) % 2;
                double time = 0;
                for (int start = 0; start < lanes; start += batch) {
                    const auto begin = sample.begin() + start;
                    const std::vector<ifn_small_route> group(begin, begin + batch);
                    const size_t bytes = batch * width * sizeof(float);
                    owner.select();
                    ifn_check(cudaMemcpy(owner.p->input, x.data() + start * width, bytes, cudaMemcpyHostToDevice));
                    ifn_check(cudaDeviceSynchronize());
                    time += ifn_run(owner, peer, group, maps[policy][layer], layer < 40, resident, policy);
                    ifn_check(cudaMemcpy(result.data() + start * width, owner.sum, bytes, cudaMemcpyDeviceToHost));
                }
                ifn_require(!std::memcmp(reference.data(), result.data(), result.size() * sizeof(float)),
                            "Small-group expert sum drift");
                std::printf("%d,%d,%d,%d,%.9f\n", rep, window, batch, policy, time);
            }
        }
    }
}
