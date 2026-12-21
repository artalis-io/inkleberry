# Experimental Small provider

From the repository root on Linux x86-64 with CUDA 13.5, GCC with OpenMP,
Python 3 for checkpoint pin generation and GNU Make, choose a profile.
Use fresh work and installation directories for every build.

```sh
bash experimental/small/build.sh resident s2 throughput
# Optional independent build
bash experimental/small/build.sh resident-i s2-i interactive
```

The two-layer throughput control and opt-in initial interleaving build
use the same [server](../../README.md#switch-models-at-startup). Keep
`libinkleberry-small.so`, `frame.so`, `stage.so` and `persistent.so` together.
Follow the [pilot qualification gates](../../docs/performance/small-decode/small-pilot.md)
before loading a rebuilt artifact. Retain the [MIT notice](cuda/project_maya/LICENSE).

The experimental source set is isolated from the Mini distribution.
`host/` owns the dual-GPU worker, staging, cache and CPU orchestration.
`cuda/` owns specialized device implementations. The provider ABI, model
mapping and resource planner stay in `src/`. Keep the standalone research
generator and fault-injection builds in the qualification path. To run
the existing consumer tests, build their driver with
`bash test/small_persistent/build.sh resident boundaries` and follow the
[replay procedure](../../docs/performance/small-decode/provider-interleave.md#reproduction).
