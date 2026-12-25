# Experimental Small provider

From the repository root on Linux x86-64 with CUDA 13.5, GCC with OpenMP,
Python 3 for checkpoint pin generation and GNU Make, choose a profile.
Use fresh work and installation directories for every build.

```sh
bash experimental/small/build.sh resident s2 throughput
# Optional independent build
bash experimental/small/build.sh resident-i s2-i interactive
# Direct C ABI or small-vision HTTP, one execution lane
bash experimental/small/build.sh resident-v s2-v vision
```

The [vision profile](../../docs/design/small-vision-contract.md#s-v3-singleton-provider)
requires an explicit model extension for image input. It has no paired
batch or refill API. The [small-vision host](../../docs/serving-vision.md#small-singleton-pilot) supplies the extension. Install each profile in a separate prefix.

The two-layer throughput control and opt-in initial interleaving build
use the same [server](../../README.md#switch-models-at-startup). Keep
`libinkleberry-small.so`, `frame.so`, `stage.so` and `persistent.so` together.
Follow the [pilot qualification gates](../../docs/performance/small-decode/small-pilot.md)
before loading a rebuilt artifact. Retain the [MIT notice](cuda/project_maya/LICENSE).

## Worker memory

Session creation computes one [Small resource plan](../../src/engine/small/plan.c).
The session reports aggregate host and device peaks. Preparation checks each
GPU's current free memory against its own peak before allocating either stripe.
A snapshot cannot reserve VRAM against other processes. If capacity has fallen
below the plan, close the failed session and request fresh admission.

Both serving profiles share expert pools, dense weights and prompt workspace.
Each lane owns its KV, convolution history and attention scratch. The 144 MiB
pinned budget includes four 32 MiB upload buffers and counts toward the host
peak. The 21,800-token research layout has separate budgets and stays outside
the 8,192-token pilot.

## Source layout

The experimental source set is isolated from the Mini distribution.
`host/` owns the dual-GPU worker, staging, cache and CPU orchestration.
`cuda/` owns specialized device implementations. The provider ABI, model
mapping and resource planner stay in `src/`. Keep the standalone research
generator and fault-injection builds in the qualification path. To run
the existing consumer tests, build their driver with
`bash test/small_persistent/build.sh resident boundaries` and follow the
[replay procedure](../../docs/performance/small-decode/provider-interleave.md#reproduction).
