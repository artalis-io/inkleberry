# Vision encoder model contract

The first V1 increment validates the pinned Mini vision roles and plans named
query-tiled scratch buffers. It does not execute the vision encoder, enable image
requests, change the text loader, or resolve the remaining decoder-profile
qualification questions in the [control report](validation/vision-decoder-controls-2026-12-09.md).

## Ownership and validation

`src/model/vision_model.h` is private, with no public ABI change. Its schema visitor
uses the existing descriptor/visitor contract. `ifn_vision_bind_weights` accepts
an already-open immutable safetensors mapping and borrows its metadata. The caller
must retain that mapping until all users finish. Binding performs no allocation,
weight copying, upload or implicit enablement. Failed binding leaves the output
unchanged. Existing text-only loading continues to ignore the visual namespace.

All 422 expected roles must have exact pinned names, BF16 dtypes, ranks and shapes.
Unexpected visual roles fail; unrelated text roles are ignored. The 23 blocks
include biased Q/K/V/output projections, two biased LayerNorms, two layer scales
and the biased 4096-wide MLP. Embedding/class/position/pre-norm roles and both
bias-free projector matrices are required. No optional/missing role gets defaulted.
Safetensors itself validates payload extents and duplicate names before binding.

## Scratch planning

`ifn_vision_plan_workspace(N, tile_rows, out)` computes `S=4*N+1`, clamps the query
tile to S and checks every multiplication, addition and 256-byte alignment. Output
is unchanged on invalid inputs or overflow. Buffers remain separate until actual
execution proves where reuse is safe:

| Buffer group | Representation / extent |
| --- | --- |
| Hidden | Four BF16 S×1024 sequences: residual, normalized, attention output, projected output |
| Q/K/V | Three BF16 S×1024 sequences |
| MLP | BF16 S×4096 |
| Attention scores | FP32 min(tile_rows,S)×S; one head at a time, reused across heads/layers |
| Merge | BF16 N×4096 |
| Projector intermediate | BF16 N×4096 |
| Features | BF16 N×2304 |

The total is the sum of individually aligned **named buffers**, not a complete
session VRAM reservation. It excludes weights, decoder arenas, CPU preprocessing,
input/staging/position buffers and unknown cuBLAS workspaces. The future execution
owner must account for those before preparation. This is not a shipping image cap,
measured VRAM number, latency claim or approval of 2048 image tokens. No full
heads×S×S score matrix is planned. The eventual baseline processes heads serially;
changing that strategy requires updating the planner and qualification together.

## Executed validation — 9 December 2026

- Exact 422-role schema, unique names and 636,512,256 BF16 weight bytes.
- Real core-1 checkpoint metadata binding and independent header/schema comparison.
  CPU-only; no inference workload paused and no GPU operation executed.
- Sparse synthetic full mapping, reordered headers, unrelated text role, and six
  byte-preserving malformed fixtures: patch transpose, projector rank, wrong dtype,
  missing role, extra role and layer-index drift.
- Checked zero/overflow cases, unchanged outputs on failure, query-tile clamping,
  exact small-buffer arithmetic and the provisional 8193-position planning case.
- Existing host, installed C/C++ and installation-contract checks; lint. Focused
  ASan/UBSan schema, planner and sparse-fixture tests passed on Linux/core.
  Local macOS ASan stalled during runtime initialization before main (both
  installed toolchains); those two attempts were stopped, not counted as passes.

The external metadata receipt is retained at
`core:/data/scratch/ifn-vision-model-contract-20261209/metadata-validation.json`
and `~/artalis.io/data/ifn-vision-model-contract-20261209/metadata-validation.json`.
It includes source/binary hashes, timestamp and checkpoint header hash. Header
identity alone is not a full-weight integrity or numerical qualification claim.
No raw weights or synthetic sparse payloads are committed.

```sh
make vision-model-check
# After building the metadata consumer on a Linux host:
.build/vision-model /external/pinned-checkpoint/model-00001-of-00001.safetensors
```

Next V1 work is explicit GPU ownership/upload and incremental operator probes:
patch/position/class/pre-norm, then one reference-qualified vision block before
replicating it over all 23 blocks and the projector. Preserve the existing decoder
kernels, text-only goldens and default serving configuration throughout.

The [native patch-stage increment](vision-patch.md) now implements a separate
first-stage owner and operator probes. Its same-input operator checks passed;
the composed end-to-end element-wise gate remains failed and blocks promotion.

## C21 projection geometry

The Inkling schema now takes the output row width from its caller. The shared
pixel plan ends at canonical cells. Projected bytes belong to the geometry
and encoder plans. The media adapter charges one FP32 row per cell using
the serving provider's width. Mini still supplies its pinned width of 2304.

A 4608-wide host fixture checks the alternate BF16 inventory of 655,386,624
bytes, the FP32 weight and activation deltas, and rejection of a Mini
projector. The native CUDA projector remains fixed to Mini. These calculations
do not qualify another checkpoint, decoder, or device configuration.
