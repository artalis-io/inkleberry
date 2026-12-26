# Nano integration record

## M0 provenance and controls

The clean branch starts at 8d7f3ee5e2f28862c34d9c846dc5971dae136ab3
(v0.6.0). The separate staged preflight was preserved. The unchanged
archive passed audit, lint and generated checks locally. A generated
phase-reference executable exceeded five seconds on macOS during parallel
check. Its standalone rerun passed all four cases. On rtx-85b4 with CUDA
hidden, epoll, check, both install checks, audit, generated, Small preflight
and admission, GCC and Clang protocols, recovery and 66 HTTP cases passed.
These establish host controls only. Freeze src/model/small, src/engine/small,
src/infer/small, experimental/small, Mini model, CPU decoder, engine,
provider, retained CUDA, serving defaults, goldens and all prior thresholds.
See [release gates](../release-readiness.md) and [Small numerical contract](../performance/small-decode/accelerated-numerical-contract.md).
No new GPU speed or quality baseline was measured.

Static audit of [spark.cu](https://github.com/andginja/spark.cu/tree/8f84f48030416ac967a8b6b0ae47247e3a1d873e)
cloned outside the repository. All spark locations below are relative to
src at this commit. No upstream scripts, binaries or kernels ran. MIT,
copyright 2026 André Ginja. No code copied. Preserve LICENSE on any future
port. Makefile lines 1–35 and link rule use C++17, pthreads, CUDA 13,
NVCC -O3, cuBLAS and Lt (NVIDIA CUDA terms), default sm_121a on GB10,
no fast math, EXACT=1 disables FMA contraction. System GCC runtime uses
GPL with runtime exception and Linux glibc uses LGPL. image_decode.hpp:67
embeds stb_image 2.34 (public domain or MIT). No dependency added here.
scripts/download_mistral5_nano.sh:24–32 follows an unpinned model and
offers derived WHT64-LDLQ weights. Do not equate that workflow with the
[verified metadata and separate model license](mistral-nano.md).
Reject derived weights. Independent static cross-checks below use
[Mistral's NVIDIA implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
and pinned params. Neither engine has produced an oracle run here.

## Execution and reuse decisions

* config.hpp and model.cu:8890–9366 expand 72 symbols into 44 units by
  separating four dense stages. common/layer_pattern.py and model.py:307
  attach those stages to mixers. Follow the latter numbering. Broadcast
  one 3072 embedding to three streams. wide_residual.py:442–481 reads a
  sum weighted by sigmoid, then RMS normalizes. Write each retained stream
  with factor 1 − 0.1 sigmoid(−retention) plus twice sigmoid(write) times
  update. Keep the independent shortcut read before mixer update. End
  with readout, final RMS, untied 262144 projection and FP32 logits.
  Reject optional INT8 stream storage at model.cu:8901.
* model.cu:2170,6456 and kernels_gdp.cuh:72,138–407 vs gdp.py,
  gdp_log_decay.py. Per head start three history slots and 64×128 state
  at zero. Depthwise causal four taps on Q and three K,V groups, SiLU,
  BF16 rounding, Q/K L2 with 1e-6 under square root. Decay once by
  exp(−exp(A_log) softplus(a+dt_bias)). For each ordered pair add
  sigmoid(b) (v − S k) kᵀ to S. Read S q / sqrt(128), round to BF16,
  multiply by SiLU gate before per-head RMS with gain, project back.
  Adapt equations independently. FP32 register updates with warp reductions
  and FMA complicate bit comparisons. Reduced state is approximate.
* model.cu:7043–7351, kernels_dsa.cuh:137,255,723 vs indexer.py,
  sparse_mqa.py and sparse_mqa_fp8_cache.py. No rotary dimensions.
  Score causal keys by weighted sum of four rectified 128-wide dots.
  Full selection through 2048 then top 2048. Sixteen 256-wide heads
  share one KV pair, softmax only over selected positions. Preserve index
  history independently. Check FP8 index and KV scales against official
  flags before choosing storage. Spark also allows BF16 KV. Tiled
  selection is equivalent with identical scores, tie order and exhaustive
  merge. At kernels_dsa.cuh:2091–2236 the count check requires enough
  candidates within capacity. It cannot prove omitted scores are smaller.
  Require inclusive threshold, tie repair and full rescan on overflow,
  underfill or violated bounds. Defer until compared to exhaustive sort.
* model.cu:7873,8757,9220 and kernels_misc.cuh:3505 vs moe.py:388–454.
  Gate and down-project normalized shortcut separately. Rank 512 sigmoid
  scores plus bias, take ten (spark prefers lower ID on ties), normalize
  unbiased scores and scale by 3.16. Verify official tie behavior. Apply
  768→4096→768 experts, aggregate, latent RMS then up projection.
  Shared expert uses post-mixer FFN input. Dense and expert activation is
  max(0,16 tanh(x/16))² (mlp.py:39, kernels_mxfp4.cuh:616).
  Reducing k changes semantics. Preserve every selected contribution.
* model.cu:1727,3140,5815,6057 vs model.py weight mapping,
  fp8_scales.py and mxfp4_routed_experts.py. U8 packed E2M1 pairs,
  low nibble first, one biased unsigned exponent per 32 logical values.
  BF16 companion-scaled matrices require separate E4M3 conversion.
  kernels_fp8.cuh:1242–1287 clamps to ±448 and casts, derives dynamic
  scale from block maximum. Test nearest-even, underflow, saturation and
  power-of-two boundaries before using existing MXFP8 primitives.
  BF16 input and output with FP32 sums differs from half2 intermediates
  and from Tensor Core accumulation. FP16 scale paths (model.cu:816),
  WHT16 NVFP4 (:1784), WHT64 (:2237), QTIP and FITQ (:2504,2727)
  are alternatives with rounding or compression loss. Reject all for
  baseline. NVFP4 uses 16-value groups and a different scale contract.
* kernels_bitplane_w1_v10.cuh:1–25,1000 splits 768 lanes into 96/96/192
  bytes. Repacking is reversible. Skipping a row needs a conservative
  upper bound including rounding below the ReLU zero threshold. Confidence
  below one or sign screening is approximate. kernels_mxfp4.cuh:46,271–443
  scale deltas require exact overflow fallback. Dead columns and exact
  zero W2 inputs permit skips for finite data. Defer these specializations.
* model.cu:1108,1240,4561,4780–5014 uses cudaMalloc, shared scratch,
  page refs, VMM and sequence slots on one active device. Unified physical
  RAM does not imply free transfers. main.cpp:34 owns a global stop flag.
  scheduler.cpp and http_server.cpp drive engine slots. model.hpp:202,1803
  defaults to 8192 logical positions and includes T × context scratch.
  Reject this ownership model. Prefill (:9954,10236) and batch (:9759)
  share weights with single-token graph paths (:11149–11258). Stable
  captured addresses and shape, fork/join events (:9220), and no scratch
  reuse before completion are required. Defer fusion and graphs.
  kernels_sm121_prefill.cuh:58,89 issues block-scaled MMA. Check SM120a
  and SM121a separately for instruction support, vector alignment, scale
  swizzle, shared tiles (12/24 KiB just for coarse planes), ptxas registers,
  spills, occupancy and measured DRAM bandwidth. No transfer of GB10 claims.
* model.cu:5172–5448,5519–5774,10694,11638 and kernels_peagle3_v9.cuh.
  Native MTP (one layer, depth three), external draft heads and tree
  verification are separate speculative methods. Rollback must restore
  accepted GDP and convolution, KV/index length and sampler state together.
  Prefix snapshots require identical inputs, weights and state. Shortlist
  sampling can change distribution. Defer all. tekken.cpp:2200,2572 binds
  control IDs and settings. Verify v15 bytes and rendered turns separately.
  image_decode.hpp and vision.cu:1663–1691 implement preprocessing, encoder
  norm, 2×2 patch merge and GELU projector after 30 vision layers.
  Keep all 276 vision tensors in inventory only.

## Ownership and qualification matrix

| Component | Owner and allowed interface | Independent check and gate | Production and performance |
| --- | --- | --- | --- |
| Identity, schedule and roles | src/model/nemochonk via ifn_safetensors and ifn_tensor_bind | pinned index, header, dtype, scale and extent exact | private admission first |
| MXFP4 | src/core block contract and src/cpu decoder, no model names | every code and exponent vs binary64, exact finite results | new format required |
| GDP and residuals | src/cpu/nemochonk composes CPU operators, inspect ifn_cpu_static_conv and ifn_cpu_rmsnorm before reuse | stepwise state and intermediate vectors vs scalar and Mistral | new operators needed |
| DSA | CPU reference owns causal positions, CPU score/select and attention operators | compare ordered indices and softmax at 2047/8/9 | pending |
| MoE | CPU reference can compose ifn_cpu_route_sigmoid where compatible, new latent projection and expert math | logits, ranks, weights, each expert and sum vs independent loops | pending |
| GPU | src/engine/device_backend.h, src/cuda adapters and abi/cuda.json, kernels in cuda | compare same fixtures, reject unsupported capabilities | no backend yet |
| Lifetime | injected ifn_options, session device and provider executor under src/infer | cancel, reset, repeated and independent sessions, failure cleanup | no provider advertised |
| Input | family adapter under src/model, serving stays outside math | exact Tekken IDs, UTF-8 fragments and stop decisions | deferred |

No model dependency on CUDA, runtime lookup by checkpoint key, private
Inkling access or new scheduler. include/ifn_core.h limits files to 2048
entries. src/model/safetensors.c uses 4096 slots and pairwise overlap
checks. Pinned counts are 19285, 22578, 16962 and 2036. Add a private
opt-in larger directory, preserving public limits and ownership.

Before graph admission freeze per-operator bounds against both independent
arithmetic and FP64. Record max absolute, relative away from zero, mean
absolute, first mismatched layer, top-1/k and KL on logits. Compare discrete
sets and order exactly, flag ties and near-cutoff margins separately.
Vary chunk boundaries ±1, decode after prefill and reset. Require negative
controls for mapping, scales, state, ordering, restoration and selection.
No end-to-end tolerances assigned yet.

Match HS via its API, isolated upstream and native runs on identical pins,
token IDs, lengths, greedy batch one, no speculation. Record compiler,
flags, driver, GPU UUID, actual precision, cold load, peak, persistent and
scratch bytes, cold/warm prefill, TTFT, decode, inter-token p50/p95/p99,
task latency, accepted tasks/node-hour and failures. Separate speculative
and approximate cohorts. No measurements or production qualification yet.
