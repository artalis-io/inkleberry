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
  Score causal keys by weighted sum of four rectified 128-wide dots
  with factor 1/sqrt(4×128) (indexer.py:625).
  Full selection through 2048 then top 2048. Sixteen 256-wide heads
  share one KV pair, softmax only over selected positions. Preserve index
  history independently. kernels_dsa.cuh:26–51 stores a 16-byte-aligned
  528-byte row with K and V plus four FP32 scales, one per 128 values,
  rounded upward to powers of two after division by 448. The official
  sparse_mqa.py:14–20 describes the same row size and group width.
  Check FP8 index and KV scales against official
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
| Identity, schedule and roles | src/model/nemochonk via ifn_safetensors and ifn_tensor_bind | pinned index, header, dtype, scale and extent exact | private owner tested with synthetic and pinned shards |
| MXFP4 | src/cpu/mxfp4.h and .c, no model names | every code and exponent vs binary64, exact finite results | scalar CPU decode and projection tested |
| GDP and residuals | src/cpu/nemochonk composes CPU operators, via ifn_cpu_linear and ifn_cpu_bf16_dot | stepwise state vs scalar, Mistral execution pending | mixer tested, residuals scalar only |
| DSA | CPU reference owns causal positions, CPU score/select and attention operators | exact ordered indices and softmax at 2047, 2048 and 2049 | FP32 core and real column conversion tested, activation and cache casts pending |
| MoE | src/cpu/nemochonk uses ifn_cpu_route_sigmoid and ifn_cpu_mxfp4_linear | logits, ranks, weights, each expert and sum vs independent loops | routed core tested, shortcut and shared path pending |
| GPU | src/engine/device_backend.h, src/cuda adapters and abi/cuda.json, kernels in cuda | compare same fixtures, reject unsupported capabilities | no backend yet |
| Lifetime | injected ifn_options, session device and provider executor under src/infer | cancel, reset, repeated and independent sessions, failure cleanup | no provider advertised |
| Input | family adapter under src/model, serving stays outside math | exact Tekken IDs, UTF-8 fragments and stop decisions | deferred |

No model dependency on CUDA, runtime lookup by checkpoint key, private
Inkling access or new scheduler. include/ifn_core.h limits files to 2048
entries. src/model/safetensors.c uses 4096 slots and pairwise overlap
checks. Pinned counts are 19285, 22578, 16962 and 2036. ifn_safetensors_open_ordered
opts into 32768 entries and 65536 slots privately. Ordered offsets must
equal the running total. The public reader retains its original limits and
permits unordered headers. No public registration or ABI change.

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
and approximate cohorts. No throughput measurements or production qualification yet.

## Milestone evidence

Run `make nano-check ordered-shard-check audit-check`. Source membership
for the private binaries lives in mk/qualification.mk alongside the Small
preflight. The installed libraries contain no Nano provider or CPU mixer.
No model weights or derived artifacts are included.

* M1. tools/mistral_layout.py independently enumerates every expected
  physical role. All 60861 matched the pinned metadata, including excluded
  heads. Native ifn_nano_configure selects one fixed revision, one lane
  and 1–8192 positions. ifn_nano_open checks exact params, index, Tekken,
  every header and complete shard digest under the same immutable mapping.
  This stricter byte identity pins shape, dtype, grouping and ownership
  even for roles with no executable consumer. GDP and expert binders also
  check typed shapes at use. The separate synthetic executable checks all
  four counts and rejects metadata, header, payload and missing-file faults.
  The real executable rejects the synthetic identities. Tests inject all
  three private reader allocation failures. Full checkpoint verification followed in M4d.
* The FP32 reference budget at 8192 is 25165824 bytes of recurrence,
  6488064 history, 134217728 KV, 33554432 index keys and 40960 score/ID
  scratch. These figures exclude weights, projections, temporary state,
  residuals, backend packing and reserves. The mixer test caller owns two
  ifn_nano_history buffers and one ifn_nano_workspace. Publish the next
  history only after success. No device allocator or session added.
* M2. test/nano_reference.py uses Python binary64 and an explicit affine
  matrix product for GDP. It exercises residuals, latent projection,
  normalized routing, expert reduction and causal selection on supplied
  visible keys. The index and attention oracles take already scaled inputs.
  The lower-ID tie convention is provisional. Compare against pinned
  official execution before extending it to a production contract.
* M3. test/mxfp4_decode.c exhausts all 65536 byte/scale pairs against exponent
  and fraction arithmetic, including signed zeros, E8M0 code zero, reserved
  255 and FP32 overflow. Exact finite lanes and unchanged failure outputs
  required. These are storage tests. Dynamic FP8 execution and actual scale
  distribution remain unverified. The existing ifn_cpu_expert_view encodes
  a binary NVFP4/MXFP8 choice. Keep its behavior intact and pass checked
  packed spans to the new scalar projection.
* M4a. test/nano_mixer.py builds 13 real-shape sparse BF16 matrices and
  vectors. From a normalized row, execute projections, four taps and SiLU,
  three ordered corrections, gated RMS and output projection, all 24 heads.
  Existing ifn_cpu_static_conv adds a scaled skip and ifn_cpu_rmsnorm fixes
  epsilon at 1e-6. Neither matches this mixer. Five consecutive steps cross
  the ring wrap. A sixth checks reset. Compare two state entries and four
  BF16 intermediates per head per step. Corrupt state, reset and output,
  reject transposed WK and check cancellation before each step. This tests
  a scalar FP32 accumulation profile with explicit BF16 boundaries,
  no contraction or fast math. Sampled BF16 values matched exactly.
  Maximum state absolute error was 6.012e-08, mean 1.448e-08 across 288
  values against a preselected 2e-6 absolute gate.
* M4b. test/nano_routed.py starts at supplied logits and latent input.
  It binds ten full-size sparse expert pairs, exercises two scale groups,
  low and high nibbles, a negative activation, score correction, tied
  ranks and order rejection. All ten choices matched in order, weights
  within 2e-7 absolute. Individual and aggregate active outputs must pass
  2e-6 absolute or relative. Aggregate absolute error was
  5.122e-07 with Apple Clang 17 and 1.462e-06 on Linux with GCC 13.3
  and Clang 18.1.3. No change to the gate.
  FP32 activation and accumulation here are a mathematical control.
  No claim of agreement with the official low-precision execution.
* M4c. test/nano_sparse.py compares all visible IDs selected by the
  exhaustive FP32 CPU path against independent sorting at lengths
  1, 2047, 2048 and 2049. One high-value row loses a cutoff tie at 2049.
  The fixture checks all sixteen output heads and rejects nonfinite
  index dots. On macOS and Linux every index matched, maximum absolute output
  error was 1.92e-05 and mean 6.833e-06 against a 5e-5 absolute bound.
  These are dequantized inputs. src/cpu/attention.h specializes eight
  KV heads and a 1024 window, incompatible with this single KV head.
  The private operator reuses ifn_cpu_dot and ifn_cpu_route_select.
  All three CPU slices are qualification code. No provider dispatch,
  scheduling or sampling changed.

Next compare against official intermediate captures and join the shortcut,
residual and shared paths. Bind index projections and verify FP8
KV and index state before constructing the ordinary graph. Chunked evaluation,
full restoration, independent concurrent sessions, real routing margins,
Tekken, final logits and M5–M7 remain open. No speed inference follows
from sparse fixtures. Keep Flash, vision and speculation disabled.

## Check history

The source pin review is in formal/extents/source-map.json. The unchanged
extent domain and mutation checks passed. No new Lean or TLC proof is
claimed. The first build with a private source group failed the production
manifest checker. Moving qualification membership to mk/qualification.mk
kept the checker intact. A subsequent reference-free build lacked the
documentation-only pins. The identical JSON now lives in config.

On rtx-85b4, 88d7a45 passed the M0 Linux CPU controls, reference-free and
release checks, full ASan/UBSan and both fuzz smoke targets. Clang 18
selected an incomplete GCC 14 C++ installation initially. The rerun used
the existing GCC 13 include and library paths for those commands only.
With M4c at a50bc5f, Linux passed audit, generated, ordered directory and
Nano tests, including the latter two under Clang ASan/UBSan. Local macOS
passed check and both install checks at ab09384, then lint, audit and
focused tests at a50bc5f. The earlier macOS sanitizer archive predates the
manifest correction and cannot serve as a passing gate. Hosted CI, GPU qualification and model-backed comparisons are
separate gates. No deployment, device reservation or service change.

## M4d real-weight protocol

Run `make nano-real-check NANO_CHECKPOINT=/absolute/private/checkpoint`
on an isolated Linux CPU host with NumPy. Keep all nine inputs immutable
throughout. Python validates the complete inventory before releasing any
offsets. The C probe hashes the four mapped shards again before using them.
The runner consumes binary traces in memory. Do not publish raw traces.
This diagnostic uses basis inputs and a deterministic ramp, without
tokenization, a provider or GPU execution.

- Layer 0 GDP gets five distinct basis rows and a reset. Require exact
  projected columns and BF16 output rounding against ordered FP32 dot
  products. Compare four-tap SiLU and gated RMS against FP64 within
  half a BF16 spacing (relative envelope 1/256 plus 1e-12 and 1e-10
  respectively). Isolate each rounded boundary. Propagate the independent
  affine FP64 recurrence across steps using observed convolution values.
  Every state entry must agree within 2e-6 absolute.
- Layer 5 gets a 17-value repeating ramp at the normalized shortcut input.
  Gate and latent projection must match ordered FP32 sums. Compare picks
  against FP64 with score bias, report the tenth/eleventh margin, require
  exact order and at most 2e-7 absolute weight error. All 768 outputs
  of each expert and their sum use the prior 2e-6 absolute or relative
  gate against FP64, including independently unpacked MXFP4 weights.
- The layer 5 sparse diagnostic takes 2049 basis inputs at the projection
  boundaries. Require exact equality after conversion of actual BF16
  columns using their F32 scales and after reading unscaled BF16 columns.
  Check all 2048 IDs against a stable sort of ordered FP32 scores and
  separately report FP64 overlap. Compare all 4096 MQA outputs against
  FP64 with the existing 5e-5 absolute bound. This isolates the operator
  from indexer LayerNorm, activation casts and cache encoding.
- src/cpu/mxfp8_encode.c implements the weight conversion described by
  Mistral model.py:133–182 and spark kernels_fp8.cuh:1218–1245.
  Reject nonpositive, subnormal and non-power-of-two scales. Use nearest
  even and finite E4M3FN saturation. The standalone mxfp8-pack-check
  compares every finite BF16 encoding at unit scale with a codebook
  midpoint search, then exercises all normal scale exponents.

## M4d results

27 December 2026, 49c4fcbe3ab890522e7b54bcbb164ed20e35cebb, rtx-85b4,
Linux x86-64, GCC 13.3, -O2 -fno-fast-math -ffp-contract=off, NumPy
1.26.4, one BLAS thread, CUDA hidden. All nine pinned files passed
SHA-256. The independent full inventory verified 60861 descriptors and
63283851710 payload bytes. Native admission separately verified the
immutable mappings. No weights or raw traces are included here.

The first run at 3b157c9 failed after GDP. Large-directory lookup used
a 4095 wrap mask after a collision, while insertion used 65535. This
made selected roles unreachable, including layer 5 expert 166's W2 scale.
The new all-name/offset regression reproduced the issue at entry 694.
After matching the probe masks it passes all 32768 entries. The public
reader continues using 4095. The Linux host, install, Small CPU controls,
focused ASan/UBSan and unchanged formal extent fixtures passed on the fix.

The 44 comparison fields covered 2741912 values with zero gate misses.
Relative errors use a denominator floor of 1e-12 and can be large on
near-zero states. Bounds above were fixed before measurement.

| Comparison | Count | Max absolute | Mean absolute | Max relative |
| --- | ---: | ---: | ---: | ---: |
| GDP input projections | 101376 | 0 | 0 | 0 |
| Convolution and SiLU vs unrounded reference | 101376 | 3.022e-5 | 4.450e-7 | 0.003891 |
| Recurrent state | 1179648 | 3.232e-10 | 2.730e-12 | 0.07894 |
| Gated RMS vs unrounded reference | 9216 | 8.172e-7 | 1.606e-8 | 0.003831 |
| Output projection vs ordered arithmetic | 18432 | 0 | 0 | 0 |
| Expert weights | 10 | 3.383e-8 | 1.535e-8 | 1.066e-7 |
| Individual experts | 7680 | 2.213e-6 | 2.462e-7 | 0.002863 |
| Routed aggregate | 768 | 1.072e-6 | 2.369e-7 | 0.0001921 |
| Sparse attention outputs | 4096 | 4.624e-9 | 4.633e-10 | 0.0001725 |

Gate logits and down projection matched ordered FP32 exactly. All ten
expert IDs matched FP64 in order with cutoff margin 0.002513. All 1315972
sparse column values matched. All 2048 selected positions matched FP64
as a set and the ordered FP32 reference exactly. Ranks 170 and 171
reversed relative to FP64. Scores for positions 796 and 974 both round
to 3.0989776e-7 in FP32, with lower ID first. FP64 separates them by
about 9.93e-15. The last selected and first excluded scores were
approximately -6.07345e-7 and -6.18754e-7. The tie did not change membership.

This evidence covers CPU operators on controlled inputs. It does not
qualify an official model run, connected decoder block, autoregressive
inference, accuracy, GPU memory, performance or production deployment.
