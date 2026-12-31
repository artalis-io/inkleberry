# Nano integration record

See the [performance audit](nano-125.md) for frozen Nano-125,
the Nano-150 fusion trials, overlap and the physical counter handoff.
The [three numerical contracts](nano-precision.md#numerical-contracts-for-nano-150)
separate repeatability, profile equivalence and exact arithmetic evidence.

See the [precision investigation](nano-precision.md) for all 42 expert
membership changes, the fifth-position logits, the independent NeMo
comparison, gated RMS and query interventions, fixed-input router
and sparse kernel comparisons, weighted W2, binary64 GDP carry,
external spark.cu results and instructions for an official capture.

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
src at this commit. No upstream scripts ran. The later external SM120a comparison uses
the audited kernels in a separate process. MIT,
copyright 2026 André Ginja. The later MXFP4 port includes the full MIT license in
`cuda/spark_mxfp4.cuh`. Makefile lines 1–35 and link rule use C++17, pthreads, CUDA 13,
NVCC -O3, cuBLAS and Lt (NVIDIA CUDA terms), default sm_121a on GB10,
no fast math, EXACT=1 disables FMA contraction. System GCC runtime uses
GPL with runtime exception and Linux glibc uses LGPL. image_decode.hpp:67
embeds stb_image 2.34 (public domain or MIT). No dependency added here.
scripts/download_mistral5_nano.sh:24–32 follows an unpinned model and
offers derived WHT64-LDLQ weights. Do not equate that workflow with the
[verified metadata and separate model license](mistral-nano.md).
Reject derived weights. Independent static cross-checks below use
[Mistral's NVIDIA implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
and pinned params. The full Mistral worker remains unverified. The external
spark.cu fifth greedy ID differs from the original five native profiles.
The later packed residual and router experiments also choose 1050 there,
but disagree at other positions. Instrumented external runs showed
later logit drift even when their greedy IDs matched.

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
| GDP and residuals | src/cpu/nemochonk composes CPU operators, via ifn_cpu_linear and ifn_cpu_bf16_dot | stepwise state vs scalar, pinned Mistral FLA and NeMo operator comparisons | all 32 GDP mixers and three residual streams connected. SM120a FLA state within bounds, gated outputs differ. [Tree reduction](nano-precision.md#gdp-reduction-order-on-rtx) reduces local errors but worsens fifth KL |
| DSA | CPU reference owns causal positions, CPU score/select and attention operators | exact ordered indices and softmax at 2047, 2048 and 2049 | eight connected mixers. Short official FP8 comparisons fail. BF16 numerator control reduces differences but moves away from FP64 |
| MoE | src/cpu/nemochonk uses ifn_cpu_route_sigmoid and ifn_cpu_mxfp4_linear | logits, ranks, weights, each expert and sum vs independent loops | 28 connected routed blocks. Packed router control reproduced 1400 official IDs and weights on its trace. Weighted W2 CPU Torch sums agree. Original MXFP8 zero-group and higher-precision gates fail. [Rounded-log2 CUDA control](nano-precision.md#dynamic-mxfp8-at-the-minimum-exponent) matches Torch fixtures |
| GPU | src/engine/device_backend.h, src/cuda adapters and abi/cuda.json, kernels in cuda | compare same fixtures, reject unsupported capabilities | SM120a full graph, five-token differential and natural EOS trial. Ordered fails higher-precision gates. Binary64 carry passes local bounds but misses two exact state observations. [Five greedy decisions match in one aligned mixed control](nano-precision.md#router-capture-and-score-margins), strict equality fails. [Longer conversation](nano-precision.md#conversation-logits-and-selection) agrees on 24 of 26 greedy predictions. Performance pending |
| Lifetime | injected ifn_options, session device and provider executor under src/infer | cancel, reset, repeated and independent sessions, failure cleanup | [Private V1 provider](#private-v1-provider) under qualification. No installed backend |
| Input | family adapter under src/model, serving stays outside math | exact Tekken IDs, UTF-8 fragments and stop decisions | [literal input and stop strings](#literal-text-and-stop-strings), normalized v15 text, complete and [incremental replies](#incremental-visible-replies). SM120a low/high EOS probes and [repeated exact answers](#repeated-exact-answers). General template parity pending |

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

See the connected run below for the next gates. No speed inference follows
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

## Connected CPU lane

M4e connects the mixer and feed-forward paths. M5 has a private ordinary
decoder in the qualification build. It has no provider registration,
installed entry point, speculative path or production performance claim.
The CPU lane is independent of spark.cu.

* `src/model/nemochonk/text.c` binds the embedding, readout and 40
  mixers before allocating a lane. The schedule has 32 GDP and eight
  sparse mixers, four dense feeds, 28 routed feeds and eight mixer-only
  blocks. A dense feed owns the next sublayer's tensors. A shortcut feed
  borrows tensors at the mixer index.
* `src/cpu/nemochonk/lane.c` owns one injected allocation. Two GDP banks
  alternate at token commit. A failed step may dirty scratch, the next
  bank and the uncommitted sparse row. Retrying overwrites all three.
  Reset clears bank zero and hides all cache rows. The model owner and
  allocator context outlive the lane. Null logits skip vocabulary work
  for interior prefill positions. A caller must discard partial logits
  on failure. The qualification observer borrows spans synchronously.
* `residual.c`, `block.c` and `routed.c` read the shortcut before writing
  the mixer result. The shared feed reads the updated residuals. The
  rounded profile keeps the separate clamp rounding point for routed
  experts and FP32 weighted accumulation. M4b retains its FP32 control.
* `projection.c` and `attention.c` use the model-independent CPU MXFP8
  codec. Group size is 32 for linear activations and 128 for cached
  operands. Index keys and queries use an amax floor of 1e-10. KV uses
  zero. Dequantized FP32 rows consume more space than packed device KV.
  Selection considers every visible row including the current position.
* `src/model/nemochonk/tekken.c` verifies the pinned file before reading
  byte ranks. The display field for NUL cannot pass the shared JSON text
  reader. The adapter skips the pinned single display line after reading
  the authoritative bytes. It reuses the vocabulary lookup, byte decoder,
  UTF-8 scanner and exclusive tokenizer scratch. `encode.c` bounds a call
  to 65536 bytes and an individual match to 4096 bytes. The private build uses
  [pinned Unicode 16 category transitions](#tekken-unicode-categories).
  Only BOS, one instruction pair and ordinary user text are rendered.

### Tekken Unicode categories

The build Python used to decide number grouping. With the pinned v15
file, Mistral Common 2.0.0rc1 and tiktoken 0.14.0, ASCII `1234` followed
by Garay digit zero (U+10D40) starts with IDs 1690 and 3096. A Unicode
15 table treats the suffix as unassigned. Tolong Siki digit zero
(U+11DE0) instead gives 1049 and 16557. Unicode 17 treats this suffix
as a number and changed those IDs to 1690 and 3096. The checkpoint
test in `test/nano_encode.c` checks both full sequences.

`config/nano/tekken-16.txt` stores each transition as a hexadecimal
start followed by a class tag defined in `tools/tekken_classes.py`.
Normal builds check its digest and expand it offline. To reproduce
from the [pinned input](../../THIRD_PARTY.md) run

```sh
python3 tools/tekken_classes.py --regenerate UnicodeData.txt /tmp/tekken-16.txt
cmp /tmp/tekken-16.txt config/nano/tekken-16.txt
```

Local Python 3.9 through 3.15 emitted identical includes. In a separate
extracted source build, the checkpoint tests passed with the pinned
table and failed as intended when rebuilt with the original generator
under Python 3.12 and 3.15. Both corrupted input digest controls
failed before writing output. All flags
matched an independent scan of Python 3.14's Unicode 16 database.
Against the Mistral Common tokenizer above, all 24,256 ordinary text
cases matched exactly. For each distinct nonzero scalar at or one
step either side of a transition, substitute it for X in `1234X`,
`abXCD`, `!X a` and `  X123`. An additional 36,000 seeded mixed-script
strings also matched. The 27 chat prompts retained all 873 IDs.
Run the transition check in a UTF-8 POSIX environment with the
reference packages installed.

```sh
python3 -B test/nano_quality.py --unicode .build/nano-encode "$CHECKPOINT"
```

These checks cover token IDs only. Full template and model parity
remain open.

### Real checkpoint controls

Use an isolated Linux checkout with the same nine pinned files as M4d.
Keep every trace private. The capture contains checkpoint-derived data.
The default check pipes data into memory. NumPy is test-only.

```sh
make -j3 nano-check audit-check .build/nano-capture
.build/nano-text-bind "$CHECKPOINT"
.build/nano-tekken "$CHECKPOINT"
.build/nano-encode "$CHECKPOINT" Hi
.build/nano-lane "$CHECKPOINT"
make nano-connected-check NANO_CHECKPOINT="$CHECKPOINT"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test/nano_connected.py \
    .build/nano-capture "$CHECKPOINT" --scalar-diagnostic --free-running
.build/nano-chat "$CHECKPOINT" Hi
```

On rtx-85b4, Linux GCC 13.3, strict FP32 without contraction, NumPy 1.26.4,
one BLAS thread, no GPU, c91426d passed allocation refusal, cancellation
after the first sparse mixer, retry, context exhaustion and reset. For
input IDs 1 and 42, greedy IDs were 1468 and 1010. Skipping readout for
ID 1 after reset preserved all 262144 logits at ID 42 bitwise. On macOS
all 261144 ordinary byte tokens round-tripped. A separate local comparison
against the pinned regex under Node 22.22.0 and independent list merges
matched 815 strings with the Unicode 17.0.0 build table. This is sample
evidence. The checked-in test retains four examples plus the Hi template.

### Numerical findings

The higher-precision connected gate **failed**. Capture 0406bd0 and
reference 088d49a checked 18400460 entries at two positions. Each stage
uses captured boundaries to isolate error. The GDP matrix recurrence
propagates independent state. Ordered projections use FP32 cumulative sums.
The other controls include binary64 nonlinearities, explicit BF16 rounding,
exact discrete decisions and the M4d state bound. The first miss was
position zero, checkpoint sublayer 4, GDP gated output.

| Boundary | Values | Misses | Max absolute | Mean absolute | Max relative |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDP state | 12582912 | 0 | 1.752e-6 | 5.212e-10 | 0.2384 |
| GDP gated | 98304 | 11 | 0.2464 | 0.0005558 | 0.008991 |
| Dense and shared activation | 327680 | 7 | 4.657e-10 | 8.527e-15 | 0.006944 |
| Streams | 737280 | 10 | 0.001953125 | 3.484e-9 | 0.007519 |
| Attention outputs | 65536 | 4 | 0.001953125 | 7.637e-8 | 0.007246 |
| Router weights | 560 | 0 | 1.155e-7 | 2.034e-8 | 2.677e-7 |

Relative error divides by at least 1e-12. All 560 ordered expert IDs,
24 sparse IDs, individual expert outputs, final projections and both
top tens matched at their captured inputs. The short run never crosses
the 2048 cutoff. A separate Linux ordered diagnostic at 945bb0c using
libm float functions passed all 18400460 comparisons. The 32 misses
disappeared at the scalar arithmetic boundaries. This does not change
the original gate or establish agreement with official Mistral inference.

At 9f496cc the free-running diagnostic propagated only reference results
from the embedding through both tokens. FP32 convolutions and routing
were also checked exactly. All 18400460 values matched, including every
vocabulary logit. Top ten overlap was ten at both positions, KL divergence
was zero and greedy IDs matched. This is a separate Linux scalar profile.
Its libm dependency is shared with the host under test. Two tokens are
insufficient evidence for long-context stability or generated task quality.

### Request integration

The CPU Mini adapter fixes Inkling format and vocabulary at
`src/infer/cpu/provider.c` lines 179, 213 and 334, and EOS policy at
`src/infer/cpu/request.c` line 147. Leave those files untouched.
`src/infer/cpu/nemochonk/executor.c` uses the common-only build of
`infer.c`, `infer_lifecycle.c` and `infer_request.c`. Model and session
owners embed the shared handles. Use the existing nested allocator to
charge the model directory, session logits and lazy lane allocation.
The CPU lane has no access to provider state. Its cancellation context is
borrowed for one synchronous step. Shared admission copies input and
reserves all requested output tokens. The executor publishes prefill
progress, raw token events and EOS 2. The caller owns chat formatting.
Use `.build/nano-executor "$CHECKPOINT"` for the private lifecycle probe.
The original direct-lane chat probe at 69e6aff completed eight greedy
steps after the four-token Hi prompt. The probe now uses the executor.
No ABI symbol, CPU Mini path, production source group or default changed.

### CUDA projection qualification

`cuda/ordered_bf16.cuh` and `cuda/ordered_mx.cuh` implement row-major
ordered dots with separate round-to-nearest multiply and add. The checked
C++ adapters in `src/cuda/ordered_*.hpp` borrow spans and a non-default
stream. No new C bridge entry was needed. `test/nano_cuda.cu` uses
`ifn_cuda_device_backend` for context, stream, allocations, copies, sync and
cleanup. The qualification target removes fast math and sets
`--fmad=false --ftz=false` for these operators only. One thread per row
is a correctness control. The initial control used CPU packing and activation rounding.

At 1cef092 on core-1 (rtx-85b4), RTX PRO 6000 Blackwell Max-Q GPU 0,
driver 620.70.10, CUDA 13.5.37, SM120a, the idle guard admitted the device.
All FP32 results matched bitwise, including partial thread blocks. The
consumer rejected a one-byte short input for every valid launch.

| Format | Synthetic | Checkpoint rows, first 257 of each matrix |
| --- | --- | --- |
| BF16 | 257 × 33 | output, layer 0 GDP Q, layer 5 gate, each 3072 columns |
| MXFP4 | 8 × 64 | layer 5 expert 0 W1 and W2, 768 and 4096 columns |
| MXFP8 | none | first dense W1 and first sparse O, 3072 and 4096 columns |

Both GPUs returned to 2 and 26 MiB respectively, no compute process
remained and observed services were unchanged. The x86 host also built
and linked the SM121a image. Both GB10 hosts were serving HS models.
No native GB10 test or matched HS measurement ran. On an approved idle
device only, use the normal reservation and `INKLEBERRY_TEST_GPU_UUID`
with `make nano-cuda-check CUDA_ARCH=120a NANO_CHECKPOINT="$CHECKPOINT"`.
Hardware-specific memory planning, official-reference
traces, long context, matched Mini and Small GPU controls and performance
qualification are open. Keep optimizations and speculative execution off.

### Executor and GDP follow-up

The initial executor test at 050d1a2 exposed a missing READY transition
after private session attachment. The chat consumer also returned
IFN_INFER_NOT_READY. Commit 5ab61d7 fixes publication and adds a
synthetic cancellation test with test-only admission pins. The real CPU
executor rerun passed cancellation before begin, copied input, busy
parent close, callback stop, one-shot enforcement, two independent
sessions and repetition. Sessions were interleaved serially.

At 71869cc, `make nano-gdp-cuda-check` on the same guarded RTX device
used layer-zero weights with basis channels 0, 31, 32, 1536, 3071,
then 0 after reset. CPU projections supplied CUDA with QKV, decay,
beta and gate inputs. CUDA ran four-tap convolution, SiLU, normalization,
three recurrent corrections and gated RMS. Each device step consumed
its own preceding device history. All 101376 BF16 convolution values and
9216 gated values matched the scalar control. Across 1179648 FP32 state
values, maximum absolute error was 2.329e-10 and mean absolute error
1.009e-12 with zero misses at 2e-6. In-place state aliasing was rejected.
The device returned to 2 MiB with no compute process. Projection through
the final output matrix remains outside this device test.

The executor chat rerun at 5ab61d7 matched all eight token events and
decoded bytes from the direct 69e6aff probe. The context reservation
includes the full output allowance. This checks plumbing with one
short turn, without establishing conversation quality or EOS behavior.
At 71869cc the Linux CPU and installed-consumer checks, both Small
protocol compilers, Small preflight, admission, recovery, 66 HTTP cases
and focused Clang ASan/UBSan controls passed. The ordered projection
and GDP targets both compiled and linked for SM121a on the x86 host.

### Device history and sparse controls under review

The private `src/engine/nemochonk/history.c` planner uses
`ifn_state_layout` with 256-byte alignment. Each of two GDP banks
holds 31,653,888 bytes for 32 mixers including convolution history.
Eight caches add 20,480 bytes per position for dequantized FP32 keys,
values and index rows. At the 8192-position admission cap this totals
231,079,936 bytes excluding weights, scratch and stream resources.

The session borrows a stream and fill operation and uses
`ifn_device_backend` for capacity, allocation, synchronization and release.
Reset clears the initial bank and hides old cache rows by setting the
position to zero. Callers must fully overwrite the alternate bank and
current row before committing a step. Cancellation leaves the position
unchanged. Local `make nano-history-check` and Clang ASan/UBSan passed
with mock callbacks, including short budgets, failed initialization,
cancellation, retry, exhausted context and failed sync and release.
The guarded layer-zero test below uses this history. A full session must still populate all mixer slots and attention caches.

The exhaustive `nano-sparse-cuda-check` control requires exact ordered
indices at 1, 2047, 2048 and 2049 visible rows and maximum absolute
head error at most 5e-5 against the scalar implementation on M4d operands.
At 7d75ec7 on the same guarded RTX device all four lengths passed,
including the nonfinite index negative control. Maximum absolute error
was 0, 6.985e-10, 6.985e-10 and 5.821e-10 respectively. Every selected
index agreed in order. The run used causal basis operands, without
device-side cache construction or end-to-end attention projections.
At c1c76ff the sparse and session GDP targets compiled and linked for
SM121a on x86. Linux nano-check passed. Native GB10 remains untested.

### Connected GDP and dynamic FP8 checks

At c1c76ff the RTX GDP comparison cancelled a step after writing a
candidate from a different input, checked that the committed position
and both bank addresses remained unchanged, retried and reset at
capacity. At 1e5c961 the same test uploaded all seven BF16 matrices
through `ifn_nano_upload_gdp_matrices` in the engine, rejecting a short
destination. Starting from six basis inputs, ordered GPU projections
produced the six inputs to convolution and recurrence and the projected
mixer output. All 111168 input projection values and 18432 final values
matched the CPU profile bitwise. Both runs retained the convolution,
gate and state results of 71869cc. This covers one mixer with host
coefficient preparation. The test owns the launch sequence.

At 7156b02 the RTX projection control used CUDA E4M3 conversion with
dynamic power-of-two scales. Across 129 groups per combination of
width (32 or 128) and peak floor (0 or 1e-10), every scale and all
41280 reconstructed values matched the scalar control bitwise. Cases
include signed zero, ties, vanishing groups and the 448 boundary.
Nonfinite input and overflow on reconstruction returned invalid scales.
The two real MXFP8 matrix comparisons above now round the activation
on device. Their activations and FP32 products remained bitwise equal.
Weight packing still runs on the CPU. Both this image and the connected
GDP test compiled for SM121a on x86.

### Router and expert checks

On the same guarded RTX device, `make nano-route-cuda-check` uses the
layer 5 M4d gate input. At 63640d5 all 512 logits agreed bitwise,
the ten IDs matched in order and maximum absolute weight error was zero
(limit 2e-7). A single-ULP bias lifted the last candidate above an
otherwise tied group. Remaining ties selected lower IDs. A nonfinite
bias and invalid counts were rejected.

At e157d43 the device also computed the latent projection, both MXFP4
matrices per selected expert, capped squared ReLU and selection-order
weighted reduction. The latent projection agreed bitwise, all 7680
individual BF16 values and all 768 aggregate values matched the scalar
BF16 profile exactly. The host bound and copied each selected expert
into reusable device scratch after reading the IDs. The test stops
before output normalization, expansion and residual addition. Both
router and expert checks use original kernels. No spark.cu source was
copied. The SM121a image linked on x86.

Linux CPU checks at 63640d5 passed installed consumer and contract
tests, Small preflight, admission, GCC and Clang protocols, recovery
and 66 HTTP cases. These checks do not measure either Inkling model's
device performance.

### C engine launch sequence

The private `src/engine/nemochonk/gdp_step.c` entry at 22074b5 enqueues
all seven projections and the recurrent operation on the history owner's
stream. It uses the checked trampoline pattern of `checked_prefill.h`
through `src/engine/ordered/checked.h` and `src/cuda/checked_ordered.cu`.
Common operand records live in `src/core/ordered/gdp_types.h`. The
retained CUDA bridge schema, installed ABI, generated distribution and
production build stay unchanged. Publication remains the token owner's
responsibility. A failed launch invalidates the history until cleanup.
At d3460ab `make nano-launch-check` injected a failure at each of eight
calls with both bank parities and checked the final mixer slot,
short-circuiting, unchanged position and rejection of subsequent work.

The C engine rerun at 22074b5 reproduced the earlier layer-zero GPU
comparison on SM120a, including cancellation and reset. Maximum FP32
state error was 2.329e-10, mean 1.009e-12 and the projected, convolution
and gated values matched. The device returned to 2 MiB with no compute
process. SM121a compiled on x86. This basis probe alone covers one mixer. See the connected run below.

GCC rejected the initial fault probe because the mock stream address
escaped through the caller's history. Commit 001ed7e keeps both in
the same scope. The compiler warning remains enabled.
The isolated Linux rerun at 001ed7e passed focused Clang ASan and
UBSan, GCC Nano and launch controls, architecture checks, generated
checks, reference-free builds and extracted release packages.

At e309bf3 `src/engine/nemochonk/route_step.c` took over gate, latent
projection and expert sequencing through `src/cuda/checked_experts.cu`.
The private step borrows the admitted block, scratch and stream. Only
the selected metadata is needed on the host for binding. There is no
persistent expert cache in this control. After cancellation between
the second and third expert, a synchronized retry using the same
scratch reproduced all gate, ID, weight, individual and aggregate
results above on SM120a. The SM121a image linked on x86.

At d92fc97 `src/engine/nemochonk/sparse_step.c` stages dequantized
index, key and value rows through the existing device-copy callback.
A bit per mixer guards access to the current row. Cancellation, reset
and successful position advance clear the bits. The caller must stage
each mixer for every token. The control drives only the final cache
slot and computes attention at the four lengths above. It skips
attention evaluation on intermediate rows, while still staging them
in order. This does not qualify a full 2049-token prefill.

The guarded SM120a rerun passed with exactly the same ordered indices
and maximum errors as 7d75ec7. It also rejected an unstaged row,
cancelled and retried a different first row, enforced capacity and
rejected a nonfinite row after reset. The image compiled for SM121a on
x86. Linux sanitizer, reference-free and extracted release checks passed
at d92fc97. At e2e1c20 GCC and Clang ASan/UBSan passed additional
failure injection for each row copy, wrong mixer and failed launch.
No compute processes remained on either RTX GPU at teardown.

### M5 connected device control

This is a private, single-device, batch-one qualification build. All
kernels here were written independently. No spark.cu code was incorporated.
Use the same guarded RTX device, driver and compiler as above. The ordered
kernels remove fast math and use `--fmad=false --ftz=false`, with explicit
fused operations where required by the residual contract.

* At 9ef0911, 92,160 values matched through the first feed input on IDs
  1 and 42. At 8654b0c the MXFP8 pack control matched 1,842,176 codes
  and 57,568 scales from dense W1 and sparse output rows. At ca3ab3a the
  sparse sublayer 5 control matched both direct embedding inputs through
  cache conversion, ordered positions and output projection.
* The first complete dense control at 7720a0d missed one activation by
  0.125. At input 5.53125 CUDA tanhf changed the rounded square. Using
  binary64 tanh fixed that case but differed from Linux tanhf on two
  second-token activations. At 421fd35 the session builds a curve from
  host tanhf over the 32,640 finite nonnegative BF16 codes. The device
  uses it for dense and shared feeds. Exhaustive curve checks and all
  141,312 first-block comparisons passed. Host libm remains a dependency
  of this arithmetic profile.
* `src/engine/nemochonk/forward.c` sequences the two mixers, residual
  reads and writes, dense path and latent shortcut. `device_lane.c`
  borrows a bound text view, device callbacks and stream. It stages
  weights per operation on each token. It reads out 8,192 vocabulary
  rows at a time on demand. A finite-state scan and synchronization
  precede history commit. The two-token plan requested 254,931,088 bytes
  of workspace and 63,348,736 bytes of history. These exclude context,
  driver overhead and mapped weights. They are not peak measurements.
* At 09062b6 `src/infer/nemochonk/request.c` took over the private
  checkpoint owner and greedy generation loop. The CPU adapter and
  `device_session.c` bind the existing inference executor at session
  attachment. The device consumer owns the active scope and stream
  through close. No installed backend or serving path changed.

The initial 29e3a37 run matched both greedy IDs but failed against the
scalar capture. The first out-of-bound value was convolution channel
15488 at position zero, sublayer 16. There were 111 unequal ordered
expert slots. Top-ten overlaps were 10 and 9 with KL 0.00026616 and
0.067067. At a426523 the ordered kernels evaluate exp and decay log1p
in binary64 before rounding each result to FP32. Limits were unchanged.

| Two-token control on core-1 | Result |
| --- | --- |
| 0406bd0 scalar vs a426523 device, 18,400,460 values | Passed. Only recurrent state differed. Max absolute 1.49012e-8, mean absolute 8.50425e-13, max relative 0.001486 against an absolute limit of 2e-6 |
| Discrete choices and readout | 560 expert slots, 24 sparse positions, both ordered top tens and all 524,288 logits matched. Greedy 1468 and 1010. KL zero at both positions |
| Free-running device diagnostic at 8e082d9 | All 18,400,460 values exact with independent NumPy binary64 exp and log1p rounded to FP32. Host tanhf shared for the dense curve. KL zero at both positions |
| Independent higher-precision replay | **Failed** at 32 entries with the same counts as the scalar run above. First miss at position zero, sublayer 4. Eleven gated, seven activations, ten stream values and four attention outputs. No thresholds changed |
| Device lane transaction | Cancellation, retry, context bound, reset, prefill without readout then decode reproduced the second logit vector exactly |
| Private Tekken request at c12277e | All eight token events and decoded bytes for the four-token Hi prompt matched the saved CPU executor output |

The guarded 697facb `nano-device-executor-check` passed pre-cancellation
before and after preparation, callback stop, busy handle checks, rejection
of a second device session, alternating one- and two-token requests and
close retry after an injected release refusal. Both GPUs returned to
2 and 26 MiB with no remaining compute processes.

For reproduction, use the reservation and guard described above with
`nano-device-lane-check NANO_PRIVATE_TRACE=/private/new-file` and
`nano-device-chat-check`. Choose a fresh restricted file outside Git.
On the isolated Linux host with NumPy and one BLAS thread, run
`python3 -B test/nano_compare_device.py "$CHECKPOINT/params.json" "$CPU_TRACE" "$GPU_TRACE"`.
The two traces must be distinct. Run `test/nano_trace_controls.py`
for isolated corruption and near-tie tests. Use
`python3 -B test/nano_connected.py unused "$CHECKPOINT" --trace "$GPU_TRACE"`
for the higher-precision gate. Run separately with
`--device-diagnostic --free-running` for the rounded device arithmetic.
Only the latter propagates independently computed boundaries throughout.
Keep traces, decoded output and derived artifacts private.

At c12277e the Linux host and both installation checks, Small preflight,
admission, GCC and Clang protocols, recovery and 66 HTTP cases passed.
Reference-free and extracted distribution checks passed. At 697facb
focused Clang ASan/UBSan, architecture and generated checks passed.
At 7ffb675 a binary64 affine GDP scan agreed with sequential updates for
17 steps at chunk sizes 1, 2, 3, 4, 8, 16 and 17. This synthetic control
does not qualify a batched prefill kernel.

The decoder and chat linked for SM121a on x86. Both GB10s were serving
vLLM and were left alone. Official execution parity, long prompts,
and performance remained open at that stage. Matched Inkling regressions
are recorded below. No M6
optimizations, production registration or deployment are authorized
by these measurements.

### M5 arithmetic diagnostics and four-tap history

The separate `nano-wide-lane-check` executable isolates sensitivity to
precision. Its private object flags do not apply to the ordinary GPU
lane, CPU lane, chat or installed products. The model, parameter bytes,
FP32 state storage, ten-expert count, sparse selection algorithm, stream
ownership and projection order stay fixed. These builds do not estimate
throughput.

* At 50c4bc7 binary64 within the GDP update removed all eleven gated
  misses on the two-token comparison. The stored-state maximum absolute
  error fell to 2.05513e-7. The changed inputs exposed 13 index query
  differences at sublayer 57. Seven activation, seven residual and one
  attention value also missed. The local row uses 128 doubles per lane.
  Check spills and occupancy before considering any production use.
* At f8ada01, also widening the dense activation, residual factors and
  selected attention left the same 13 index query misses. The selected
  attention diagnostic uses 16 KiB of shared probability storage per head
  and block. Neither the score ranking nor causal cutoff changed.
* At 6240ef2, widening layer norm in the diagnostic cleared those
  differences. The unchanged higher-precision comparison passed all
  18,400,460 checks. State maximum absolute error was 2.19534e-7 and
  router weight maximum absolute error was 1.48844e-7. Independent
  free-running replay via `--wide-diagnostic --free-running` matched all
  values exactly. This uses matrix recurrence, then FP32 storage at each
  token boundary. It does not establish Mistral runtime parity.

Set `NANO_FIVE=1` on either guarded lane target, or append `--five`
to the CPU capture and each Python comparison. The sequence is 1, 42,
17, 42, 2047. The fifth position evicts the first projection from each
four-tap history. Both GPU builds passed reset and prefill replay. Their
respective original two-token prefixes matched byte for byte. Preserve
the full private log to run `python3 -B test/nano_trace_summary.py LOG --five`.
It verifies the field inventory and weights mean errors by sample count.
A comparison miss still yields nonzero status.

At 80c349b the five-token ordered GPU capture passed against the CPU
lane across 46,001,210 entries. Maximum absolute differences were
4.47035e-8 for state and 1.19209e-7 for expert weights. Mean absolute
state error was 3.57076e-12 and max relative error 0.12247 using the
1e-12 denominator floor. Every other field matched exactly. All five
logit vectors and top tens matched with KL zero. Free-running device
replay at 370cafc was exact across every entry.

The wider build gives **different decisions**. Against ordered GPU,
the first unequal expert slot was at position zero, sublayer 50.
Across five positions, 295 of 1,400 ordered expert slots and 8 of 120
sparse slots differed. Top-ten sets overlapped by 10, 9, 9, 9 and 8.
At position four the same two IDs exchanged ranks. The ordered winner
3980 had margin 0.0115662 and the wider winner 33852 had margin 0.230281.
KL from ordered to wider was 0.0125044 there. Preserve both traces and
obtain independent official evidence before selecting a precision
profile. The diagnostic remains opt-in.

The two-token result did not carry over to five tokens. Keep the
original higher-precision gates separate from the exact free-running
arithmetic checks.

| Five-token comparison | Ordered GPU | Wider diagnostic |
| --- | ---: | ---: |
| Higher-precision misses / 46,001,210 | 98 | 4 |
| Convolution / gated GDP | 1 / 33 | 1 / 3 |
| Feed inputs / dense activations / streams | 3 / 17 / 24 | 0 / 0 / 0 |
| Attention outputs / expert weights | 19 / 1 | 0 / 0 |
| State maximum absolute error vs binary64 recurrence | 1.87745e-6 | 3.67740e-7 |
| Exact free-running misses / 46,001,210 | 0 | 1 |

The ordered weight miss was 2.54345e-7 against 2e-7. The wider
free-running replay differed at position 3, sublayer 41, state entry
127037 by 9.09495e-13. Both arithmetic replays matched their respective
logits, ordered top tens and greedy choices at every position. The
wider diagnostic cannot replace the ordered lane based on this evidence.

To isolate the four higher-precision misses, run
`python3 -B test/nano_gdp_precision.py "$CHECKPOINT" "$WIDE_FIVE_TRACE" 0 41 43 61 63`.
At 993d531 restoring the previous captured FP32 state removed the three
gated misses at position 2 sublayer 61 and position 3 sublayers 43 and
63. Holding that state fixed left the position 3 sublayer 0 convolution
miss at channel 1278. Using the FP32 tap sum removed it even with
binary64 SiLU. Widening SiLU alone introduced a difference at position
4 sublayer 63 channel 10000. These interventions explain sensitivity.
They do not change the acceptance comparator or select a production
arithmetic profile.

### Matched Inkling controls

The Linux builds compare clean archives of release base 8d7f3ee and
6d9d9c3 on core-1 with GCC 13, CUDA 13.5.37 and SM120a. At 84316de
Linux sanitize and both modular and amalgamated fuzz smoke passed.

Mini used the pinned c9d028302cd0 weights and tokenizer. The guarded
`tools/precision_tradeoff.py` copy-8192 spot check verified source
manifests, input IDs, model hashes and outputs. Order was base, branch,
branch, base, with one warmup and five measured runs per process.
The 8,194-token prompt generated 361 tokens with NVFP4, FP8 KV,
graphs, greedy AR and a 65,536-token session. All 24 runs retrieved the
exact target, ended at EOS and shared one output digest. No sampled
thermal slowdown. Sampled peak was 17,184 MiB for all four processes.

| Median over ten measured runs per arm | Base | Branch |
| --- | ---: | ---: |
| Prefill tokens/s | 10407.495 | 10403.820 |
| Post-first-token decode tokens/s | 218.660 | 218.760 |
| TTFT ms | 787.634 | 787.924 |
| Total ms | 2433.653 | 2433.848 |
| Pooled inter-token ms p50 / p95 / p99 | 4.572 / 4.583 / 4.589 | 4.571 / 4.582 / 4.587 |

Prefill sample standard deviations were 43.588 and 17.661 tokens/s.
Decode standard deviations were 0.117 and 0.128 tokens/s. The observed
differences fit that variation. This single case cannot bound all
workloads. No baselines or acceptance criteria changed.

Small passed admission and both throughput builds linked the native
provider, companions, boundary probe and client. CUDA disassembly of
frame and persistent differed only on function name lines. The staging
library matched byte for byte. Host text changed in the checkpoint load
and safetensors routines.

For the matched [P1 worker](../performance/small-decode/persistent-worker.md)
runs, the operator provided private read-only copies of both fixtures
and access to the existing shared locks. The serialized panel matched
the published SHA-256. Both locks were held across the release run,
branch run and teardown. Each run checked both RTX UUIDs for idleness.
The P1 worker is a separate qualification target from the throughput
provider. The two processes used the same pinned 885d78bfca61 checkpoint,
six OpenMP threads and no serving endpoint. Both passed the P1 checker,
including fault injection, reset, retirement and memory budgets. All
113 request digests matched across builds, including 13 long requests
and 100 short requests.

| Small P1 | Base | Branch |
| --- | ---: | ---: |
| Six warm 8192-token prompts, median TTFT s | 8.2652 | 7.5001 |
| Warm pooled decode tokens/s | 41.8196 | 44.0671 |
| Short median TTFT s | 1.55344 | 1.54886 |
| Short pooled decode tokens/s | 26.9211 | 27.9640 |
| Maximum reported device usage MiB, GPU 0 / 1 | 91907.25 / 93249.31 | 91907.25 / 93249.31 |

TTFT includes first-token work. It does not isolate prefill kernel
throughput. The release ran first. CPU-only reference work overlapped
parts of the measurements and file cache warmth can differ. The data
show no slowdown on these cases and do not establish a speedup.
Both GPUs returned to 2 and 26 MiB with no compute processes. The
inference service remained inactive and metrics remained running.

MSVC flagged signed/unsigned comparisons in the Nano request and launch
tests at 0813c9d. Commit 5b76db1 uses the ABI types for expected status
and finish reason without changing the assertions or warning policy.
Hosted MSVC passed at a48e032. Each new head still requires CI. The HS
comparison is deferred until access is configured. GB10 qualification
remains pending.

### Independent five-position logits

The [pinned Mistral reference hardware list](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/README.md#hardware)
covers SM90, SM100 and SM103. Neither an RTX SM120a result nor a GB10
SM121a result establishes agreement with that reference.

For an independent capture, start a fresh batch-one session on the
pinned Nano revision. Supply exactly the IDs in `test/nano_trace_input.h`
(1, 42, 17, 42, 2047), one at a time, retaining the state. Disable MTP,
sampling transforms, template insertion and automatic special tokens.
Save the full vocabulary logits after each input before sampling in token
ID order. Use five contiguous rows of 262144 little-endian FP32 values,
no header (5242880 bytes). Keep the file private. Record its SHA-256,
checkpoint and reference commits, driver, GPU, kernel choices, arithmetic
and cache dtypes, and exact invocation alongside it. Verify this provenance
separately. The binary format cannot authenticate the input or engine.

```sh
python3 -B test/nano_logits.py --raw-reference "$REFERENCE_F32" "$DEVICE_FIVE_TRACE"
```

Without the flag both arguments are native five-position traces.
The tool reports KL(reference || candidate), absolute errors, relative
errors for nonzero references, changes at zeros, top-ten overlap and
rank matches. Ties use lower IDs first. The tool reports both top-two
margins and exits unsuccessfully on a greedy split. A zero exit alone
does not qualify arithmetic or intermediate decisions.

At b692bb5 all four NumPy controls passed on core-1. Repacking the
scalar trace as raw logits and reading it back matched the ordered RTX
trace at all 1310720 logits. This checks the reader only. Comparing
ordered RTX to wide RTX, KL was already 0.000402219 at position zero
and reached 0.0581803 at position one. At position four KL was
0.0125044, maximum absolute error 0.981423, mean absolute error
0.137882 and eight top-ten IDs overlapped with none at the same rank.
The tool rejected the first greedy split there as expected. Independent
Mistral logits remain pending.

### GDP rounding and decision changes

At 264a66a the CPU-only decimal check verified all 60861 tensor
entries against the pinned checkpoint on core-1. Reproduce the
single-row investigation with

```sh
python3 -B test/nano_trace_controls.py
python3 -B test/nano_state_rounding.py "$CHECKPOINT" "$WIDE_FIVE_TRACE" 3 41 127037
```

All five controls passed. Holding the captured prior FP32 bank,
convolution and block input fixed, the decimal recurrence reproduced
all 128 stored entries in the disputed GPU row. Both 60 and 100
decimal digits selected the same FP32 neighbors. Entry 127037 was
only 4.91873e-7 FP32 ulps from a rounding midpoint. This supports
the GPU rounding for that row. It does not erase the binary64
affine replay mismatch or qualify the complete recurrence.

Comparing the saved ordered and wide GPU traces by position,
expert membership changed in 2, 7, 6, 19 and 8 of 28 routed
groups respectively. Including order changes gives 3, 11, 13, 19
and 23 groups. At position zero the first unequal GDP gated output
was at sublayer 4, the first unequal mixer update at 34 and the
first unequal residual streams at 38. At sublayer 50 expert 130
replaced 194 in the wide selection. All eight differing sparse slots
were permutations in four attention calls. These short inputs never
reach pruning. They give no evidence of agreement at the selection
threshold.

### Callback cancellation and session reuse

Before f823c23 a cancelled output callback triggered two resets. The
Nano generator reset the session before the shared request publisher
handled cancellation. A counted synthetic session reproduced two resets
for one token. The Nano adapter now leaves an observed cancellation or
callback error to the publisher. Normal callback stop still takes the
success path. The shared lifecycle and both Inkling adapters are unchanged.

At f823c23 the fixture counted one reset each for callback cancellation,
an invalid callback action and normal stop on the same session. Linux
Clang ASan/UBSan Nano and ordered shard checks passed. The pinned CPU
and guarded CUDA 13.5 SM120a executors on core-1 both emitted ID 1468
for input 1, accepted cancellation from that callback and then passed
the repeated request trials. The GPU release failure and close retry
also passed. Device memory returned to 2 and 26 MiB, with no compute
processes and unchanged inference and metrics service states. This
covers synchronous callback actions. It does not measure a concurrent
cancellation arriving during a successful reset.

## M5 ordinary chat through natural termination

At c136730 the private chat consumer accepted an opt-in
`--until-eos` bound of 128 generated tokens. The default short check
is unchanged. With the pinned checkpoint on core-1, the CPU and guarded
CUDA 13.5 SM120a executors both completed the same single request
“What is 2 + 2? Reply with only the digit.” The 25 token event lines
matched byte for byte including the final digit 4 and EOS 2. SHA-256
of the newline-terminated event lines was
`fca51c68b24f7294d037eb1c888b53fba2aca85152139c39d13c932ebe893ac9`.
No model transcript is committed. This exercises the tokenizer, template,
decoder and terminal callback on one short prompt. It does not settle
the cross-precision disagreement or qualify general chat quality.

The macOS host and both installation checks passed. The standalone
release check passed on retry after two failures reading HTTP metrics
in the equal-deadline test. Four separate 100-iteration runs alternating
base and branch passed. The intermittent failure remains unexplained.
Linux CPU host, both install checks, Small preflight and admission,
both protocol compilers, recovery and 66 HTTP cases passed at c136730.
Linux sanitizer and both fuzz smoke checks passed at d47923b. The
Linux extracted release, reference-free, audit and generated checks
passed at a138596. These local runs do not replace the required hosted
checks. Native SM121a qualification still requires an idle Spark.

### Plain text turns and visible answers

The private model adapter in `src/model/nemochonk/encode.c` accepts
borrowed `ifn_chat_message` spans and reuses the ordinary byte encoder,
existing effort IDs, caller scratch and output. Pass an explicit
`IFN_THINK_LOW`, `IFN_THINK_HIGH` or `IFN_THINK_MAX` to
`ifn_nano_conversation`. The pinned tokenizer's request default is
high. The original `ifn_nano_prompt` deliberately retains the earlier
settings-free fixture. The two forms produce different input IDs.

Source reviewed independently against the Apache-2.0
[Mistral Common 2.0.0rc1 wheel](https://pypi.org/project/mistral-common/2.0.0rc1/)
with SHA-256 `84121c13c9458ab14a269df717583ebf7da3266c8409d0154efb6aaf2d89e634`.
See `protocol/instruct/normalize.py:656–687` and
`tokens/tokenizers/model_settings_builder.py:81–96,284–307` for the
request default. In `tokens/tokenizers/instruct.py`, lines 549–577,
1004–1021, 1265–1294, 1405 and 1520–1539 specify plain turn boundaries
and first-user settings. No wheel code was imported into the library.

After BOS, an optional system span uses 17/18. Settings 36/37 wrap
ordinary JSON such as `{"reasoning_effort": "low"}` once before the
first instruction. Each user span uses 3/4. Each completed assistant
span ends in 2. Require normalized, alternating nonempty text ending
in a user message. Reject names, reasoning chunks, developer roles and
unsupported efforts. A sizing pass precedes output. Limit the input to
1024 messages and 65536 content bytes combined. This covers neither
general request normalization nor tools, schemas or multimodal chunks.

Run `.build/nano-encode "$CHECKPOINT"` against the pinned Tekken file.
At ef3fe11 the system plus two-user fixture matched independent
regex and byte-rank replay at all 26 IDs for each effort. Literal
`[INST]` inside user content produced three ordinary IDs. Truncation,
oversized input, invalid UTF-8, role and settings controls passed.
The separate 815-string ordinary comparison had zero differences.
The [later Mistral Common comparison](#repeated-exact-answers) also
executes the Python request encoder on this fixture.

For the private chat consumer append `--until-eos --effort high` after
the checkpoint and text, using the existing GPU guard for device runs.
At a0d12e1 this mode validates a complete reply before exposing text.
`ifn_nano_answer` accepts an optional leading 34/35 pair enclosing
ordinary tokens, ordinary content and terminal EOS. It rejects nested,
late or unclosed regions, unsupported controls and trailing tokens
after EOS. Only the visible range reaches the existing strict
`ifn_stream_push_bytes` decoder. The request owns EOS accounting.
The byte sink uses length finish to flush UTF-8. This mode buffers
up to 128 events. Use the separate incremental mode below for partial delivery.

On the same arithmetic prompt as above, guarded SM120a low effort
at ef3fe11 matched the 25-event SHA-256 above. High at a0d12e1 also
terminated naturally in 25 events, emitting only hex 34 (digit 4).
High was checked for the visible answer, not the full event digest.
Both teardowns found no compute process, 2/26 MiB on the two devices,
inference inactive and metrics active. The SM121a image compiled on
x86-64 at cef9566. Native GB10 remains untested. Linux host and both
installed checks, Small preflight, admission, both compiler protocol
runs, recovery and 66 HTTP cases passed at a0d12e1.

### Multi-turn recall on SM120a

At 3ea1aa5 the private consumer accepts an optional system span
and completed user/assistant pairs after an explicit effort. The
current question remains the first text argument. All turns enter
the same bounded encoder before checkpoint admission. No tokenizer
logic lives in the request executor. Malformed or out-of-order flags,
an incomplete pair and oversized history were rejected locally.

Under the existing exclusive reservation and idle checks on core-1,
run the following from the isolated CUDA 13.5 build directory.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-chat "$CHECKPOINT" "Which fruit did I choose?" \
    --until-eos --effort low --system "Reply with one lowercase word only." \
    --turn "I choose mango. Remember it." "Understood."
```

The ordinary ordered SM120a request reached EOS in 58 events.
The visible output was exactly `mango` (hex 6d616e676f). GPU memory
returned to 2/26 MiB with no compute processes. Inference remained
inactive and metrics active. This checks one complete supplied history
in a single request. It does not qualify cross-request prefix reuse,
general instruction following or production chat.

### Incremental visible replies

At 9c29f2f the private Tekken adapter shares one token validator
between `ifn_nano_answer` and `ifn_nano_reply_push`. Zero-initialize
one `ifn_nano_reply` per request and discard it after any error.
The validator tracks a leading THINK region, EOS, count and the
first failure. It accepts at most 8192 events including EOS. Only
visible ordinary IDs may reach the byte decoder. Earlier visible
bytes cannot be withdrawn if the suffix is malformed. Use the
complete mode for all-or-nothing control validation.

At 1301a84 the qualification consumer accepts `--stream` with
an explicit effort, using the same normalized turns and 128-event
limit. It pushes visible decoded spans into the existing strict
`ifn_stream`, flushes complete UTF-8 as hex and reports the total
event count on a separate line after EOS. The request callback
stops on an invalid reply, malformed UTF-8 or sink failure. This
is a synchronous private consumer. Provider registration and HTTP
delivery remain outside this check.

```sh
.build/nano-tekken "$CHECKPOINT"
.build/nano-chat --stream-check "$CHECKPOINT"
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-chat "$CHECKPOINT" "Which fruit did I choose?" \
    --stream --effort low --system "Reply with one lowercase word only." \
    --turn "I choose mango. Remember it." "Understood."
```

The first two checks need only the pinned vocabulary. They passed
locally and on Linux under Clang ASan and UBSan. Controls include
interleaved parser states, malformed delimiters, unsupported IDs,
trailing tokens, the event limit, hidden content, U+20AC split across
three byte tokens, a truncated sequence at EOS and a rejecting sink.
The split character must arrive exactly once before EOS.

The guarded SM120a CUDA 13.5 streaming run on core-1 reached EOS
after 58 events. Its only visible bytes were hex 6d616e676f
(`mango`), matching the complete mode above. Repeating the same
streaming request on core-1 with the CPU binary built from 1301a84
matched both visible bytes and the 58-event EOS count. This comparison
does not inspect hidden tokens or intermediate logits. GPU use returned to
2/26 MiB with no compute processes. Inference stayed inactive and
metrics active. This tests one normalization and reply case. No
time-to-first-byte or general quality claim follows.

### Private typed chat requests

At 99d14f5 the private adapter in `src/infer/nemochonk/chat_request.c`
accepts strided V1 messages and explicit low, high or max effort. The
execution owner retains the pinned vocabulary until request close.
Creation consumes the borrowed messages and stores only prompt IDs.
The adapter reuses `ifn_infer_request_build`, the session allocator,
`ifn_nano_conversation`, the ordinary Nano executor, the shared renderer
callbacks and `ifn_stream`. It filters THINK and control IDs before
emitting content. The text ABI replaces incomplete UTF-8 at termination
and counts replacements. The strict raw stream control still rejects it.
Only greedy text is admitted. See [literal text and stop strings](#literal-text-and-stop-strings)
for later V1 support. Tools, named messages, reasoning output and
cross-request caching remain unsupported.

Run the last command under the existing idle-device guard and reservation.

```sh
make nano-chat-request-check
.build/nano-chat-request "$CHECKPOINT"
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-chat "$CHECKPOINT" "Which fruit did I choose?" \
    --typed --effort low --system "Reply with one lowercase word only." \
    --turn "I choose mango. Remember it." "Understood."
```

The weight-free check at 3500310 rejects unsupported sampling and roles,
short strides, oversize message headers and missing vocabulary. The
pinned-vocabulary run adds allocation fault injection, context overflow,
callback stop, cancellation, invalid actions, sibling reuse, malformed
controls, UTF-8 splits and output limits inside and outside THINK. It
passed on macOS and Linux, including a Linux GCC ASan/UBSan build of the
adapter and test. Local Apple ASan stalled during runtime initialization.

At 6246c40 the CUDA 13.5 SM120a consumer compared all prepared IDs with
the raw route before running. It checked successive content events of at
most four bytes, token progress, byte totals, zero reasoning bytes, zero
replacements and EOS. On core-1 the visible answer and generated token
count matched the saved 1301a84 CPU stream byte for byte (`mango`, 58).
Both GPUs returned to 2/26 MiB without compute clients. Service state
was unchanged. Hidden IDs and logits were outside this comparison.
This is private qualification only. The precision gate stays open.

### Model-owned vocabulary and V1 requests

At df180b8 `ifn_nano_chat_model_open` admits a pinned immutable
vocabulary under the model host budget. The model owns it through
checkpoint failure or final close. Its sessions and requests borrow
the table. Closing a model with a session, or a session with a request,
must return `IFN_BUSY` without releasing storage. The raw-token opener
continues to authenticate the checkpoint without decoding the vocabulary.

At 809b617 `ifn_nano_chat_create` takes the V1 request creation signature.
The previous private input wrapper is gone. Supply an ordinary
`ifn_infer_input_v1` with chat messages and exactly one version 1
`IFN_NANO_EXT_CHAT` extension in the request configuration. Its private
`ifn_nano_chat_options_v1` payload selects low, high or max effort.
There is no implicit effort. The adapter consumes all input during
creation and clears the borrowed extension array from the saved config.
The installed provider table remains unchanged.

Use the commands in [the typed request check](#private-typed-chat-requests).
The synthetic executor admits its pinned empty JSON as a raw checkpoint
and rejects it as a chat vocabulary. With the pinned vocabulary, the
test measures its allocation through the shared budget, checks a budget
one byte short, then permits the vocabulary but leaves no room for
shard directories. Both failure paths must return no model and leave
no live allocations. The V1 tests exercise missing, duplicate, unknown,
truncated and wrong-version extensions and invalid effort. The Linux
builds passed GCC ASan and UBSan on the adapter tests. macOS passed
standalone UBSan. No model weights are needed for the scripted tests.

Guarded single-device CUDA 13.5 SM120a runs on core-1 at df180b8 and
809b617 both discarded the prompt control vocabulary before model
admission. Both rejected early model and session close and matched
the raw 6246c40 recall result (`mango`, EOS at 58). Teardown restored
2/26 MiB and no compute processes. No change to services or precision.

### Session context and storage

At ed448db, the private CPU and device session adapters accept
`ifn_infer_session_config_v1`. Both require the matching ordered
execution profile and reject an empty context or a context above the
model ceiling. Each lane allocates cache rows for the session capacity.
The original openers still select the full admitted context. No shared
lifecycle, arithmetic or checkpoint policy changed.

The typed recall check now opens a model with an 8192-token ceiling and
requests only the prompt length plus 128 positions. The guarded core-1
SM120a run rejected a device budget one byte below the history plan plus
workspace. It succeeded at that exact sum, matching `mango` and 58 tokens
again. This budget covers explicit lane allocations only. It excludes
driver overhead and does not qualify 8192-token inference.

The weight-free executor checked a three-token CPU session under a
four-token model ceiling and refused the wrong profile and both invalid
sizes. On core-1, `.build/nano-lane "$CHECKPOINT"` also checked that
reducing capacity from two to one removed 20480 bytes of CPU cache
storage. Cancellation left position zero. Greedy IDs were 1468 and 1010.
After reset the prefill omitted the first readout and the second logit
vector matched all 262144 original FP32 values byte for byte.

### Private V1 provider

At 488222c, `ifn_nano_get_api` supplies a static V1 table for qualification
executables only. It reports `artalis.inkleberry.nano.qualification`.
The installed getter, library source groups, server and deployment
configuration are unchanged. Keep one execution owner and one model
per process. The host enforces device exclusivity outside this table.
There is no global device reservation or background worker.

| Operation | Owner | Contract and checks |
| --- | --- | --- |
| Negotiate and select defaults | `src/infer/nemochonk/provider.c` | 64-bit V1, reject incompatible major or newer minor, no optional API tables. Use an explicit chat effort |
| Create and plan | `src/infer/nemochonk/model.c` and `src/model/nemochonk/checkpoint.c` | Host-resident model, empty device ID, `nano-native-001e8a39`, local `nemochonk-safetensors`. The four resident mappings total 63290582542 bytes. Planning opens no files and marks the host total unknown |
| Load and inspect | Same model and checkpoint owners | Activate features after vocabulary and checkpoint admission. Expose the pinned tokenizer digest and `tekken-v15-plain`. An invalid source record leaves the created model retryable. An actual load failure leaves a failed handle to close |
| Attach | `src/infer/cpu/nemochonk/cpu_provider.c` or `src/infer/nemochonk/device_provider.c` | Link one adapter per image. The CPU profile is `nano-cpu-ordered-v1`. The ordinary device profile is `nano-device-ordered-v1`. The [carry and weight image](#private-carry-and-weight-sessions) has a separate profile. The device session requires one private V1 `IFN_NANO_EXT_DEVICE` binding. The session copies the backend callbacks and borrows their context, active scope and stream through successful close |
| Plan and prepare | `src/infer/nemochonk/session.c` with the selected executor | One session per V1 model. Report history plus workspace for the device and mark vendor storage unknown. The CPU host total is unknown. Refuse requests before prepare and reject repeated prepare. Allocation failure requires close. A GPU error during prepare poisons the session |
| Run and retire | `src/infer/nemochonk/chat_request.c`, `request.c` and shared inference lifecycle | Raw-token or typed plain chat, deterministic greedy generation, progress, cancellation and reset. No cross-request prefix reuse. The earlier direct executor controls still prepare lazily |

Every load authenticates the seven pinned files. The existing public
artifact-manifest extension expects one main weight digest. This sharded
profile does not advertise that extension, set `fingerprint_verified` or
publish a substitute fingerprint. The model plan excludes temporary
metadata maps and reports zero model-owned device bytes. Explicit device
storage belongs to the session. These numbers do not estimate total GPU
memory consumption.

Run the first two checks without weights. The third uses the full pinned
checkpoint on an authorized Linux host. The last requires the standard
exclusive reservation, approved idle UUID and guard.

```sh
make nano-model-check nano-provider-check
.build/nano-chat --api-check
CUDA_VISIBLE_DEVICES="" .build/nano-chat --model-check "$CHECKPOINT"
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-chat "$CHECKPOINT" "Which fruit did I choose?" \
    --typed --effort low --system "Reply with one lowercase word only." \
    --turn "I choose mango. Remember it." "Understood."
```

At 4f5f799 and 928957b the CPU model check and guarded SM120a recall
both passed on core-1. The second revision exercised explicit preparation,
including a deliberately insufficient CPU host budget and reuse after
closing the failed session. Both RTX runs matched the earlier raw recall
control on visible bytes and EOS count.

At 488222c both images entered through the private V1 table. On core-1
the CPU and CUDA 13.5 SM120a controls cancelled a raw request before
prefill and then produced 1468 from BOS. The same prepared RTX session
subsequently processed the typed recall conversation, with all prompt
tokens reported as processed, visible `mango` and EOS after 58 generated
tokens. The last two output lines matched the saved 6246c40 raw control
byte for byte. The device check refused a missing binding and a budget
one byte short. Both GPUs returned to 2/26 MiB without compute clients,
inference inactive and metrics active. No service changes.

Linux GCC ASan/UBSan and macOS UBSan passed the weight-free API and model
checks and the scripted pinned-vocabulary tests. The full checkpoint
runs used ordinary builds. Linux host and installed-consumer checks,
Small preflight and admission, GCC and Clang protocols, recovery and 66
HTTP cases passed. No new Mini or Small performance measurement was
made. These checks do not resolve the [precision investigation](nano-precision.md)
or qualify general chat quality, deployment or speed.

### Private carry and weight sessions

At 5e7c89b the separate `nano-weight-chat` and `nano-weight-executor`
targets exercise the [carry and weight diagnostic](nano-precision.md#selected-weight-normalization-on-the-conversation)
through the same private session interfaces. The arithmetic is fixed at
link time. The V1 default and direct session identify this image as
`nano-device-carry-weight-v1`. Each device image rejects the other
profile. The session header rejects a build with only one of the two
control defines. The ordinary executable continues to link the original
ordered kernels and retain FP32 recurrent state.

Run the following on an isolated Linux host under the exclusive GPU
reservation with the approved idle UUID. The test reads the pinned
checkpoint on each invocation.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 \
    .build/nano-weight-chat .build/nano-weight-executor \
    .build/nano-device-chat .build/nano-device-executor
export INKLEBERRY_TEST_TIMEOUT_SECONDS=900
for image in weight device; do
    python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
        ".build/nano-$image-executor" "$CHECKPOINT" || exit 1
    for mode in --typed --stream; do
        python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
            ".build/nano-$image-chat" "$CHECKPOINT" "Which fruit did I choose?" \
            "$mode" --effort low --system "Reply with one lowercase word only." \
            --turn "I choose mango. Remember it." "Understood." || exit 1
    done
done
```

On core-1 SM120a both executors passed cancellation, callback stop,
repeat, exclusive admission and cleanup retry after an injected release
failure. Both V1 sessions rejected a missing binding and a budget one
byte short. Each then prepared with the exact planned budget, cancelled
before prefill, predicted 1468 from BOS, processed the five-position
fixture as prefill and answered the recall prompt. The fifth ID tests
reproduction of each image's own lane. It cannot settle official parity.

| Private image | Planned device bytes | Fifth ID | Visible answer | Generated through EOS |
|---|---:|---:|---|---:|
| Ordered | 321740944 | 3980 | mango | 58 |
| Carry and weight | 422404240 | 1096 | mango | 26 |

Fresh raw-token sessions with incremental rendering reproduced the
typed visible bytes and EOS counts within each image. These checks do
not compare hidden token sequences. Both GPUs were clear at teardown.
Inference remained inactive and metrics active.

The difference of 100663296 bytes is exactly two banks of 32 GDP
states with 24 × 64 × 128 additional binary64 values each. Vendor
storage is excluded. These controls do not establish throughput or
general chat accuracy.

### Repeated exact answers

At c921a73 the private chat consumer accepts up to 16 independent
requests in a single typed session. Each `--next` replaces only the
last user message. Encode all rows before admission and size the
session for the longest row plus 128 generated tokens. Close each
request before creating the next. The host-only invocation below
checks framing without opening model weights. At 59ef7ec the encoder
comparison also includes the system and assistant history from
`test/nano_encode.c`.

```sh
make nano-provider-check
python3 -B test/nano_quality.py --prompts .build/nano-chat "$CHECKPOINT"
# Optional independent environment with mistral-common 2.0.0rc1
python3 -B test/nano_quality.py --reference "$CHECKPOINT"
```

Mistral Common wheel SHA-256
`84121c13c9458ab14a269df717583ebf7da3266c8409d0154efb6aaf2d89e634`
and the pinned Tekken file produced the recorded digest over compact
JSON arrays of IDs. Both macOS and Linux matched all 873 IDs across
27 encodings at low, high and max effort. The host rejected incomplete
and excess rows and an oversized combined prompt without emitting
partial IDs. The independent Python dependencies are optional.

For GPU checks build the two private images above. Hold the exclusive
reservation and export the approved idle UUID. The runner invokes
`tools/run_cuda_smoke.py` for each process.

```sh
export INKLEBERRY_TEST_TIMEOUT_SECONDS=3600
for image in device weight; do
    python3 -B test/nano_quality.py --run "$CUDA_RUNTIME_PATH" \
        ".build/nano-$image-chat" "$CHECKPOINT"
done
```

Use low effort, greedy decoding and the predeclared UTF-8 bytes with
no trimming. Require EOS and consistent V1 accounting. Repeat the
first prompt after a different value for the same key and require
identical visible bytes and generated token count. This does not
test equality of hidden sequences.

On core-1 SM120a with the pinned checkpoint, CUDA 13.5 and c921a73,
each image passed eight requests in one session. Planned device bytes
were 321597584 ordered and 422260880 carry and weight. Counts include
EOS. The 59ef7ec addition changes only the host framing check.

| Task | Exact visible answer | Ordered tokens | Carry and weight tokens |
|---|---|---:|---:|
| Record lookup | `cedar` | 31 | 31 |
| Addition | `43` | 21 | 18 |
| Python slice | `tra` | 51 | 49 |
| UTF-8 copy | `café` | 30 | 30 |
| Literal instruction markers | `violet` | 24 | 24 |
| Largest number | `211` | 19 | 19 |
| Changed record | `maple` | 31 | 32 |
| Repeat first lookup | `cedar` | 31 | 31 |

No compute processes remained. Inference stayed inactive and metrics
active. This small set exercises seven distinct prompts. Visible answer
agreement leaves the [numerical discrepancies](nano-precision.md) open.
Neither image has general quality, performance or production approval.

### Literal text and stop strings

The private V1 provider accepts greedy `IFN_INPUT_RAW_TEXT` with
`IFN_OUTPUT_TEXT` at f441f68. Supply 1 to 65536 valid UTF-8 bytes
in `input.text` and leave messages, token fields and chat extensions
empty. This uses `ifn_nano_encode` directly without BOS, special-token
recognition, effort settings or chat delimiters. Text output follows
the same visible-reply and UTF-8 policy as typed chat. Explicit ID
input retains the separate raw-token or discard contract.

At 83b2f82 the private chat provider advertises eight stops of at most
64 bytes each. Both text input modes now accept this V1 array. The
request adapter reads strided spans with `memcpy` and the existing
`ifn_stream` validates and copies their bytes. Only visible content
reaches this matcher. The executor stops at the token completing a
match, excludes matched bytes from events and reports
`IFN_FINISH_STOP_STRING_V1`. An earlier pending prefix can delay the
decision until more input or finalization. Callback stop, cancellation
and error remain distinct. Raw token output rejects string stops.

```sh
make nano-chat-request-check nano-provider-check
.build/nano-chat-request "$CHECKPOINT"
```

With the pinned vocabulary, test unaligned and padded stop arrays,
the eight-entry and 64-byte limits, malformed spans, invalid UTF-8,
split code points, hidden text, competing prefixes, cancellation and
caller buffers overwritten after creation. Literal `[INST]` must
produce ordinary IDs 1091, 213975, 1093. Test the exact three-ID
budget and one fewer slot, allocation failures and malformed inputs.
The scripted checks passed with GCC ASan and UBSan on Linux and
UBSan on macOS. Without a checkpoint the Make targets cover only the
weight-free subset.

For the native control, build the private chat images as above. Hold
the idle-device reservation and export the approved GPU UUID. The
test-only `--first-stop` applies only to the first request.

```sh
prompt="Read the record 'key=cedar; id=17'. Return only the value of key."
export INKLEBERRY_TEST_TIMEOUT_SECONDS=1800
for image in device weight; do
    python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
        ".build/nano-$image-chat" "$CHECKPOINT" "$prompt" --typed \
        --effort low --first-stop dar --next "$prompt" || exit 1
done
```

At 83b2f82 on core-1 SM120a, CUDA 13.5, both images produced `ce`
through stop at token 30. Both repeated the request without the stop
and returned `cedar` through EOS at token 31. At f441f68 the test also
compares one literal completion for `The capital of France is` with
direct token input 2599, 9056, 1398, 10188, 1460. Mistral Common
2.0.0rc1 produced both literal fixtures with BOS and EOS disabled.
The request must retain the IDs after the original bytes are erased,
emit exactly the decoded prediction and report the output limit.

At f441f68 the Linux CPU and both guarded CUDA 13.5 SM120a profiles
on core-1 predicted ID 13125 from both forms. The six returned bytes
matched Mistral Common decoding (` Paris`, including the leading
space). Each session then produced `ce` at token 30 with the stop and
`cedar` at token 31 without it. To repeat on CPU use the same arguments
with `.build/nano-chat` directly. Both GPU reservations ended with no
compute processes and unchanged inference and metrics services. These
are single-prompt API controls. They do not establish numerical parity
across profiles, general completion quality or performance.

A separate guarded run at f441f68 repeated the eight low-effort
[exact answers](#repeated-exact-answers) on each RTX image. All 16
visible replies and generated-token counts matched their respective
c921a73 control records byte for byte. Ordered counts were 31, 21,
51, 30, 24, 19, 31, 31. Carry-weight counts were 31, 18, 49, 30, 24,
19, 32, 31. The fifth-token probe still gave 3980 versus 1096. This
run predates the Unicode table change.

At 6fc042f the pinned table had identical SHA-256 on macOS and Linux
(`e1fba773303ac92156f0a79656d0c4b91e4290e2c6684caab26413a5cf0c6d51`
for the generated include). Linux retained the 873 prompt IDs and both
guarded SM120a images matched all eight respective baseline records
above. The [literal completion differential](nano-precision.md#literal-completion-differential)
checks the full decoder on those five literal input IDs and records
the remaining numerical failures.

### Full-lane sparse cutoff

At ff07ccd the private `nano-boundary-check` target uses the ordinary
ordered device lane and the pinned Nano checkpoint. Hold the exclusive
reservation and set the approved idle GPU UUID as for the other native
controls. Build first, then run through the guard.

```sh
make CUDA_ARCH=120a .build/nano-boundary
INKLEBERRY_TEST_TIMEOUT_SECONDS=3600 make CUDA_ARCH=120a \
    NANO_CHECKPOINT="$CHECKPOINT" nano-boundary-check
```

The synthetic prompt starts with BOS (1), followed at zero-based positions
1 through 2046 by `1000 + (position * 7919) % 261144`. All 40 blocks run at
every position. The last prompt readout and three greedy steps exercise
visible lengths 2047, 2048, 2049 and 2050. Early EOS fails this fixture.
A further step must return `IFN_LIMIT` without advancing, then reset must
restore position zero.

For every sparse mixer the observer saves each projected index, key and
value before the next block reuses scratch. At each of the four lengths it
checks the entire visible cache byte for byte against those saved rows.
The scalar reference uses the saved rows and device queries and coefficients.
The checked device operator runs again in separate scratch to expose the
unrounded output. Require the exact ordered top min(length, 2048) in both
device evaluations against the scalar reference, maximum absolute raw
error at most 5e-5 as in `test/nano_sparse_cuda.cu`, and exact BF16 rounding
of the replay to the connected result. This checks cache placement,
selection and attention given the projected inputs. It cannot independently
establish projection fidelity, long-context language quality or agreement
with the official packed decoder.

Guarded core-1 results at ff07ccd on one RTX PRO 6000 Blackwell Max-Q
(SM120a, CUDA 13.5.37, driver 620.70.10) follow. Each row covers eight
mixers and 32768 output values. Mean absolute errors are averages of
the eight logged means.

| Visible | Input ID | Greedy ID | Max absolute error | Mean absolute error |
|---:|---:|---:|---:|---:|
| 2047 | 12346 | 1095 | 2.38419e-7 | 6.51426e-11 |
| 2048 | 1095 | 12343 | 1.78814e-7 | 7.95559e-11 |
| 2049 | 12343 | 20021 | 1.19209e-7 | 5.05471e-11 |
| 2050 | 20021 | 1095 | 2.38419e-7 | 5.38041e-11 |

All 82000 block visits completed. All 32 cache comparisons passed.
All 65528 ordered ranks agreed and all 131072 connected BF16 outputs
matched rounded device replay. Capacity rejection and reset passed.
Device workspace was 254931088 bytes, history 105291776 bytes and
test-only replay storage 188484 device bytes. The private guard log
SHA-256 was `7c794699574c277f65bdbad5ffbc95f6dc2cc72eba581036a216d73e6c36eac9`.
Neither GPU had compute clients after teardown. Inference remained
inactive and metrics active. The observer copies rows and synchronizes
throughout prefill, so this run supplies no performance baseline.

### Teacher-forced conversation control

The private `--turns` capture uses the 26-token low-effort fixture
checked in `test/nano_encode.c`. It includes a literal marker in user
content and a completed assistant turn. EOS at position 22 is prompt
history. Both lanes must consume the remaining three tokens. This
fixture complements the original two- and five-position tests.

Build `.build/nano-capture`, `.build/nano-encode` and
`.build/nano-device-lane` in the isolated Linux checkout. Use a fresh
private output directory. Reserve the device and apply the same UUID,
idleness and teardown checks as for the five-position comparison.

```sh
umask 077
.build/nano-encode "$CHECKPOINT"
.build/nano-capture "$CHECKPOINT" --turns >cpu.bin
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-lane "$CHECKPOINT" device.bin --turns
python3 -B test/nano_compare_device.py "$CHECKPOINT/params.json" \
    cpu.bin device.bin --turns >compare.log
python3 -B test/nano_trace_summary.py compare.log --turns
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test/nano_connected.py \
    unused "$CHECKPOINT" --trace device.bin --turns --device-diagnostic --free-running
```

The device test cancels at position 23 after all 40 blocks and eight
staged attention rows, before commit. Retry starts from the same
prefix. After reset the second pass omits most vocabulary projections
and compares full logits at settings end, assistant EOS, the retried
position and the final token (15, 22, 23 and 25). Each capture is
956832864 bytes. File-backed comparisons read successive fields.
The local synthetic control injects a state error at position 23 and
a logit rank change at 25. This verifies detection through the final
field. The [real comparison](nano-precision.md#cpu-versus-rtx-on-the-conversation)
failed the original strict gate. A separate decay control passed against
ordered RTX. The independent mixed reference still differs.

For the mixed decoder comparison, repeat the serial mixer and router
capture in [the precision investigation](nano-precision.md) with
`--turns` on both `nano_nemo_text.py` and `nano_nemo_compare.py`.
Use a fresh reference directory and retain `--router-detail` on both.
Check 1,040 blocks, 728 routed groups and 26 vocabulary rows. Keep
the unrestricted higher precision replay separate from the diagnostic
replay above. Omit both `--device-diagnostic` and `--free-running`
for the higher precision check.

The optional CPU checks use the same SHA-256 pinned NeMo Automodel
GDP source as the five-position comparison. The first command uses
only a synthetic fixture. The second requires a private capture.

```sh
make .build/nano-mixer
OMP_NUM_THREADS=1 python3 -B test/nano_mixer.py .build/nano-mixer --nemo-gdp "$GDP"
python3 -B test/nano_nemo_gdp.py "$CHECKPOINT" "$GDP" device.bin --turns
```

Local PyTorch 2.12.1 CPU results with 26 uninterrupted synthetic
steps and 24 heads gave exact agreement between the C mixer and
NeMo on 1,248 active FP32 state values. The scalar oracle gave max
absolute error 6.012e-8 and mean 1.365e-8 against the same C values
(limit 2e-6). Projection, convolved query, gated and final BF16 samples
matched exactly. The C check also requires all inactive state lanes
to remain zero. PyTorch computes the causal convolutions separately.
NeMo evaluates the whole sequence and restores state across chunks
of 1, 3, 4, 5 and 16 tokens. Outputs and boundary states matched
token stepping exactly, including partial tails. Separate dense random
5- and 26-step controls also passed these chunk checks. The real-trace
GDP comparison takes convolved activations from the capture, so it
cannot independently qualify the convolution. It reports all layers
and fails on any out-of-bound state or changed gated sample.

## Ordinary performance baseline

P0 measures batch-one greedy text through the private V1 interface.
Treat 30, 60 and 90 tokens/s as GB10 targets for ordinary execution.
Track speculative 120, 144 and 160 separately. There is no matched
spark.cu speed result. At the audited revision, README lines 104–124
load the EAGLE-3 draft for both 131.1 and 144.1 tokens/s recipes.
Turbo also supplies QTIP/EoRA expert weights. Neither published rate
establishes ordinary throughput or a hardware limit.

Freeze the ordered arithmetic image as control. Keep the existing
independent bounds and failed comparisons in [the numerical record](nano-precision.md).
For a storage-only candidate require identical full trace bytes on
the five-token eviction and literal probes, all 26 conversation steps,
and the same token digests and termination on every benchmark request.
Reject changed ranks, routed IDs, sparse selections, state or logits.
Require successful cancellation, retry, reset and capacity checks.
This qualifies equivalence to the control only. Keep the independent
reference failures open and preserve the original binary as fallback.

Run each image under the approved UUID, idle guard and exclusive lock
through teardown. Verify the checkpoint, build, driver, device, memory,
power policy and absence of competing activity. Use fresh private files.
Set the guard timeout to cover load and all seven requests.
The benchmark uses the 35 Mistral Common IDs of the low-effort field
case in `test/nano_quality.py`, expects visible `cedar` and EOS, and
hashes the entire raw sequence including reasoning. No prefix reuse,
speculation or traffic counters in the ordinary timing pass.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 .build/nano-benchmark
export INKLEBERRY_TEST_GUARD_STDERR=1 INKLEBERRY_TEST_TIMEOUT_SECONDS=1800
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-benchmark "$ROOT" >ordinary.jsonl
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-benchmark "$ROOT" --traffic >traffic.jsonl
python3 -B test/nano_performance.py .
```

Record model load including validation separately from preparation.
First request means a new process and session, with file cache state
uncontrolled. Warm median uses the next six requests. TTFT starts at
request creation and ends at the first raw token, including prefill
and first selection. It cannot isolate prefill kernel throughput.
Decode uses 30 intervals for 31 events including EOS. Pool warm
intervals for nearest-rank p50, p95 and p99. Elapsed includes close.
The separate backend wrapper counts requested H2D, D2H and D2D bytes,
copy calls and explicit synchronizations through first token and
between first and last. These are API payloads, not measured bus bytes.
The provider plan excludes CUDA context and driver memory.

### First residency experiment contract

The initial hypothesis is repeated upload of the unchanged vocabulary
matrix. In `src/engine/nemochonk/device_lane.c` each readout copies 32
tiles of 8192 × 3072 BF16 values (1,610,612,736 bytes). On discrete
GPUs divide measured H2D throughput by the full payload per decode
step for a transfer ceiling. Shared memory on GB10 needs a separate
measurement. The same bytes must still be read by the projection.

Mini binds unembed once in `src/engine/engine_bind.c` and dispatches
a specialized head in `engine_forward_phases.h`. Small supplies its
own softcapped head through `experimental/small/host/text.c`.
The audited spark.cu `src/model.cu` binds output.weight at line 3449
and reuses it at 5795. Reuse the residency idea independently. Keep
the existing checked BF16 projection, full FP32 logits, session budget,
stream ownership and cleanup. No copied source or new dependency.

Run control, candidate, control. Require faster median warm decode
than both controls and no more than 3% slower median warm TTFT or
total time against either. Report preparation cost and device budget
separately. No promotion without the numerical, context, stability
and independent hardware gates. Record regressions as well as wins.

### RTX ordered baseline and output residency

On one idle RTX PRO 6000 Blackwell Max-Q (300 W, PCIe 5 ×16,
620.70.10, CUDA 13.5, SM120a), the ordinary 35-input, 31-output
fixture gave the following results. Controls used 4456c1b and the
resident image used af70a8a. Each process verified the checkpoint
with a warm filesystem cache. Times include no profiler or counters.

| Ordered image | Load / prepare s | Cold decode tok/s | Warm median tok/s | Median TTFT / total s | Warm interval p50 / p95 / p99 ms |
| --- | --- | --- | --- | --- | --- |
| Stream before | 154.22 / 0.267 | 1.2935 | 1.2951 | 24.640 / 47.806 | 772 / 774 / 774 |
| Resident output | 154.34 / 0.322 | 1.3926 | 1.3905 | 24.774 / 46.367 | 720 / 725 / 726 |
| Stream after | 154.46 / 0.265 | 1.2955 | 1.2955 | 24.633 / 47.791 | 772 / 774 / 774 |

The output image passed both timing comparisons (+7.37% and +7.34%
decode, TTFT regressed 0.54% and 0.57%). Per-token H2D fell from
9,475,668,414 to 7,865,055,678 bytes and copies from 2,589 to 2,557.
The 151 explicit syncs, D2H and D2D stayed fixed. The CUDA adapter
also waits on H2D to release borrowed host spans. Planned device bytes
rose from 320,266,384 to 1,930,879,120. Two-second device samples
peaked at 868 and 2,404 MiB respectively, including driver overhead.
All 21 requests and both separate traffic probes returned token digest
`9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c`.
Five, literal and turns traces matched the ordered control byte for
byte across 36 positions and 1,440 blocks. This preserves the existing
fifth-token disagreement with other arithmetic profiles.

Nsight Systems 2026.5.2 on a separate resident traffic run measured
512.84 GB H2D in 17.33 s including setup, about 29.6 GB/s. At this
rate the remaining transfers alone cap decode near 3.76 tok/s.
Of 26.31 GPU kernel seconds, MX projections took 19.68, including
13.20 in MXFP4 down and 2.02 in up projections. BF16 took 4.04.
Host API durations overlap GPU work. Kernel launches took 0.44 s
of API time, so graph capture has lower priority than moving weights
once and increasing projection parallelism.

### Ordered projection and GDP trials

Keep the same traces, digest and two-sided timing gates above for
each successive image. Compare `nano-warp-benchmark` against
`nano-resident-benchmark` with unchanged storage and traffic. Use
`nano-warp-cuda` to check partial grids and checkpoint rows against
the independent CPU oracle. The warp-row assignment draws on André
Ginja's MIT spark.cu at 8f84f48, src/kernels_mxfp4.cuh line 732.
The implementation is original and broadcasts rounded products in
column order to preserve each FP32 addition. Mini's specialized GEMV
and Small's NVFP4 scale layout cannot be substituted for E2M1 with
E8M0 groups of 32. The upstream 131 and 144 tok/s presets both use
an external EAGLE-3 draft and do not establish ordinary throughput.

For the next independent trial, retain the 32 admitted GDP matrix
sets in place of the single staging slot. Expect 31 extra slots
(3,821,469,696 bytes) and exactly 224 fewer transfers totaling
3,944,742,912 bytes for each input or decode step. Keep coefficients,
recurrent state and every projection unchanged. Reject any other
counter delta. Evaluate against the immediately preceding image.

### Matched RTX trials and direct kernel reuse

The same RTX and ordinary fixture ran in order A, B, C, B, A.
A used the af70a8a output image, B the c4a4b33 warp image and C
the d9d1538 GDP image. One cold and six warm requests per process.
The timing probes ran without instrumentation. The later CPU-only
build overlapped the return control's checkpoint load. Avoid inferring
cold-load performance. Use `test/nano_performance.py A --warp B`
and `test/nano_performance.py B --bank C` with the return controls
as post.jsonl. B and C have separate metered runs. A uses the earlier
metered run of the identical binary.

| Image | Prepare s | Warm median tok/s | TTFT / total s | Warm interval p50 / p95 / p99 ms |
| --- | --- | --- | --- | --- |
| A | 0.324 | 1.3971 | 24.637 / 46.116 | 716 / 718 / 719 |
| B | 0.317 | 1.9861 | 17.242 / 32.339 | 504 / 509 / 511 |
| C | 0.478 | 2.8541 | 11.852 / 22.363 | 350 / 352 / 353 |
| B | 0.331 | 1.9890 | 17.187 / 32.270 | 503 / 505 / 505 |
| A | 0.319 | 1.3979 | 24.625 / 46.083 | 715 / 717 / 718 |

Both changes passed the declared controls, traffic and digest gates.
B matched the CPU MXFP4 outputs bitwise on both 257-row checkpoint
matrices. B and C matched the ordered five, literal and turns files
byte for byte and passed cancellation, retry, reset and context checks.
C used 5,752,348,816 planned bytes and 6,048 MiB sampled on device.
H2D remains **3,920,312,766 bytes per decode step**, about 7.55 tok/s
at the previously measured transfer rate even with all compute hidden.

The separate `nano-subgroup-*` experiment at 509be3f uses the actual
MIT kernel in [cuda/spark_mxfp4.cuh](../../cuda/spark_mxfp4.cuh).
Source ranges at the pinned revision are 27–37, 150–160, 559–569,
603–612, 633–676 and 731–782 of src/kernels_mxfp4.cuh. The existing
adapter checks 16-byte vector alignment and int narrowing. Keep the
separate capped activation. The port uses active masks for tail rows
and propagates invalid scales and decoded overflow. Its block FMAs,
delayed scaling and XOR reduction change the arithmetic contract.
The 8- and 32-lane versions used 37 registers per thread on SM120a
and cross-compiled SM121a with zero spills. No GB10 run.

Require bitwise replay against independent CPU FMA subtotals and
halving sums in `nano-subgroup-cuda`. Also compare these fixture
rows to FP64 with the standard forward error factor d·u/(1−d·u)
times the absolute product sum, plus a subnormal allowance per group.
Here u is 2⁻²⁴ and d counts 32 dot operations, the maximum lane group
count and the reduction depth. Check connected traces separately.
Any changed decisions remain disqualifying for ordered equivalence.

On core-1 both real 257-row projections matched the independent subgroup
replay bit for bit. FP64 maximum absolute errors were 8.23e-8 (W1)
and 1.53e-7 (W2). Differences from the sequential FP32 dots reached
3.58e-7 and 1.91e-6. The synthetic 8×64 case also passed.

The subgroup image **failed ordered equivalence**. For each fixed
sequence the first recorded difference was individual expert output
at position zero, sublayer 5. Membership and ordered changes count
routed groups. Sparse changes count differing ordered index lists.
KL uses the ordered profile as the left distribution.

| Trace | Membership / ordered changes | Sparse changes | Greedy agreement | Peak KL | Minimum top-10 overlap |
| --- | --- | --- | --- | --- | --- |
| Five | 61 / 95 of 140 | 2 | 4/5 | 0.088868 | 7 |
| Literal | 33 / 90 of 140 | 4 | 5/5 | 0.007524 | 9 |
| Turns | 102 / 286 of 728 | 73 | 25/26 | 0.191951 | 8 |

Five ended at 1096 vs 3980, KL 0.035118. Cancellation, retry, reset
and prefill/decode checks passed within the profile. Keep the port
experimental. The CPU replay verifies arithmetic, not model parity.

### Feed projection residency contract

Apply spark.cu's load-time packing strategy (src/model.cu:1894)
through Inkleberry's own checked MXFP8 conversion. Compare against C
with no arithmetic changes. The four dense and 28 shared feeds have
1,006,632,960 weights across 64 matrices. Retaining one E4M3 byte
per weight and an E8M0 byte per 32 costs 1,038,090,240 device bytes.
For each step expect 2,139,095,040 fewer H2D bytes, 256 fewer D2H
bytes, 192 fewer copies, 64 fewer sync calls and unchanged D2D.
Require the same exact traces, digest and bracketed timing gates.

The direct subgroup diagnostic measured 2.9082 tok/s, 11.632 s TTFT
and 21.947 s total. Its benchmark digest matched C, despite the separate
trace failures above. No matched speed claim for that arithmetic change.

The ordered feed trial at cb1db1b on the same RTX passed the 5547068
checker. The earlier C control was reused, with the subgroup diagnostic
intervening. Warm medians were 2.8541, **3.9170**, 2.8647 tok/s.
Feed TTFT was 8.520 s and total latency 16.179 s. Inter-token p50,
p95 and p99 were 255.30, 256.98 and 257.21 ms. Load took 152.938 s,
prepare 0.573 s and planned storage was 6,790,439,056 bytes. All three
traces remained byte-identical. Traffic matched the predicted deltas.
At the observed 29.6 GB/s the 1,781,217,726 remaining H2D bytes cap
decode around 16.6 tok/s even if computation is fully hidden.

### Routed residency contract

Keep the same ordered arithmetic and qualification gates. Bind all
512 expert pairs in each of 28 routed blocks through the admitted
checkpoint directory at preparation time. Keep gate, bias, shortcut
projections and gain with each block. This costs 48,268,150,784
additional device bytes if retaining staging for the control. Expect
1,288,275,968 fewer H2D bytes and 1,260 fewer copies for every input
and decode step. Keep all other counters unchanged. Retain all ten
experts and their order. Use the same memory plan and release path.

### Full text weight residency contract

For the next image remove the last 492,941,758 H2D bytes per step
(including the vocabulary readout). Keep all eight attention projection
sets packed with the checked MXFP8 converter, plus indexer parameters,
GDP coefficients, connection vectors and embeddings. Omit the final
readout for intermediate prefill positions as before. Require **zero**
backend H2D bytes through first token and in incremental decode after
session preparation. Per step remove 40 status readbacks and waits
from packing. D2D must remain unchanged. Preserve exact trace bytes
and digests, cancellation, retry, capacity and the same timing gates.

### Resident RTX results

Signed d5cb2ad and c2535e6 were built on core-1 with CUDA 13.5 for
SM120a. The same 35-input, 31-output greedy request ran on the 300 W
RTX with one cold and six warm samples per process. Each first control
was the preceding trial's measured candidate. Repeat the old binary
after the new image and run counters separately. Apply
`test/nano_performance.py FEED --routed ROUTE` and
`test/nano_performance.py ROUTE --full FULL` at 308b1d3.

| Image | Warm tok/s before / trial / after | Load / prepare s | TTFT / total s | Warm interval p50 / p95 / p99 ms |
| --- | --- | --- | --- | --- |
| Routed | 3.917 / 4.688 / 3.919 | 153.58 / 2.96 | 7.051 / 13.450 | 213.33 / 214.97 / 215.18 |
| Full | 4.688 / 5.279 / 4.691 | 152.46 / 3.05 | 6.216 / 11.898 | 189.43 / 191.11 / 191.29 |

Both passed the two-sided timing gates and digest checks. The six-run
decode sample SD was 0.0025 and 0.0027 tok/s respectively. Device plans
charged 55,058,589,840 and 56,919,554,004 bytes. Two-second samples
peaked at 53,070 and 54,846 MiB. H2D bytes per decode step fell from
1,781,217,726 to 492,941,758 and finally zero. The full image also
recorded zero H2D through the first token. This excludes preparation.
It still made 174 backend copies and 47 explicit syncs per incremental
step. Both images matched the ordered five, literal and turns files
exactly, including 1,440 blocks, and passed cancellation, retry, reset
and capacity checks. Neither resolves the independent precision failures.
These are private qualification targets, with no change to default dispatch.

### Projection launch controls

Nsight Systems on a separate full-image traffic request (including
preparation) attributed 4.638 GPU seconds to MXFP8 projections (39.3%),
4.171 to BF16 (35.3%), 1.364 to MXFP4 (11.6%) and 0.744 to routing
(6.3%). Of the MXFP8 time, 2.518 s came from 24-block grids. BF16
one-block grids accounted for 0.860 s. H2D transfers during preparation
cost 1.330 s. Host API wait durations overlap device work.

First change MXFP8 row ownership to a warp, then test BF16 separately.
Retain the independent scalar conversion and exact ordered reduction.
The corresponding spark.cu kernels_fp8.cuh:64 and :1145 use different
reductions. Keep the same full-image byte budget, transfers, FP32
addition order and all previous gates. Reject any trace divergence.

### Ordered projections and parallel router on core-1

Same RTX, workload, clock policy, full image, byte checks and two-sided
timing gates as above. Each row changes one operation. Use
`.build/nano-{mx8,bf16,parallel}-{cuda,lane,benchmark}` with the guarded
operator and trace runs first. Give `test/nano_performance.py` the prior
profile directory and the candidate directory under the matching
`--mx8`, `--bf16` or `--parallel` option. The latter directory includes
the repeat control in post.jsonl. Launches keep FP32 column order,
separate products and the existing output rounding. BF16 widths that
do not fill a warp retain scalar execution.

| Change | Before / candidate / after tok/s | Warm SD | Load / prepare s | First / total s | Interval p50 / p95 / p99 ms |
| --- | --- | --- | --- | --- | --- |
| MXFP8 warp (612cc1b) | 5.279 / 7.774 / 5.281 | 0.0044 | 153.75 / 3.07 | 4.088 / 7.947 | 128.63 / 130.28 / 130.50 |
| BF16 warp (080f567) | 7.774 / 11.659 / 7.777 | 0.0140 | 153.07 / 3.04 | 2.680 / 5.255 | 85.77 / 87.46 / 87.69 |
| Parallel router (ada1e6e) | 11.659 / 13.431 / 11.665 | 0.0070 | 154.25 / 3.04 | 2.285 / 4.518 | 74.46 / 76.11 / 76.31 |

All three passed the operator and 36-position byte comparisons,
including the BF16 scalar tail and checkpoint-width projection tests.
The warm numbers exclude the substantial checkpoint verification cost.

The next trial adapts spark.cu's
`moe_router_topk10_fast_v10_kernel` (kernels_moe_v10_fast.cuh:996–1080,
revision and MIT notice in UPSTREAM.json and cuda/spark_route.cuh).
It replaces one thread scanning 512 ranks ten times with 256 threads,
two packed keys per thread, warp maxima and a final eight-way reduction.
A zero sentinel sorts below all finite ranks. Equal ranks prefer the
lower index. Reject nonfinite inputs and keep the original ordered
sigmoid and serial normalization over unbiased scores. No upstream
split-K globals, launch dependencies or approximate exponentials enter
the adapter. The guarded router test on block 3 matched 512 CPU logits,
ten ordered IDs and all ten weights exactly. Individual and aggregate
BF16 mismatch counts were 0/7,680 and 0/768. Separate synthetic checks
cover partial warps, masked NaNs, negative ranks, ties across both halves
and invalid inputs.

Each trial passed both timing comparisons, the field token digest,
cancellation, retry, reset and capacity checks. Each peaked at 54,846 MiB
sampled, with 56,919,554,004 planned bytes and unchanged transfer and
synchronization counts. The first reporting attempt rejected the new
parallel profile's zero H2D count. The checker now requires zero for this
profile too, with negative controls in both phases. Replaying the original
records passed without changing the timing gates.

In a separate Nsight Systems traffic run the parallel router used 13.72 ms
over 1,820 launches (0.3% of kernel time), down from 744 ms for the serial
control on the full image. The combined MXFP4/MXFP8 warp kernels used
2.034 s (45.9%) and BF16 used 1.492 s (33.7%). The demangled kernel
records split MX into 1.367 s for MXFP4 (36,400 launches) and 0.667 s for
MXFP8 (6,760 launches). BF16 is now the largest single projection format.
A change to a tree
sum or FMA needs separate numerical evidence given the earlier subgroup
disagreements. These results establish agreement with the ordered control
on these fixtures only. Independent numerical acceptance, GB10, long
contexts and production qualification remain open.

### BF16 vector reduction trial

Use the parallel router image at ada1e6e as the control. BF16 occupied
33.7% of the 65-step kernel trace. Even eliminating that entire cost
would give at most 1.51× kernel speedup on this mix. The largest grid
contribution was 363 ms in 2,080 launches of 2,304 blocks. The 6- and
18-block grids together used another 197 ms.

The separate `nano-octet-*` targets adapt spark.cu
`gemv_bf16_ws_kernel` (kernels_fp8.cuh:1145–1211 and launch policy
at 1644–1657). See UPSTREAM.json and cuda/spark_bf16.cuh for the pin
and MIT notice. Load eight BF16 weights per lane and keep FP32 input
values. Use ordinary loads and one vector, without upstream cache hints.
The 32-lane FMA and XOR sum changes the accumulation sequence. Require
aligned vector spans and whole octets or use the existing fallback.

Before comparing teacher-forced traces, require bitwise agreement with
the CPU decoder, strided FP32 FMA and halving reduction, both before
and after BF16 rounding. For unrounded rows require the FP64 forward
error bound used for the subgroup trial with depth
8 × ceil(columns / 256) + 5 and a subnormal allowance per FMA and tree
addition. Include an incomplete last group, short grids, scalar tails,
and real LM head, GDP and gate weights. Any ordered trace difference
disqualifies the trial as a transparent replacement. Keep it separate
from ordered performance gates.

### Grouped ordered expert trial

Compare `nano-grouped-*` with the parallel router at ada1e6e. Its
36,400 MXFP4 launches cost 1.367 s (30.8% of kernel time, at most
1.45× kernel speedup from removing that cost). Independently adapt
the slot grid in spark.cu kernels_mxfp4.cuh:791–870. One dimension
selects a projection, the other selects rows. Keep the existing FP32
column order, capped activation, BF16 observation and ordered sum.
Avoid upstream atomics and device pointer-table ownership. Per routed
block expect two projection launches and one activation instead of 30
launches. Pass validated pointers by value. The resident image uses
the existing upload scratch for ten temporary activation vectors.
Keep the same device budget, transfer counters, ordered binary traces,
digest and two-sided timing gates. The `--grouped` comparison expects
the parallel router on both sides. Test swapped output ranges, partial
grids, bad scale spans and invalid group counts before model runs.

### BF16 reduction results on core-1

At cc69538 on SM120a, the vector kernel passed the independent FMA
replay and the FP64 bound. For 257 rows each of LM head, GDP query
and router, maximum absolute errors vs FP64 were 9.58e-8, 2.09e-7
and 2.42e-7. The respective differences from sequential FP32 reached
6.26e-7, 1.55e-6 and 1.85e-6. Both output rounding modes passed.

**Failed ordered equivalence.** Compare against ada1e6e with
`test/nano_profile_delta.py LEFT RIGHT --summary` at b3627df, adding
`--literal` or `--turns` for the corresponding trace. The KL direction
is ordered to vector. Counts refer to routed blocks with any changed
membership or ordered ID list, and sparse blocks with a changed index
list. Cancellation, retry, reset and split execution passed within the
trial. Do not promote it to the ordered profile.

| Trace | Membership / ordered changes | Sparse changes | Greedy agreement | Peak KL | Minimum top-10 overlap |
| --- | --- | --- | --- | --- | --- |
| Five | 61 / 97 of 140 | 4 | 4/5 | 0.205024 | 6 |
| Literal | 31 / 78 of 140 | 3 | 5/5 | 0.005529 | 9 |
| Turns | 161 / 417 of 728 | 109 | 25/26 | 0.076321 | 8 |

For five, position 4 changed from 3980 to 3704 (margins 0.011566
and 0.045349, KL 0.057401, eight common top-ten entries). The first
expert swap was 194 to 130 at position 0, sublayer 50. For turns the
only greedy change was at zero-based position 5.

Use `python3 -B test/nano_bf16_reduction.py ROOT LEFT RIGHT` at
e59ceda for five or literal, appending `--turns` for the conversation.
This replays the first changed GDP output from identical captured
inputs and the pinned weight row. It checks all products fit exactly
in FP32 and sums them independently with decimal inexact traps.
Five and turns share the first token. Both diverged at position 0,
sublayer 4, output row 2306. The sequential sum −2.492185116 and the
tree sum −2.492187738 straddle −2.4921875. The exact dot starts
−2.492187791 and rounds to −2.5, agreeing with the tree. Literal
diverged at position 0, sublayer 0, row 1724. The exact dot starts
0.0015220389368, below the 0.001522064209 midpoint, again agreeing
with the tree. This isolates addition order at those rows. Neither
local result establishes full-model accuracy or official parity.
All 33 CPU trace controls passed on Linux and macOS.

### Sparse operator sweep

The 65-step parallel router trace attributed 22 ms to selection and
207 ms to sparse softmax. Short prompts understate selection cost.
The serial selector repeatedly scans every visible row for each of up
to 2,048 picks (16,775,168 comparisons at 8,192). Compare it with the
MIT bitonic network adapted from spark.cu kernels_dsa.cuh:833–863.
Sort all positions against original FP32 scores, earliest first on
ties, padding last. Storing only IDs bounds shared memory at 32 KiB.
The largest grid needs 91 compare-exchange stages, each with 4,096
pairs. No shortlist, pruning or change in value summation order.

Run the separate guarded `nano-sparse-grid` and `nano-bitonic-grid`
controls in serial / candidate / serial order. Each warms once then
measures five synchronized attention calls per visible length. Include
ties, negative scores, powers of two, partial grids and the admission
limit. Require exact ordered IDs against CPU, existing 5e-5 absolute
attention bound and identical output hashes across builds. Report
short-length overhead separately. Require lower medians than both
controls at 2,047, 2,048, 2,049, 4,097 and 8,192 for a long-context
win. Confirm with the checkpoint basis via `test/nano_sparse_device.py`
and `nano-bitonic-cuda`. Operator times cannot establish decoder speed.

For the second comparison bracket `nano-head-grid` with the bitonic
operator. Keep the selector fixed. Compute the 16 softmax heads in
separate blocks, as in the existing wide control, with independent
FP32 ordered dots and exponentials per key. Accumulate the denominator
in the original rank order. Apply the same gates and checkpoint-basis
check with `nano-head-cuda`. The extra static shared storage is 2,049
floats per block. The independent switches remain qualification only.

### Grouped expert and selector evidence

On the same SM120a field workload at 4f0c707, the grouped expert
trial passed the two-sided gates. Warm medians were 13.431 / 15.882 /
13.435 tok/s (candidate SD 0.0106). First token 1.884 s, total 3.773 s,
interval p50/95/99 62.93/64.67/64.81 ms. Load 152.93 s and prepare
3.05 s excluded. Device plan 56,919,554,004 bytes, sampled peak
54,846 MiB, same transfer and synchronization counts, zero steady
H2D. All 36 trace positions matched byte for byte, including 1,440
blocks, with the same field digest, cancellation, retry, capacity and
reset results. Swapped row ranges, invalid descriptors, checkpoint
rows and partial grids passed. The separate Nsight run recorded 3,640
grouped projection launches in 653 ms vs 36,400 in 1,367 ms for
ada1e6e. Ordered BF16 accounted for 40.3% of kernel time, MXFP8
18.0%, grouped MXFP4 17.6%, RMS 9.2% and softmax 5.6%.

Isolated SM120a measurements at 318a10c, in microseconds per
synchronized attention call. Each build passed CPU ordered selection
and output checks. All output hashes matched across all three runs.

| Visible | Serial | Bitonic | Repeat serial |
| ---: | ---: | ---: | ---: |
| 1 | 22.294 | 22.334 | 22.354 |
| 31 | 228.929 | 202.129 | 228.178 |
| 32 | 234.578 | 207.366 | 234.418 |
| 33 | 240.267 | 213.967 | 240.096 |
| 65 | 509.348 | 398.939 | 510.129 |
| 257 | 3269.372 | 1496.765 | 3268.140 |
| 2047 | 124337.323 | 11616.566 | 124262.149 |
| 2048 | 124390.665 | 11623.246 | 124331.084 |
| 2049 | 124310.573 | 11689.918 | 124297.433 |
| 4097 | 237001.585 | 11885.196 | 236937.517 |
| 8192 | 462320.213 | 12203.882 | 462168.452 |

The long-length gate passed. No improvement established for length 1.
The separate checkpoint-basis run matched all ranks at 1, 2,047,
2,048 and 2,049 with maximum absolute error 2.33e-10. This does
not qualify an 8,192-token session.

Use `nano-grouped-index-*` then `nano-grouped-head-*` for connected
qualification. Their `boundary` targets use the 54 GiB full-image cap
and the existing 2,050-position gate. The original boundary target
keeps its 512 MiB cap. Use `--index` then `--head` for bracketed field
timings. Connected sparse results remain pending.

### BF16 dispatch coverage and aligned trial

The guarded grouped chat run passed 8/8 with the same visible answers
and event counts as ada1e6e. The cc69538 BF16 chat run returned
`IFN_FORMAT` at the fifth-token precheck after the literal control,
before the eight questions. The separate field benchmark matched the
complete field digest and measured 13.431 / 13.606 / 13.437 tok/s.
This is diagnostic only. It fails the ordered trace gate.

Nsight Systems recorded 2,080 vector BF16 calls (14.85 ms) and 19,972
ordered fallback calls (1,416.24 ms) in the 65-step cc69538 request.
Only the recurrent output input to the GDP output projection met the
16-byte vector requirement. In the 1,742,270,608-byte work record the
input, shortcut and normalized spans all began at offsets congruent
to 12 mod 16. Thus the original trial measures **partial dispatch**.
The standalone projection fixtures used individually aligned buffers.

The separate `nano-octet-aligned-*` layout moves the status word ahead
of the projection vectors. Static checks cover each activation offset
and the resident banks. The CPU layout probe and resident-plan ledger
passed with identical workspace bytes. Require Nsight confirmation
that all 22,052 launches use vector loads on the same field request,
plus the original trace gates. The first changed row may move earlier.
No new fifth-token expectation is authorized. GPU results pending.

### Aligned BF16 and concurrent sparse heads on core-1

Signed f041755, same pinned checkpoint, SM120a, CUDA 13.5 and 35/31
ordinary field workload as above. The aligned diagnostic dispatched
22,052 spark.cu BF16 projections in 253.25 ms with zero ordered BF16
fallbacks in the separate Nsight run. Warm median 18.645 tok/s
(SD 0.012), TTFT 1.678 s, total 3.287 s and p50/95/99 intervals
53.56/55.30/55.43 ms. The field SHA matched. This isolated trial uses
the parallel router and ungrouped experts. It fails numerical admission.

Against 4f0c707 on identical five-token inputs, greedy changed at
zero-based positions 1, 3 and 4. In 140 routing decisions, membership
changed in 93 and order or membership in 112. Seven sparse orders
changed. Peak logit KL was 0.521656. Fifth-position KL was 0.207493
with three common top-ten IDs and margins 0.011566 and 0.282493.
The ordered and vector winners were 3980 and 3704 respectively.
The first captured discrepancy precedes routing, at position 0,
sublayer 0, WV row 1805. On identical inputs the exact dot was
0.109130874312541, above the 0.109130859375 BF16 midpoint. Ordered
FP32 yielded 0.10913074016571045 and the vector tree yielded
0.10913091897964478. Rounding the exact result once agrees with the
tree (0.109375). This isolates a rounding mechanism, without proving
this one row caused the final decision. Reproduce with
`test/nano_profile_delta.py` and `test/nano_bf16_reduction.py`.
Reset, capacity, cancellation, retry and prefill/decode agreed within
the vector image.

The separate ordered sparse operator trial bracketed concurrent heads
with the bitonic control. All 11 output hashes matched, with no rank
misses. Checkpoint basis at 1/2047/2048/2049 had zero rank misses and
maximum absolute error 2.33e-10. Synchronized medians in microseconds
per call follow. Length one regressed.

| Visible | Before | Concurrent | After |
| ---: | ---: | ---: | ---: |
| 1 | 22.354 | 23.446 | 22.614 |
| 31 | 202.580 | 39.100 | 202.159 |
| 32 | 207.256 | 38.909 | 207.056 |
| 33 | 213.867 | 40.461 | 213.526 |
| 65 | 398.017 | 47.943 | 398.518 |
| 257 | 1496.374 | 112.471 | 1495.863 |
| 2047 | 11614.450 | 601.218 | 11613.798 |
| 2048 | 11619.127 | 600.567 | 11618.455 |
| 2049 | 11687.812 | 679.668 | 11685.939 |
| 4097 | 11881.297 | 877.199 | 11879.805 |
| 8192 | 12195.757 | 1227.814 | 12195.106 |

### Ordinary bandwidth model and grouped MXFP4 diagnostic

One decode step reads approximately 8.12 GB of matrix data if each
selected weight and scale is read once. Count 3,944,742,912 GDP bytes,
1,610,612,736 vocabulary, 1,038,090,240 dense/shared, 28 × 10 × 2 ×
4096 × 768 × 17/32 expert, 28 × 2048 × 3072 × 2 gate and shortcut,
226,492,416 × 33/32 attention and 8 × 132 × 3072 × 2 indexer bytes.
This ignores cache reuse, recurrent state, KV, temporary traffic,
launch and synchronization costs. Using advertised bandwidth gives
optimistic streaming estimates of 221 tok/s on
[RTX Max-Q](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/)
and 34 tok/s on [GB10](https://docs.nvidia.com/dgx/dgx-spark/hardware.html).
15.882 tok/s implies about 129 GB/s of useful matrix reads. No DRAM
counter was used. The pinned spark.cu README's 144.1 C1 median uses
a different prompt suite and v10-turbo. Its example supplies EAGLE-3
and QTIP-2b/EoRA W1, and scripts/launch.sh lines 90–92 enable four
draft steps. Do not extrapolate ordinary throughput from this figure.

For the grouped vector trial, use nano-grouped-vector-cuda, lane and
benchmark. Keep ten experts, original E8M0 scales and MXFP4 codes,
ordered BF16 and the existing capped square. Reuse the MIT-attributed
spark_mxfp4.cuh dot helper with 8 lanes for 768 columns and 32 lanes
for 4096 columns. Require CPU arithmetic replay, FP64 bounds, rejected
unaligned descriptors and byte agreement with the prior subgroup
diagnostic on the same tokens. Compare separately to ordered traces.
A field digest match alone cannot qualify this arithmetic change.

At 81dba4c the grouped vector trial on the same core-1 device passed
both projection widths against CPU subgroup replay. Peak unrounded
FP64 errors on 257 checkpoint rows were 8.234e-8 (W1) and 1.529e-7
(W2), rounded up. Both descriptor alignment faults were rejected. The
five-position trace matched the earlier subgroup SHA-256
`b7b33dfb55741483caaea754604c7cdc8c2f812ed8e789b9bfb9142ebe894564`.
Against ordered the first difference was an individual expert output
at (0, 5). Membership differed in 61/140 groups and the last prediction
was 1096 instead of 3980. Within-profile cancellation, retry, capacity,
reset and prefill/decode passed. Workspace increased 32 bytes for
alignment. Warm field median 18.383 tok/s (SD 0.0118), TTFT 1.584 s,
total 3.216 s, intervals 54.36/56.08/56.22 ms. Same digest. This is
diagnostic timing only, with no speed or fidelity promotion.

The same five inputs were also compared to the independently captured
[mixed Mistral and NeMo operators](nano-precision.md#joint-native-diagnostic-against-the-mixed-reference)
using nano_nemo_compare.py with router detail. Verified reference
logits SHA-256 c010954441e790f4b73a45c1bcfc0e3dea94dd6fd3e057d12d7cac82cf2bacee.
KL direction is native to mixed. The mixed fifth prediction was 1050.
All strict comparisons failed. This capture uses selected reference
operators and does not establish official full-model parity.

| Image | Greedy /5 | Top-ten overlap /50 | Changed groups /140 | Changed slots /1400 | Mean KL | Fifth KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered grouped | 2 | 41 | 88 | 712 | .210773 | .185627 |
| Aligned BF16 | 3 | 40 | 92 | 691 | .168686 | .121739 |
| Grouped vector MXFP4 | 2 | 41 | 89 | 739 | .205988 | .192557 |

### Connected ordered sparse and RMS controls

At f041755 the grouped-head boundary target passed the same 2,050
positions as ff07ccd. All 32 cache comparisons, 65,528 ordered ranks
and 131,072 rounded outputs agreed. Greedy IDs at lengths 2047–2050
were 1095, 12343, 20021, 1095. Peak unrounded absolute error was
2.38419e-7. The context limit and reset checks passed.

At eaebc11 the grouped-rms lane uses a warp for contiguous loads and
squares. The original FP32 sum order and scalar tail precede the same
inverse and BF16 rounding. Against the head control, require identical
traces, field digest, storage and transfer counts and both timing gates
via nano_performance.py --rms. Keep the aligned BF16 and subgroup
arithmetic changes out of this comparison.

Each row below passed the 36-position byte comparison against 4f0c707
and both timing gates, including the same field digest, device plan,
copy and synchronization counts. Same single RTX, six warm requests.
The previous candidate supplied the first control, then each new trial
was followed by a fresh run of that control. Processes verified the
checkpoint separately. The grouped control for index came from the
earlier run. Times exclude checkpoint verification and prepare.

| Revision and trial | Before / trial / after tok/s | Warm SD | Load / prepare s | First / total s | Interval p50/95/99 ms |
| --- | --- | ---: | --- | --- | --- |
| f041755 index | 15.882 / 16.031 / 15.884 | .0081 | 152.69 / 3.04 | 1.880 / 3.751 | 62.40 / 63.74 / 63.86 |
| f041755 heads | 16.031 / 17.355 / 16.025 | .0069 | 153.72 / 3.05 | 1.824 / 3.552 | 57.62 / 57.69 / 57.72 |
| eaebc11 RMS | 17.355 / 18.221 / 17.357 | .0122 | 153.51 / 3.06 | 1.729 / 3.376 | 54.89 / 55.00 / 55.05 |

### MXFP8 port and combined ordinary diagnostic

At 4b9ea52, nano-vector8-cuda and nano-grouped-vector8-{lane,benchmark}
isolate the FP32 MXFP8 GEMV adapted from the pinned spark.cu
kernels_fp8.cuh lines 46–146. The packed weight codes and activation
conversion stay unchanged. Compare each 32-value dot, group-scale FMA
and warp fold via the independent scalar replay and FP64 error bound.
The 5 × 96 and 8 × 1024 synthetic cases passed on core-1. On 257
checkpoint rows of widths 3072 and 4096 the replay agreed bitwise,
with peak FP64 errors 4.564e-8 and 7.451e-8 rounded up. Both observed
maximum absolute differences from ordered FP32 were 1.193e-7 or less.

At 537471b nano-grouped-joint-{lane,benchmark} combines the three
vector projection schedules with the ordered RMS, sparse heads,
selector and router. Keep this integration measurement separate from
the one-change comparisons. Use the same five fixed inputs, comparison
against the mixed reference, seven field requests and a separate
Nsight traffic run. Confirm dispatch for all three projections before
drawing conclusions. Neither diagnostic can pass the ordered timing
checker by profile substitution.

MXFP8 alone retained the five ordered greedy IDs while changing
membership in 89/140 groups and the order in six sparse selections.
The first captured difference was the shared branch in the first
block at position zero. Maximum ordered-to-vector KL was .438484.
Against the hash-verified mixed reference the MXFP8 trial had 2/5
greedy, 40/50 top-ten overlap, 84/140 changed sets, 694/1400 changed
slots and mean KL .137206 (fifth .139236). Within-profile cancellation,
retry, capacity and reset passed. Workspace grew by 16 bytes.
The field SHA matched at 18.363 tok/s (SD .1454), TTFT 1.572 s,
total 3.205 s and interval p50/95/99 54.51/56.42/56.78 ms.

The combined ordinary trial measured **59.924 tok/s** on the same
SM120a field workload (warm SD .0369, TTFT .513 s, total 1.014 s,
interval p50/95/99 16.69/16.72/16.89 ms, verified load 152.87 s,
prepare 3.04 s, device plan 56,919,554,052 bytes). The output digest
matched. This separate timing has no two-sided promotion claim.
No speculative execution, reduced expert counts or W1 recompression.
The SM121a image compiled and linked on x86 without running on GB10.

**Rejected for ordered equivalence.** All 200 blocks ran and within-image
reset, capacity, cancellation, retry and prefill/decode passed. Against
ordered the first difference was position zero, layer zero, GDP
projection. Expert membership changed in 90/140 groups, order or
membership in 108, and six sparse orders changed. Maximum KL .751890.
Only the fifth greedy ID changed, to 1682 (margin .455618, KL .312466
from ordered). The vector fifth top ten by ID and logit follow.

| ID | Logit |
|---:|---:|
| 1682 | 9.404964 |
| 3704 | 8.949347 |
| 1332 | 8.926449 |
| 1266 | 8.804551 |
| 1010 | 8.425836 |
| 1379 | 8.366451 |
| 1050 | 8.314469 |
| 1049 | 8.241581 |
| 2104 | 8.122459 |
| 2276 | 8.012883 |

Against the same mixed reference, 96/140 changed sets, 702/1400
changed slots, 39/50 top-ten overlap, 2/5 greedy, mean KL .355427 and
fifth KL .263931. The five-token result is insufficient to establish
task-level accuracy. Retain the ordered decoder and its gates.

Separate Nsight Systems traffic run, same field digest, no observed
scalar or ordered-warp fallback in the projection families.

| Kernel | Launches | Total ms | Kernel time |
| --- | ---: | ---: | ---: |
| Vector BF16 | 22052 | 253.48 | 26.9% |
| Ordered RMS | 8351 | 168.81 | 17.9% |
| GDP update | 2080 | 113.49 | 12.1% |
| Vector MXFP8 | 6760 | 88.31 | 9.4% |
| Dynamic FP8 | 8840 | 63.86 | 6.8% |
| Grouped MXFP4 W1 | 1820 | 47.91 | 5.1% |
| Grouped MXFP4 W2 | 1820 | 49.40 | 5.2% |

Zero host-to-device bytes after prepare. Per incremental token the
backend counted 47 synchronizations, 174 copies, 1,165,724 D2H and
1,593,344 D2D bytes. This counts explicit backend operations only.
The next numerical comparison should isolate one vector schedule at
a time under fixed inputs before any change to serving precision.

### Router replay with fixed inputs

At 9a85ca9 use the original ordered trace on the left and the combined
537471b trace on the right. Run separately for the five-token probe,
literal completion and conversation. Add `--literal` or `--turns` for
the latter two. Full reports include private per-expert scores.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B test/nano_profile_delta.py \
    "$ORDERED" "$JOINT" --root "$CHECKPOINT" --vector-router --summary
```

The CPU replay verifies both native gate projections, rankings and
normalized weights before recomputing the selection with the opposite
projection reduction. The octet replay rejects non-BF16 operands or
products that require rounding before addition. It visits each lane's
octets in column order and folds upper halves onto lower halves.
A synthetic case drops a unit term between opposite large products in
the serial sum. Its tree crosses the selection boundary. This negative
control also checks lower-ID tie handling.

| Inputs | Groups | Changed sets | Changed ordered lists | Either selection margin below 1e-4 | Greedy vs ordered | Greedy vs mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five | 140 | 90 | 108 | 14 | 4/5 | 2/5 |
| Literal | 140 | 32 | 92 | 2 | 5/5 | 5/5 |
| Conversation | 728 | 178 | 454 | 19 | 24/26 | 22/26 |

On the pinned checkpoint, all 300 membership changes had different
incoming shortcut vectors. No changed set had an exact boundary tie.
Swapping only the gate reduction on each of the 2,016 fixed inputs
changed **zero sets and zero orderings**. Peak absolute logit change
was 2.575e-5. This local test does not hold earlier routing weights fixed.

The first swap on the five-token and conversation probes occurred at
position zero, sublayer 14. Of 3072 shortcut elements, 1575 differed.
Ordered scores for experts 74 and 221 were .06988049 and .06978536.
Combined scores were .06989138 and .06990045. The ordered tenth-to-
eleventh margin was .00004824 (runner 231), combined .00000907
(runner 74). Both the BF16-only and MXFP8-only projection trials
reproduced the same swap on the five-token probe. MXFP4 alone first
changed a set at position one, sublayer 14. The evidence directs the
investigation to the incoming activations. It does not isolate a
single cause of the last prediction.

Against the same mixed captures the combined image retained Paris,
with mean KL .004463 for the literal and .044563 for the conversation.
Conversation predictions changed relative to ordered at positions
5 and 12. All three sessions passed cancellation, retry, capacity,
reset and within-profile prefill/decode checks.

### Grouped expert activation experiment

At 64cd5e5 use nano-grouped-a8-lane and nano-grouped-joint-a8-lane
for the same five inputs. Apply the earlier [expert conversions](nano-precision.md#matched-input-conversions)
to the latent and ten squared hidden rows, borrowing the unused serial
row and upload-scale scratch. Require byte equality of the first image
against the original serial A8 trace before testing the combined
projection schedules. Only this diagnostic changes expert input
conversion. Keep original expert weights, later rounding and selected
order. It does not reproduce the entire Mistral fused implementation.

On core-1 the first SSH session disconnected during checkpoint
verification. Its ordered process finished and the trace was identical,
but continuous reservation through teardown was unconfirmed. The full
guarded repeat in a fresh directory passed both idle checks, byte
comparison and teardown. Both lanes passed capacity, reset,
cancellation, retry and within-lane prefill/decode checks. The grouped
trace equalled the original serial A8 trace across all 184,004,640
bytes (SHA-256 7dd8be0129b91c403eb66a6446bc01ce3a6771d57d18df2fa67dbd3725085fea).
Workspace remained unchanged on each lane.

On the combined kernels, enabling A8 first changed individual expert
outputs at (0, 5), changed 77/140 sets, 108 ordered lists and greedy
positions 1, 3 and 4. Against the hash-verified mixed reference:

| Five-token lane | Changed sets | Changed slots | Top-ten overlap | Greedy | Mean KL | Fifth KL | Fifth ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordered A8 | 96 | 737 | 42/50 | 2/5 | .243942 | .121832 | 1682 |
| Combined A8 | 94 | 742 | 36/50 | 3/5 | .456448 | .221780 | 3704 |

The combined A8 result recovered the fourth prediction while worsening
mean KL relative to .355427 and missing the mixed fifth ID 1050. No
promotion or speed claim. In particular these comparisons do not
establish that a single conversion can match fused expert arithmetic.

### Fixed final readout and staged RMS trial

At d9f56d0 run `test/nano_bf16_reduction.py ROOT ORDERED JOINT --readout`
(add `--turns` for conversation). The CPU replay reconstructs the final
normalized input from each capture's three streams. It checks every
native logit before swapping the output projection reduction on that
same input. On core-1 all 72 × 262144 logits matched their native
schedule across five, literal and conversation. Changing only the
reduction preserved all 72 ordered top tens, maximum absolute change
3.815e-5 and maximum KL(serial || tree) 5.370e-11. At the fifth
position both reductions chose 3980 on ordered streams (margins
.011566 / .011570) and 1682 on joint streams (.455616 / .455618).
The disagreement precedes the output projection. This test cannot
establish which earlier activation is correct.

At 1259d2a compare `nano-grouped-joint-stage-{lane,benchmark}` with
the joint control. Stage up to 3072 squared inputs in shared memory
for complete 64-column tiles, preserving the serial FP32 sum. Other
widths retain the warp path. Even removing the entire 17.9% RMS
kernel share would yield only 1.22× kernel speed at fixed other costs.
Guarded SM120a, same core-1 GPU 0, pinned checkpoint and ordinary
35/31 field workload as above. All three full captures matched the
joint control byte for byte before timing. One cold and six warm
requests per process, 56,919,554,052 device bytes and identical field
digest throughout.

| Build | Warm tok/s | SD | TTFT ms | Total ms | ITL p50/p95/p99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Joint before | 59.795 | .0126 | 514.32 | 1016.04 | 16.723/16.753/16.764 | 154.66/3.05 |
| Staged | 61.853 | .0136 | 495.15 | 980.20 | 16.169/16.204/16.209 | 152.64/3.05 |
| Joint after | 59.866 | .0115 | 513.61 | 1014.73 | 16.703/16.726/16.755 | 154.71/3.04 |

The gain was 3.38% over the control mean. Both GPUs returned to
idle and service state was unchanged. This remains an opt-in trial
with the same earlier joint numerical failures. No additional
requantization, speculation or change to the ordered default.

### GDP state tile and fixed-input BF16 adjudication

At 551d426 compare `nano-grouped-joint-tile-{lane,benchmark}` with the
staged RMS trial. The 64 threads transfer contiguous state half-rows,
perform all three ordered corrections against a shared 64 × 129 float
tile, and export only the final state. One padding element separates
row owners across banks. The adapter still launches 24 blocks of 64.
SM120a cuobjdump reported 255 registers/thread for both images, static
shared bytes 3,348 → 36,372 and stack bytes 48 → 56. This tradeoff is
device-specific. Removing the earlier 12.1% GDP kernel share entirely
would give 1.14× kernel speed at fixed other costs in that profile.

Guarded core-1 GPU 0 with the same pinned checkpoint, driver, toolkit
and 35/31 ordinary workload. Both CPU replay jobs ran separately from
the GPU process during these measurements. Every trace byte matched the
combined control across the three fixtures. Field output and device
allocation remained unchanged. One cold and six warm requests per run.

| Build | Warm tok/s | SD | TTFT ms | Total ms | ITL p50/p95/p99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Staged before | 61.844 | .0160 | 494.53 | 979.70 | 16.171/16.218/16.235 | 153.04/3.89 |
| Tiled | 67.616 | .0143 | 446.28 | 889.98 | 14.785/14.839/14.863 | 153.94/3.86 |
| Staged after | 61.786 | .0230 | 494.65 | 980.21 | 16.182/16.250/16.271 | 153.06/3.86 |

The 9.38% decode gain cleared both controls. Both devices returned to
idle with services unchanged. The joint numerical failures still apply.

At 42e5003 run `test/nano_bf16_reduction.py ROOT ORDERED JOINT --projections`
for each fixture, adding `--turns` for conversation. Replay GDP Q/K/V,
GDP output and routed down/up on each captured input. Require exact
native agreement before counting differences. On disagreements only,
check each schedule against the scalar emulator and sum exact dyadic
products in Decimal with the inexact trap enabled. Round that sum
once to BF16, ties to even. No inference about common errors on rows
where both agree is possible from this test.

| Fixture | Native rows matched | Only serial correct | Only vector correct | Neither correct |
| --- | ---: | ---: | ---: | ---: |
| Five | 7,464,960 | 357 | 1,549 | 94 |
| Literal | 7,464,960 | 331 | 1,449 | 70 |
| Conversation | 38,817,792 | 1,804 | 7,876 | 408 |
| Total | 53,747,712 | 2,492 | 10,874 | 572 |

Vector reduction more frequently recovers the once-rounded value
locally. That result cannot override changed full-model decisions.
These captures lack separate GDP beta, decay and gate projections.

### Warp FP8 conversion

Use 9ba2b7a for `nano-grouped-joint-dynamic-{lane,benchmark}` against
the GDP tile control. At 9d327b1 the isolated build was linked to the
older staged control and only compiled. The new trial keeps the scale
rule, conversion and rounding code in `ordered_mx.cuh`. A full warp
now cooperates on the maximum and checks validity before and after
conversion. A single overflow must poison all values and scale 255.
No extra allocation or copies. Other images keep one thread per group.

On guarded SM120a, `nano-vector8-cuda` and `nano-dynamic-cuda` passed
including 129 groups, widths 32 and 128, tiny and near-boundary peaks,
floor, NaN and overflow. All 36 connected positions matched the joint
captures byte for byte. Same pinned 35/31 ordinary workload, 56,919,554,052
device bytes and field digest, one cold and six warm requests each.
The CPU MX replays shared the host throughout the timings. Compare
within this bracket, particularly for load and prepare time.

| Build | Warm tok/s | SD | TTFT ms | Total ms | ITL p50/p95/p99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Tiled before | 66.429 | .0347 | 450.61 | 902.14 | 15.062/15.168/15.218 | 153.67/7.99 |
| Warp conversion | 70.100 | .0398 | 422.90 | 850.91 | 14.278/14.373/14.390 | 154.50/8.09 |
| Tiled after | 66.524 | .0526 | 450.01 | 901.12 | 15.037/15.148/15.171 | 154.19/8.10 |

Decode gained 5.45% over the control mean. A separate Nsight Systems
traffic capture reproduced the field digest. Dynamic conversion took
10.04 ms in 8,840 launches (1.3% of kernel time), GDP update 29.18 ms
(3.8%). BF16 projection still took 253.41 ms in 22,052 launches (33.1%),
RMS 130.57 ms (17.1%) and vector MXFP8 88.51 ms (11.6%). The GDP decay
and beta projections alone took 17.44 ms for 4,160 launches. Both GPUs
returned to idle. The same targets also compiled for SM121a on x86 at
990dffd. No GB10 execution or promotion of the joint numerical profile.

### Joined GDP projections and fixed expert decisions

At cf4ea4b build `nano-grouped-joint-join-{lane,benchmark}`. All six
input matrices have the same 3,072 columns and share one source
vector. Check the offsets of Q/K/V, gate, decay, beta and the excluded
output matrix at compile time. The existing checked BF16 operation
writes 18,528 rows in one call. This saves five launches per GDP
block (160 per token) without new scratch or checkpoint conversion.
`nano-launch-check` runs both the original eight-call failure sweep
and the joined three-call sweep with both history banks.

SM120a core-1, same field fixture and pinned build environment. All
three captures matched the joint control. Field digest and allocation
matched across one cold and six warm samples per process. The MXFP8
CPU replay continued. The MXFP4 replay ended before the first timed
control. Times are local to this bracket.

| Build | Warm tok/s | SD | TTFT ms | Total ms | ITL p50/p95/p99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Dynamic before | 71.301 | .0223 | 419.65 | 840.42 | 14.023/14.053/14.074 | 152.26/3.24 |
| Joined | 73.399 | .0149 | 405.72 | 814.46 | 13.621/13.644/13.671 | 153.12/3.21 |
| Dynamic after | 71.286 | .0728 | 419.91 | 840.78 | 14.027/14.076/14.170 | 153.04/3.20 |

Both GPUs returned to idle. The 2.95% improvement retains the joint
trial's earlier numerical differences.

For 71369a2 run `test/nano_mx_reduction.py ROOT ORDERED JOINT --experts`
on Linux, adding `--turns` for conversation. The CPU replay used the
same per-block check with four workers. Hold the latent vector, selected
IDs, slot order and router weights fixed on each side. Decode native
E2M1 and E8M0 independently. Cross serial projection against group-32
dots with 8 lanes for W1 and 32 lanes for W2. Each schedule propagates
its own capped, rounded squared activation. Check captured individual
BF16 rows and the ordered weighted sum before reporting differences.

| Fixture | Selected expert pairs | W1 activation changes | W2 value changes | Aggregate value changes |
| --- | ---: | ---: | ---: | ---: |
| Five | 2,800 | 26 | 378 | 20 |
| Literal | 2,800 | 39 | 329 | 25 |
| Conversation | 14,560 | 219 | 2,108 | 152 |
| Total | 20,160 | 284 | 2,815 | 197 |

All native expert rows and 2,016 sums matched. Change counts are
elements across both fixed-input populations. W1 activations are
reconstructions, as the trace observes W2 and the weighted sum.
This isolates the two projections together, without feeding changes
into subsequent blocks. It does not predict full-model KL.

### Conservative arithmetic and resident request checks

At 79a9f82, `nano-grouped-rms-join-{lane,benchmark}` combines staged
RMS, tiled GDP state, warp FP8 conversion and the joined GDP launch
with the original ordered BF16, MXFP8 and grouped MXFP4 reductions.
This measures their combined effect, not individual contributions.
All three full captures matched the ordered 4f0c707 traces byte for
byte. Same guarded GPU 0, field digest, one cold and six warm samples,
56,919,554,004 device bytes and MXFP8 CPU replay on the host.

| Build | Warm tok/s | SD | TTFT ms | Total ms | ITL p50/p95/p99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Ordered before | 18.213 | .0127 | 1729.88 | 3377.01 | 54.913/55.011/55.078 | 152.50/3.21 |
| Ordered joined | 21.492 | .0065 | 1436.90 | 2832.85 | 46.531/46.570/46.585 | 153.05/3.21 |
| Ordered after | 18.222 | .0065 | 1729.16 | 3375.34 | 54.874/54.938/54.958 | 152.47/3.25 |

The 17.97% speedup preserves the conservative decisions on these
fixtures. It does not resolve parity with the external mixed profile.
An initial ae14837 build inadvertently reused the isolated 79a9f82
directory after timing, replacing its build log. The control and trial
binary hashes, all three trace hashes and timing summaries were
rechecked against the original run. No executor from the reused
build was run. Use a fresh checkout for reproduction.

At ae14837 clean-build `nano-grouped-{rms,joint}-join-executor` and
`nano-grouped-rms-join-chat`. Under the same exclusive guard both
executors rejected the four-position device budget one byte short,
admitted the exact budget, refused a second owner and passed cancellation,
callback stop, repeat and release retry. The original nonresident
executor still uses its 512 MiB limit. The ordered typed recall and
first-stop commands above reproduced literal ID 13125, fifth ID 3980,
visible mango through EOS at 58 events, ce through stop at 30 and cedar
through EOS at 31 on reuse. Both GPUs returned to idle with service
state unchanged. The earlier vector fifth-token mismatch still excludes
that trial from ordered typed qualification.

### MXFP8 fixed-input results

At b984347 run `test/nano_mx8_reduction.py ROOT ORDERED JOINT` for the
same three fixtures (add `--turns` for conversation). The command is
now `test/nano_mx_reduction.py` without `--experts`. Compare dense and
shared W1/W2 plus sparse Q/K/V/O. Use the independent E4M3 codebook
and group scales. The vector replay forms sequential 32-element dots
before scaling and folding across lanes. Reject inexact products that
would invalidate the separate multiply/add emulation of FMA. Check each
schedule against its own native trace after the observed activation or
cache conversion. Cross the two schedules on each identical input.
This does not test the indexer query projection or propagate changes.

| Fixture | Native values matched | BF16 projection differences | Observed differences |
| --- | ---: | ---: | ---: |
| Five | 3,235,840 | 286 | 229 |
| Literal | 3,235,840 | 274 | 230 |
| Conversation | 16,826,368 | 1,521 | 1,288 |
| Total | 23,298,048 | 2,081 | 1,747 |

All 6,912 projection checks passed. Cache conversion masked all
eleven K/V changes. W1 activation retained 276 of 599 differences.
W2 contributed 1,023 observed differences, Q 141 and O 307.

For the first five-token discrepancy and all maximum absolute changes,
replayed the affected W2 matrices again at 71369a2. Use the preceding
mixer's captured activation with `dynamic`, decoded `fp8` checkpoint
rows and exact binary64 products of E4M3 operands with dyadic scales.
Sum with 400-digit Decimal, trapping Inexact, then `nearest_bf16`.
The last column reports the exact sum before rounding.

| Fixed input | Position | Layer / row | Ordered | Vector | Exact sum |
| --- | ---: | --- | ---: | ---: | ---: |
| Five ordered | 0 | 1 / 580 | 22.75 | 22.625 | 22.687498391722328960895538330078125 |
| Five and conversation vector | 0 | 71 / 1297 | -73 | -73.5 | -73.25004136562347412109375 |
| Literal ordered | 3 | 71 / 2590 | -104.5 | -105 | -104.750020198523998260498046875 |

All four cases favor the vector result. The 0.5 maximum reflects a
single BF16 spacing near a rounding midpoint. These selected cases
cannot establish an error bound on other rows or end-to-end parity.

### Resident expert selection and sparse validation on SM120a

Continue the joint vector trial with the same arithmetic, original MXFP4
codes, E8M0 scales and ten selected experts. No draft model or new
compression. The ordered control and both Inkling paths are unchanged.

* At a2204a3 the checked MXFP4 adapter validates a strided bank of
  matrices and scales. The kernel resolves each slot from device IDs.
  It checks the route status before reading IDs and bounds the ID
  before computing the address. On failure it writes zero and sets
  a sticky error. The model-side adapter at 05138c1 owns checkpoint
  offsets. Initialize weights on entry in case the first route fails.
  The same token error word gates logits and history. No extra storage.
* Guarded synthetic tests covered swapped IDs, short spans, bad IDs
  and failed routing. On checkpoint samples of 257 rows at widths
  768 and 4096 the decoded projections matched the independent CPU
  schedule bitwise. Maximum absolute differences from FP64 were
  8.23347e-8 and 1.52802e-7 respectively. At c808e15 a test observer
  sets the device error on the first routed block. All 28 run, the step
  returns IFN_FORMAT, the logit sentinel survives and no history is
  published. The retry matches the original five-position capture.
* At 737ce96 and cbfa2b1 one warp merges sparse errors and invalid
  E8M0 codes before scratch reuse. The bitonic comparator orders
  padding after every causal position independently of score. A bad
  scale cannot become an address. The staged row stays uncommitted
  until token validation. The head grid tested 11 lengths from 1 to
  8192, including 2047/2048/2049. Zero index misses and zero maximum
  absolute output error against CPU. Invalid counts, scale 255,
  a sparse error and persistence of a prior error were checked separately.

Use the same guarded core-1 RTX PRO 6000 Blackwell Max-Q GPU 0,
driver 620.70.10, CUDA 13.5, CUDA_ARCH=120a and 35-input, 31-output
field request as above. Build nano-grouped-joint-join-benchmark,
then insert indexed or indexed-sparse before benchmark for each
successive trial. Use the corresponding lane and executor targets.
Time one cold and six warm requests per process. Collect --traffic
in a separate process. Use test/nano_performance.py with --indexed
or --sparse_status against the preceding build. Require identical
digest, allocation and exact transfer deltas in both phases. Each
decode rate must beat both controls with at most 3% TTFT and total
latency growth.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Join before | 73.522 | .0118 | 405.63 | 813.68 | 13.601/13.616/13.623 | 153.87/3.05 |
| Indexed | 74.942 | .0177 | 396.49 | 796.77 | 13.344/13.360/13.377 | 153.21/3.04 |
| Join after | 73.507 | .0110 | 405.55 | 813.69 | 13.604/13.620/13.629 | 154.94/3.04 |
| Indexed before | 74.998 | .0177 | 395.88 | 795.89 | 13.334/13.361/13.385 | 152.82/3.04 |
| Indexed sparse | 75.863 | .0073 | 391.13 | 786.60 | 13.181/13.209/13.227 | 152.35/3.06 |
| Indexed after | 74.983 | .0191 | 396.10 | 796.21 | 13.336/13.358/13.366 | 152.93/3.04 |

Both trials reproduced the joint vector captures byte for byte
(five, literal, turns, 36 positions and 1,440 blocks per build).
Cancellation, retry, reset, capacity and prefill/decode checks passed.
The field output digest remained
`9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c`.
This retains the vector fifth choice 1682 vs ordered 3980. The independent
mixed reference still agrees on 29/36 greedy decisions. These scheduling
changes do not resolve that numerical difference.

The two trials save roughly 0.26 and 0.15 ms per decode step. At
75.863 steps/s, the 8.12 GB streaming estimate implies about 616 GB/s
of useful matrix reads, 34% of advertised peak. This is a workload
estimate, not a measured DRAM counter or a comparison to speculative
throughput. No NVFP4 conversion was applied. A conversion of already
packed MXFP4 expert weights would change scale semantics and would
need its own quality and performance tests.

Both timing gates passed, as did executor cancellation, callback
stop, repeat and release retry. At 56,919,554,052 owned device bytes
the per-step backend counters were as follows. No H2D transfers and
1,593,344 D2D bytes throughout. Exact deltas also passed for the
35 steps through first output. The 44 removed synchronizations are
28 from routing and 16 from attention.

| Build | Copies | Syncs | D2H bytes |
| --- | ---: | ---: | ---: |
| Join | 174 | 47 | 1,165,724 |
| Indexed | 146 | 19 | 1,048,684 |
| Indexed sparse | 130 | 3 | 1,048,580 |

### Warm single-stream timeline

At cbfa2b1 run the same guarded indexed-sparse benchmark without
--traffic under Nsight Systems 2026.5.2. Pass the profiler and its
arguments to the guard as the command. Use
`nsys profile -t cuda --sample=none --cpuctxsw=none -o warm/profile`
followed by the benchmark and pinned checkpoint. Save the benchmark
JSON lines to warm/ordinary.jsonl. Export with
`nsys export --type sqlite --output warm/profile.sqlite warm/profile.nsys-rep`
and run `python3 -B test/nano_timeline.py warm` (4b27416).
Keep both files private. The profiled median was 75.820 tok/s vs
75.863 unprofiled, with the same field digest.

Use successive 1 MiB logit copy completions as boundaries. Exclude
the cold request and each reset and prefill through first output.
All 180 steps had the same schedule, one stream, 1,184 kernels,
130 copies and ten fills. The mean was 13.19065 ms, median 13.18778.
Each row below is disjoint. Groups describe operations, so attention
projections and norms are in their respective rows.

| Activity | Mean ms/step |
| --- | ---: |
| BF16 joined GDP inputs, 32 launches | 2.29731 |
| BF16 vocabulary, 32 tiles | 1.06721 |
| Remaining BF16 projections | .68038 |
| Ordered RMS, 129 launches | 2.01912 |
| Indexer LayerNorm, 16 launches | .52776 |
| MXFP4 W1 and W2, 28 launches each | 1.52979 |
| MXFP8 projections | 1.36235 |
| Residual mix and write | .68852 |
| GDP convolution and recurrence | .52655 |
| Index scores, bitonic selection, heads, values, validation | .40463 |
| Router top-k, capped activation and weighted sum | .32209 |
| Conversion, rounding, dense activation, finite checks, broadcast | .37413 |
| Copies and fills | .11940 |
| GPU gap before next correlated API entry | .84048 |
| GPU gap during that API | .01471 |
| GPU gap after API return | .41621 |

Kernel execution accounts for 11.79984 ms. The host spent 2.415 ms
in kernel launch calls, largely overlapping device work. Adding that
to elapsed time would double count. Split each gap at the correlated
API entry and return. A gap after return can include scheduling and
device dependencies. It cannot all be charged to launch cost or
assumed recoverable with graphs. Of the .84048 ms before entry,
.83720 ms precedes the first 40-byte fill of the next step. This
includes returning from the logit copy, the finite scan in
src/engine/nemochonk/device_lane.c, history completion, greedy scan
and callback in src/infer/nemochonk/request.c. Individual host
functions were not timed. The 1 MiB copy itself took .01941 ms.

Per-step matrix bytes divided by kernel time imply 1,586 GB/s for
joined GDP (32 × 18528 × 3072 × 2), 1,509 GB/s for vocabulary and
612 GB/s for experts (936 MB including scales). These estimates
assume one read per selected element. In cuda/ordered_mx.cuh adjacent
lanes read adjacent 16-byte chunks and scale bytes within a row.
W1 uses eight lanes per row and W2 uses 32. The 128-thread kernels
used 36 registers/thread. Input vectors are reread across rows.
Packed decoding, scale checks, accumulation and reduction share
each kernel. Nsight Systems cannot separate those costs. The lab
account lacks hardware counter access (RmProfilingAdminOnly=1).
Actual DRAM transactions, cache hits, achieved occupancy and stall
reasons remain open. No driver or service settings changed.

Prioritize normalization. The ordered RMS and LayerNorm have serial
dependency chains. Keep the existing reduction order as the control
and qualify any alternate tree independently. Next isolate host
selection with the same finite, tie, cancellation and callback rules.
A perfect removal of both expert projections alone would yield only
85.8 tok/s at the remaining measured cost. Reaching 100 requires
saving 3.19 ms across several operations. This is a short-context
ordinary trace, with no speculative or long-context extrapolation.

### Ordinary decode comparisons on RTX Blackwell

The next target is 185–200 ordinary tokens/s (5.41–5.00 ms per
incremental step). Report draft-assisted generation separately. Public
figures are context for engineering decisions. No third-party executable
was run here.

* [ZaoSeq](https://compute.zaoseq.com/en/articles/mistral5-nano-basalt-llamacpp/)
  reports 185.1–187.6 for Basalt 0.10.0 and 142.4–143.1 for llama.cpp
  6a72ead across three prompts with drafting disabled. One active user,
  300 W RTX PRO 6000 Max-Q, 32K configured context, eight slots,
  low reasoning effort and sampling. Our short greedy field test is
  a different workload. Reproduce the same requests, sampling and
  output limits before claiming parity.
* [NInfer-all](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html)
  reports 184.8 on a 600 W Workstation with 4,096 inputs and 128 greedy
  outputs, 12-bit dense matrices and host experts with a 44.6 GiB device
  cache. Its 10,900 prompt tokens/s at one million inputs uses resident
  experts. Neither configuration qualifies this build.
* [willyb23's vLLM recipe](https://huggingface.co/willyb23/Mistral-5-Nano-95B)
  includes drafting. Its NVFP4 head is for proposals. The linked report
  does not establish 222.7 ordinary tokens/s on our card.
  [Penny Royal 3.5](https://forums.developer.nvidia.com/t/393746)
  reports aggregate throughput at eight concurrent requests with
  verification. Exclude that figure from the single-stream comparison.

#### Basalt precision and execution review

Inspected [v0.10.0](https://github.com/jesdga95/basalt/tree/a4cfc94f798402d9895a55a68fdd3fafcc6ec429)
at a4cfc94f798402d9895a55a68fdd3fafcc6ec429 outside this tree.
The root license is MIT, copyright 2026 Jesús Gulfo. No source,
packs, weights, data or scripts incorporated. Paths below refer to
that commit.

* tools/convert/checkpoint_mistral5.py:235–256 and
  src/models/mistral5/model.cpp:318–342 put GDP Q/K/V, output gate,
  output projection and the vocabulary head into MXFP8 with computed
  power-of-two scales per 32 weights. Decay and beta stay BF16.
  Inkleberry's 18,528-row joined BF16 input includes those last 96
  rows. Converting that whole bank would lose this distinction.
* src/models/mistral5/session_forward.cpp:45–78,107–108,122–156,298,401–405
  stages window data before graph replay, keys graphs on visible
  extent and row counts, and uses quantized input vectors for dense
  and routed products. src/kernels/cuda/native_mmvq_mx.cu:1–12,218–221,503–505
  describes and implements a different reduction with matrix instructions.
  Separate weight rounding, activation quantization and accumulation
  order in experiments. A pack of native 4-bit experts alone cannot
  describe the numerical profile.
* docs/precision/mistral5.md describes an independent H200 reference
  from Mistral's fork. docs/precision/quality-suite.md:61–88 documents
  the capture format and how to generate it. The source does not supply
  those captured logits. tools/mistral5_reference.py evaluates the
  converted pack with Torch. It cannot establish the unconverted
  checkpoint's exact greedy decisions.

For a first isolated measurement, test/nano_head_precision.py reuses
the existing dynamic E4M3 reference and vector replay. Keep the final
normalized BF16 activations fixed. Require exact native vector logits
before comparing any rounded projection. This measures weight rounding
only, without changing production or introducing a derived checkpoint.

### Ordered normalization on core-1

At eeb4b9b and de00c80 compare nano-norm-stage, nano-norm-quad,
nano-norm-stage. Seven batches of 512 calls per width after checks.
Both RMSNorm and LayerNorm matched the independent scalar BF16 outputs
on all 240 cases, including zero and near-constant inputs, in-place
and disjoint rows, 63/64, 127/128/129 and 3071/3072/3073. Times in µs
include submission and the amortized end-of-batch fence.

| Operator and width | Before | Trial | After |
| --- | ---: | ---: | ---: |
| RMS 128 | 1.766 | 1.796 | 1.770 |
| RMS 768 | 4.422 | 4.022 | 4.419 |
| RMS 3072 | 13.499 | 11.825 | 13.491 |
| Layer 128 | 3.454 | 2.360 | 3.453 |
| Layer 768 | 15.079 | 5.856 | 15.073 |
| Layer 3072 | 56.947 | 18.158 | 56.928 |

The small RMS case slowed by about 2%. Quad staging is a separate
qualification object. It groups shared operands in fours but preserves
ascending scalar FP32 addition, the original inverse, BF16 rounding and
the fallback for incomplete tiles. cuobjdump showed 128-bit shared loads.
The ceiling from eliminating all 2.547 ms of normalization would be
94 tok/s. The actual change preserves the dependent add chains.

At 2de9e9d compare nano-grouped-joint-join-indexed-sparse against its
-quad variant with the same guarded lane, executor and benchmark
commands above. Both controls and trial used the original pinned weights
and all ten experts. Six warm requests per process on the same 300 W
Max-Q. The trial matched every byte of the three joint vector captures.
The executor passed cancellation, callback stop, repeat and release retry.
All transfer counts, field output digest and device bytes stayed fixed.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Sparse before | 75.830 | .0149 | 391.10 | 786.74 | 13.188/13.220/13.237 | 156.13/3.08 |
| Quad | 78.791 | .0164 | 373.81 | 754.58 | 12.688/12.723/12.741 | 153.68/3.12 |
| Sparse after | 75.836 | .0136 | 391.05 | 786.74 | 13.185/13.224/13.247 | 152.85/3.09 |

The warm Nsight Systems repeat (78.592 tok/s) found 1.851 ms RMS and
.210 ms LayerNorm across 180 decode steps. The combined .486 ms saving
agrees with the .495 ms unprofiled improvement. No GB10 measurements.

### Greedy selection on core-1

At adb9460 compare the quad benchmark with its -pick build under the
same controls. A single block reduces finite logits with lowest-ID tie
breaking. Nonfinite rows return the out-of-range sentinel. The caller
publishes the ID only after committing history. This is a private greedy
path. Full logit capture and the ordinary host consumer remain available.

The guarded grid passed 81 cases including signed zeros, equal maxima,
adjacent values and invalid rows. The isolated 262144-entry call took
101.703 µs (median over seven batches of 128). All 36 device IDs matched
the corresponding host scans. All three full captures matched the joint
vector hashes. Final-poll cancellation, retry and executor checks passed.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Quad before | 78.797 | .0165 | 373.84 | 754.55 | 12.689/12.718/12.739 | 153.33/3.03 |
| Pick | 83.137 | .0054 | 372.95 | 733.81 | 12.030/12.062/12.069 | 153.19/3.05 |
| Quad after | 78.831 | .0095 | 373.71 | 754.33 | 12.683/12.713/12.737 | 153.09/3.04 |

The digest and 56,919,554,052 device bytes stayed fixed. Host readback
fell from 1,048,580 to eight bytes per decode step (status and ID).
Copies stayed at 130 and backend syncs at three. The warm timeline
(test/nano_timeline.py --pick warm, 180 steps, 83.025 tok/s) found
the gap before API submission fell from .936 to .006 ms. Selection
itself cost .203 ms in context. The 12.043 ms mean includes 3.364 ms
in BF16 grids 4632 and 2048, 2.057 ms in normalization and 1.528 ms
in the two MXFP4 expert grids. The 2.692 ms of overlapping launches
cannot be added to wall time. Even eliminating both MXFP4 grids would
leave about 10.52 ms, well above the 5.41 ms budget for 185 tok/s.

### MXFP8 output projection trial on core-1

Compare the -pick benchmark with -pick-mx8 at ff53315. The dedicated
nano-device-vector-mx8-head-trial-v1 build converts only the vocabulary
weights at preparation, in 32 tiles of 8192 rows. It reuses the E4M3
packer with computed power-of-two scales per 32 values and the attributed
spark.cu MXFP8 projection with BF16 input and raw FP32 output. GDP,
routing, expert counts, state and the source checkpoint stay fixed.
This lossy trial has its own identity and cannot qualify the BF16 path.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Pick before | 83.123 | .0088 | 372.97 | 733.87 | 12.029/12.064/12.080 | 154.64/3.07 |
| MXFP8 head | 84.303 | .0147 | 373.10 | 728.94 | 11.860/11.893/11.901 | 154.51/3.05 |
| Pick after | 83.148 | .0049 | 372.90 | 733.73 | 12.029/12.058/12.070 | 155.33/3.04 |

The field digest stayed fixed. Device storage fell by 780,140,544 bytes
to 56,139,413,508. This saved only .17 ms per token. It gives no direct
estimate for recurrent projections, whose rounding can affect routing.
Traffic matched both controls and the executor passed cancellation,
callback stop, repeat and release retry. Both service states were
unchanged at teardown. GPU 0 returned to 2 MiB.

Run test/nano_head_precision.py WEIGHTS JOINT --packed TRIAL against
the five, literal and turns files after checking the joint hashes.
CPU replay at checkpoint 001e8a39c5a0559a4da5683056bcc5547f0a2a18
reproduced 9,437,184 logits for each GPU path. Every captured tensor
before the head was byte-identical across the two paths. Compare the
vector projection to rounded weights under the same arithmetic, then
isolate the effect of the new reduction with rounded weights fixed.

| Pair | Greedy | Top ten shared / same rank | Mean / max KL | Mean / max absolute error | Max relative (nonzero) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector to weight-only | 36/36 | 349 / 271 of 360 | .00247508 / .02331493 | .0593973 / .6546154 | 1040188 |
| Vector to packed | 36/36 | 349 / 271 of 360 | .00247508 / .02331484 | .0593973 / .6546144 | 1040187 |
| Weight-only to packed | 36/36 | 360 / 360 of 360 | 1.42e-13 / 5.84e-13 | 1.94e-7 / 4.77e-6 | .2 |

Near-zero denominators dominate relative maxima. Weight rounding
accounts for all observed top-ten changes. At position five, the
margin rose from .455618 to .500398, with nine shared top-ten IDs and
KL .003890. Both chose 1682, still different from ordered 3980. Keep
the BF16 head as the vector control. Neither short greedy agreement
nor replay of a specified reduction resolves full-model fidelity.

### Rejected MXFP8 GDP input trial on core-1

At 70ea578 compare nano-grouped-joint-join-indexed-sparse-quad-pick
with its -gdp8 variant. Only nano-device-vector-mx8-gdp-trial-v1 converts
Q, K, V and gate weights during preparation. The 96 decay and beta rows,
output projection and vocabulary retain BF16. Calibration reuses the head
staging area and checked E4M3 path. Round FP32 projection results to BF16
before convolution. The previous head-only five-position capture matched
its hash after sharing the packer.

Guarded SM120a, same Max-Q, checkpoint, 35/31 field request and six warm
samples. Removing all 2.297 ms of joined inputs from the 12.043 ms trace
would cap this change alone at 102.6 tok/s. Actual gain was 5.0%.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Pick before | 83.139 | .0126 | 372.97 | 733.80 | 12.029/12.062/12.080 | 153.49/3.04 |
| GDP8 | 87.293 | .0071 | 352.77 | 696.44 | 11.454/11.487/11.498 | 153.51/3.07 |
| Pick after | 83.122 | .0141 | 373.06 | 734.01 | 12.029/12.063/12.079 | 154.26/3.05 |

Device storage fell by 1,755,316,224 bytes to 55,164,237,828. The field
digest matched. The executor failed the existing two-token callback check
for [1, 42], returning 2142 instead of 1010. The trace reproduces this
difference. Subsequent repeat and release checks did not complete.
A separate guarded traffic run matched the pick counters including eight
bytes returned per decode step. Both services retained their initial
states and GPU 0 returned to 2 MiB. Timing passed, numerical promotion
failed. Retain the BF16 input path.

Use test/nano_profile_delta.py with the joint vector and trial captures
for each fixture, selecting --literal or --turns where applicable.
These are teacher-forced positions. All prefixes here are short enough
that sparse ordering changes do not discard any eligible token.

| Fixture | Routed sets changed | Order or set changed | Sparse order changes | Greedy changes (zero-based) | Peak KL |
| --- | ---: | ---: | ---: | --- | ---: |
| Five | 95/140 | 120 | 6 | 1, 4 | .574974 |
| Literal | 61/140 | 115 | 5 | none | .011310 |
| Turns | 197/728 | 512 | 119 | 3, 12, 17 | 2.234284 |

Greedy agreement was 31/36, top-ten overlap 314/360 and same-rank
agreement 196/360. Mean KL was .124739, mean absolute logit error .247964,
maximum 9.149716 and peak relative error 1.7544e6 near zero. At position
five the prediction moved from 1682 to 33852, margin .455618 to .014849,
KL .323936 and three shared top-ten entries. This introduces another
disagreement with ordered 3980.

Run test/nano_gdp_packed.py WEIGHTS TRIAL --baseline JOINT/five.bin.
At the first common layer-0 input weight rounding alone changed 14,138
of 16,896 BF16 Q/K/V outputs, maximum .125. At fixed rounded weights,
switching reductions changed two outputs, maximum .00048828125. The first
Q value moved from -.291015625 to -.310546875 solely from weight rounding.
The first five-fixture routing set change came later at sublayer 14,
where 74 replaced 221. This isolates the initial difference without
assigning every downstream decision to any one component.

Independent CPU replay at 33b9166 matched all 1,152 GDP steps across
the three sequences. This covers 19,464,192 projected Q/K/V values,
the same number of convolution outputs, 226,492,416 FP32 state values
and 1,769,472 gated outputs. The gate projection is checked indirectly
through the gated output. The replay starts each sequence with empty
history and uses each layer's captured input. This verifies the local
packed arithmetic. Full-model agreement with the official reference
remains open. The isolated first-input control at e9d9f25 reproduced
the rounding counts above.

For a second comparison, use test/nano_nemo_compare.py --router-detail
with the mixed reference logits verified against the five, literal and
conversation hashes recorded above and in nano-precision.md. Use --turns
for the conversation. KL here runs from each native image to mixed.

| Fixture and image | Greedy | Shared top ten | Changed sets | Changed slots | Mean KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five vector | 2/5 | 39/50 | 96 | 702 | .355427 |
| Five GDP8 | 2/5 | 38/50 | 92 | 754 | .260007 |
| Literal vector | 5/5 | 48/50 | 50 | 392 | .004463 |
| Literal GDP8 | 5/5 | 46/50 | 56 | 478 | .006697 |
| Turns vector | 22/26 | 236/260 | 222 | 1761 | .044563 |
| Turns GDP8 | 25/26 | 231/260 | 191 | 1684 | .060286 |

GDP8 improved conversation greedy agreement while reducing top-ten
overlap on all fixtures. All six strict comparisons failed. The mixed
capture combines independent operators and cannot establish official
full-model parity. Preserve the existing executor expectation.

### Ordered typed retrieval beyond sparse selection

On core-1 build nano-grouped-rms-join-chat from signed e9d9f25 for
SM120a. The binary SHA-256 was
`1ac302fbbf119b910fb9e5b4c040891881f77ed68a6e25c2c3dc23bb04069248`.
Use the pinned checkpoint, a fresh process for each prompt and the same
reservation, UUID, idle checks and teardown as above. Set the guarded
timeout to 3600 seconds. Both prompts insert a unique word one fifth of
the way through a register of numbered color records. Request a single
lowercase word at low effort. Reserve 128 generated tokens for each.

| Input tokens | Session limit | Exact answer | Generated through EOS | Owned device bytes |
| ---: | ---: | --- | ---: | ---: |
| 4096 | 4224 | otter | 18 | 57,004,034,004 |
| 8064 | 8192 | walnut | 18 | 57,085,298,644 |

The original run used --prompt-ids with devices hidden and guarded
--typed for each generated fixture. The reproduction commands below
also guard the device binary's prompt-only invocation. Run the first
with Mistral Common 2.0.0rc1 and the second inside the reservation.

```sh
python3 -B test/nano_quality.py --recall-prompts .build/nano-chat "$ROOT"
python3 -B test/nano_quality.py --recall-run "$CUDA_RUNTIME" \
    .build/nano-grouped-rms-join-chat "$ROOT"
```

All 12,160 IDs matched the independent tokenizer. The ordered RMS
profile reproduced literal ID 13125 and fifth ID 3980 before each query.
The typed request checks include prompt processing, visible bytes, EOS
and successful cleanup. Both GPUs returned to idle and service states
were unchanged. This covers two single-request examples beyond 2048
positions. The second exercised 8082 input plus generated tokens within
an 8192-token budget. No claim for concurrent requests, every context
position, vector arithmetic, decode rate or prefill throughput.

### Matched Inkling rerun at e9d9f25

On core-1 compare fresh archives of 8d7f3ee and e9d9f25, before adding
split selection. Verify both source manifests, binaries and frozen cases.
Use the [matched Inkling controls](#matched-inkling-controls) above with
CUDA 13.5.37, driver 620.70.10, SM120a, 300 W Max-Q cards. Hold both
shared locks and the isolated lock. Check the two UUIDs separately
before use and after successful trials. Check memory and services on
every exit. GPU 0 and GPU 1 returned to 2 and 26 MiB. No service changes.

Mini ran release, branch, branch, release. All 24 copy-8192 responses
matched the prior output digest and exact retrieval, terminated at
EOS with 361 tokens and showed no sampled thermal slowdown. Peak
sampled usage stayed at 17,184 MiB. Exclude one warmup per process.

| Mini, ten measured samples per arm | Release | Branch |
| --- | ---: | ---: |
| Median prefill tok/s (sample SD) | 10393.18 (35.80) | 10381.30 (21.22) |
| Median post-first decode tok/s (sample SD) | 218.816 (.162) | 218.788 (.094) |
| Median TTFT / total ms | 788.71 / 2432.70 | 789.61 / 2434.90 |
| Pooled inter-token p50 / p95 / p99 ms | 4.569 / 4.579 / 4.583 | 4.571 / 4.580 / 4.584 |

Small P1 used six OpenMP threads and the published request panel
`25f431371c17529e130f35d3595281687d6264d79628cefe01b50a297f6e07b6`.
Both builds passed admission. The execution sequence was:

1. Branch failed after the two isolated 8192-token requests matched.
2. Release passed all 113 requests.
3. Branch repeated the failure.
4. Branch under GDB passed all 113 requests. Exclude its timings.
5. The same branch binary without instrumentation passed all 113.

Both failures reported status 1 at the final close before logging the
first persistent request. In test/small_persistent/run.c the close line
combines earlier status with cleanup, so it cannot identify the failing
check. Neither log reported the generation or reset-probe error. The
diagnostic watched the token comparisons, both logit digest comparisons
and GPU counter checks without altering return values. It did not trigger.
Each arm's executable was byte-identical to its earlier passing build.
For both frame and persistent libraries, SM120a disassembly matched
across the four builds after excluding function-name lines. The staging
libraries were byte-identical. These checks do not exclude an intermittent
runtime defect. Leave the Small stability gate open.

| Small P1, completed uninstrumented runs only | Release | Branch |
| --- | ---: | ---: |
| Six warm 8192-token requests, median TTFT s | 7.5079 | 7.5453 |
| Warm pooled decode tok/s | 43.894 | 43.741 |
| 100 short requests, median TTFT s | 1.5502 | 1.5704 |
| Short pooled decode tok/s | 27.564 | 26.974 |
| Peak reported GPU 0 / GPU 1 MiB | 91907.25 / 93249.31 | 91907.25 / 93249.31 |

The release and both completed branch runs matched all 113 archived
request digests. Warm per-request decode sample SDs were 1.184 and .995
tok/s, short SDs 2.809 and 3.003. TTFT includes first-token work. These
observations cannot establish absence of regression across workloads.

### Split greedy selection on core-1

At 88b8098 run nano-argmax, then compare the -quad-pick benchmark
against -quad-pick-split on the same guarded Max-Q, checkpoint and
35/31 field request. Keep the BF16 head and GDP weights. Each of up
to 256 blocks returns an index into the unmodified row. The second
launch reads those scores and breaks ties by original ID. A nonfinite
score invalidates the row. Borrow the sparse selection scratch only
after the last layer fence and observer. No additional device allocation.

The isolated 262144-entry call took 102.935 / 3.680 / 102.921 µs
(control / split / control, seven batches of 128 each). Both paths
passed 165 cases including the 65536-element stride boundary, cross-block
ties and nonfinite tails. The split path rejected insufficient scratch
and preserved the adjacent guard word. All 36 device selections matched
the full host scans. All three trial captures matched the joint vector
hashes. The executor passed cancellation, callback stop, repeat and
release retry. The traffic check retained 56,919,554,052 device bytes,
eight bytes of host readback, 130 copies and three syncs per decode step.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Pick before | 83.130 | .0042 | 372.96 | 733.84 | 12.030/12.062/12.076 | 152.30/3.07 |
| Split | 84.539 | .0128 | 372.50 | 727.36 | 11.826/11.856/11.871 | 153.23/3.06 |
| Pick after | 83.117 | .0158 | 373.04 | 733.97 | 12.028/12.062/12.080 | 152.73/3.03 |

The warm Nsight Systems repeat (test/nano_timeline.py --split warm)
measured 84.418 tok/s and 11.845 ms mean over 180 steps. Selection
fell from .20318 ms to .00298 + .00158 ms. The .199 ms difference
accounts for the observed gain within profiling variation. Both devices
returned to idle with service states unchanged. The fifth prediction
remains 1682 on this vector profile. The ordered retrieval results
above cannot be transferred to it.

### Exact full-width RMS on core-1

At 9e07136 compare nano-norm-quad / nano-norm-chunk / nano-norm-quad
under the same guard as split selection. In seven batches of 512, median
3072-wide times were 11.840 / 9.713 / 11.834 µs. At 768 the trial
regressed from 4.025 to 4.196 µs. Restrict the trial to 3072 at
3389f52. Build nano-rms-chunks for the direct FP32 check and append
-chunk to -quad-pick-split before -lane, -benchmark and -executor for
the integrated trial. All are private SM120a qualification targets.

Each thread predicts the exponent for one contiguous group of 32
squares using a parallel prefix. For each of the two starting parities
it adds the squares in order from the predicted power of two or its
successor. Within a normal exponent range, translating a partial sum by
an even number of ULPs preserves nearest-even rounding. Nonnegative
squares make the running sum monotone. Accept an increment only if both
simulations, the actual starting sum and its translated endpoint stay
in the predicted range. Otherwise replay that group from the actual
sum. A wrong prediction can cost time but cannot authorize a different
addition order. Reciprocal, writeback and LayerNorm are unchanged.

All 2368 direct FP32 sums matched serial CPU arithmetic (NaN by class),
including halfway cases, underflow and overflow. The normal grid passed
including in-place rows. At 3389f52 the 3072-wide medians were
11.837 / 10.016 / 11.835 µs. All three native captures matched the
joint vector bytes, including 36 device selections checked against
full scans. The executor passed cancellation, callback stop, repeat
and release retry. Same guarded 300 W Max-Q, 35/31 ordinary field
request, one cold and six warm samples per arm.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Split before | 84.499 | .0084 | 372.78 | 727.80 | 11.833/11.866/11.887 | 151.72/3.04 |
| Chunk | 85.960 | .0108 | 365.75 | 714.75 | 11.629/11.666/11.674 | 152.01/3.03 |
| Split after | 84.479 | .0052 | 372.80 | 727.93 | 11.836/11.866/11.875 | 153.28/3.04 |

Both timing comparisons passed. Device allocation stayed at
56,919,554,052 bytes. Transfer and synchronization counts matched
the archived split control in both phases. The warm Nsight Systems
repeat with --split covered 180 steps at 85.814 tok/s. Mean step
time fell from 11.845 to 11.653 ms and the 129 RMS calls fell from
1.846 to 1.649 ms combined. The fifth vector prediction still differs
from the independent profiles. Both cards returned to idle and service
states were unchanged. No default, speculative or serving path changed.

### Reversible BF16 exponent packing probe

At f35daf1 build .build/nano-bf16-band for SM120a and run it under
tools/run_cuda_smoke.py as above. This test-only layout retains the
sign and seven fraction bits. Store biased exponents 108 through 123
as four bits relative to 108. If any exponent falls outside the range,
keep all 256 original BF16 values. Charge a four-byte word offset per
group with bit zero indicating raw storage. The matrix remains BF16
arithmetically. No model file is generated or changed.

On the pinned checkpoint, count consecutive 256-element groups whose
minimum and maximum exponent both fit. Use bits 7 through 14 of each
little-endian BF16 word. Across the 32 GDP blocks, count wq, wk, wv,
wo_gate, w_decay and w_beta only. The six input projections have
6,933,156 compact groups and 181,596 raw groups (4,158 to 6,694 raw
per block). The vocabulary output has 3,042,427 compact and 103,301
raw groups. At 384 or 512 payload bytes plus four index bytes per
group, this projects to 2,783,768,064 and 1,233,764,992 bytes
respectively, before any capacity padding. This is a storage estimate.

Rotate four synthetic 18528 × 3072 matrices with every 39th group raw.
Compare every reconstructed word and every FP32 GEMV output with the
unpacked input and attributed spark.cu octet control. Each guarded run
matched 227,672,064 words and 74,112 outputs. Each arm warms up for 128
calls and measures seven batches of 128. Median µs per projection on
the same 300 W Max-Q were 71.207 / 57.668 / 71.203 and an independent
repeat gave 71.213 / 57.686 / 71.197 (original / packed / original).
The harness reserves worst-case space and holds both copies. No
resident memory saving or full decoder improvement is established.
Require checkpoint-backed replay and matched controls before adoption.

### Resident reversible GDP input bank

At 9aa1ba4 the checked CUDA packer matches the independent CPU packing
of the four synthetic matrices, including an append after 79 groups.
The last group of that prefix is raw. One word short fails, as do
empty input and a suffix beyond the index. The test compares the
entire index and used payload before timing. Each append marks groups,
computes offsets from the previous verified end, checks total capacity
before any payload stores, packs, and verifies all reconstructed words.
The caller synchronizes and checks the invalid flag before reusing
staging or publishing weights. Only immutable successful packs may
enter the projection adapter.

At 3de3975 use the same guarded Max-Q and append -band to the
-quad-pick-split-chunk targets before -lane, -benchmark and -executor.
This changes storage for the six joined GDP inputs only. The output
matrix and vocabulary stay unpacked. The existing scaled staging span
handles one source at a time. Each of the 32 resident slots reserves
222336 indices, 96 payload words per group and 8192 raw exceptions
at 32 extra words each. This reduces the single device allocation by
848,674,816 bytes to 56,070,879,236 including history. All 1,821,376,512
GDP input words verified during preparation. The three vector traces
were byte-identical across 36 positions, including full-row checks of
the device selections. Cancellation, callback stop, repeat and release
retry passed.

Same 35/31 ordinary request, one cold and six warm samples per arm.
TTFT excludes load and preparation. The small preparation increase
must be charged separately on a cold start.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Chunk before | 85.937 | .0091 | 365.85 | 714.97 | 11.636/11.663/11.676 | 153.70/3.042 |
| GDP band | 89.061 | .0135 | 351.48 | 688.35 | 11.225/11.259/11.274 | 152.68/3.086 |
| Chunk after | 85.985 | .0086 | 365.66 | 714.59 | 11.626/11.662/11.676 | 154.07/3.058 |

Both timing gates passed and both phases retained the archived chunk
traffic. The warm Nsight Systems repeat covered 180 steps at 88.920
tok/s, mean 11.247 ms. The fifth vector prediction still disagrees
with other arithmetic profiles. No independent correctness gate changed.
The devices returned to idle and the service states were unchanged.

### Reversible vocabulary trial

At 1f37f11 insert -head after -band in those targets and compare with
-band alone. Reuse the same verified packer, with 106496 raw exceptions
reserved for the 103301 needed in the pinned output. Each 8192-row tile
slices the index while keeping payload offsets relative to the full
matrix. Keep all 32 cancellation checks and FP32 logits. The expected
additional storage reduction is 376,438,784 bytes. The SM120a targets
compiled and all 805,306,368 vocabulary words verified on upload.

Use test/nano_performance.py --band_gdp TRIAL CONTROL for the first
comparison or --band_head TRIAL CONTROL for the second. Both directories
supply ordinary.jsonl and traffic.jsonl. TRIAL also supplies post.jsonl
from a distinct trailing control. The storage gate charges reserved
capacity, including unused exceptions. Require the existing output,
traffic, synchronization and timing checks plus full trace comparison
separately. These private controls do not enable a production path.

### Experimental ordinary decode baseline, 1f37f11

Keep the signed -quad-pick-split-chunk-band-head build as the SM120a
control for subsequent trials. Use the same pinned checkpoint, one
300 W RTX PRO 6000 Blackwell Max-Q on core-1, CUDA 13.5.37, driver
620.70.10, batch one and the 35-input, 31-output field request.
One cold, six warm requests per arm, no speculation. Compare only
ordinary decode intervals after the first token. Do not treat this
short prompt as a prefill or long-context throughput measurement.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| GDP before | 89.080 | .0070 | 351.42 | 688.21 | 11.223/11.258/11.275 | 151.76/3.087 |
| GDP and vocabulary | 91.120 | .0275 | 350.83 | 680.08 | 10.971/11.004/11.018 | 152.30/3.117 |
| GDP after | 89.103 | .0108 | 351.33 | 688.05 | 11.220/11.257/11.267 | 152.76/3.127 |

The allocation measured 55,694,440,452 bytes, down 1,225,113,600
from the unpacked chunk control. Both timing and traffic comparisons
passed with the same digest. The three vector traces matched all prior
bytes, including 36 device selections checked against full logits.
Executor cancellation, callback stop, repeat and release retry passed.
The SSH connection dropped during the experiment. The saved logs,
captures and Nsight export were complete. Offline checks on the host
reproduced the comparison. Both GPUs were idle and service states
unchanged on reconnect.

Use test/nano_timeline.py --split with the saved warm profile. Each
of 180 steps had 32 packed GDP and 32 packed vocabulary projections.
At 3fbe8e7 replay the three captures with grid widths separated.

| Capture | Mean ms | GDP inputs ms | Vocabulary ms |
| --- | ---: | ---: | ---: |
| 3389f52 | 11.653 | 2.297 | 1.067 |
| 3de3975 | 11.247 | 1.875 | 1.067 |
| 1f37f11 | 11.001 | 1.874 | .826 |

The final profiled run measured 90.906 tok/s. GPU gaps totalled
.437 ms, including .417 ms after the corresponding API returned.
Removing all gaps alone would cap this workload near 94.7 tok/s.
Host kernel launch calls occupied 2.558 ms overlapping device work.
The indexed expert projections took .766 ms for W1 and .760 ms for W2.
Counting 280 pairs of 768 × 4096 matrices at 17 bytes per 32 weights
gives 935,854,080 logical bytes per step, about 613 GB/s. Actual DRAM
traffic and achieved occupancy require hardware counters. The vector
fifth-token discrepancy remains a release blocker.

### Packed typed retrieval at 28283ee

Build the -band-head-chat target with the same arithmetic and storage.
Run test/nano_quality.py --recall-prompts with the host client and
Mistral Common, then --recall-run with this device client under the
reservation as above. All 12,160 prompt IDs matched. The vector build
reproduced literal 13125 and fifth 1682 before each request. The
ordered fifth check remains 3980. The independent disagreement is
unresolved. The typed answers were exactly otter at 4096 input tokens
(17 generated) and walnut at 8064 (18 generated), both through EOS.
The respective device allocations were 55,778,920,452 and
55,860,185,092 bytes. These are two retrieval examples within the
8192-token budget. No throughput, concurrency or wider context claim.

### Graph capture and indexed expert controls

At d0c265f build .build/nano-expert-graph and run with the ordinary
RTX guard. This private probe captures 28 groups of indexed W1, capped
square and indexed W2 on one stream. All 84 nodes use the actual checked
operators. Rotate the 280 distinct IDs in a synthetic 512-entry bank,
inject an out-of-range ID and an invalid route, then restore valid
selection. Compare every output and the status word against eager
submission, with different initial contents. The timed loop repeats
the last valid selection. It excludes setup, route selection and
aggregation. No graph changes to the runtime or model.

Each arm warms up for 32 sequences then times seven batches of 32.
Times below are medians per sequence in µs. Submission includes any
queue backpressure and overlaps execution. Completion includes the
batch fence. Never add those columns.

| Run | Eager submit | Graph submit | Eager complete | Graph complete | Eager complete after |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 926.194 | 1.500 | 1500.290 | 1498.935 | 1519.258 |
| Repeat | 927.618 | 1.508 | 1502.710 | 1496.084 | 1509.466 |

Both comparisons passed the route and error checks. The first
completion difference against the leading control was below the graph
sample SD of 4.610 µs. The second difference was 6.626 µs. Keep this
as a submission diagnostic. It does not establish a meaningful decoder
speedup or cover changing attention history or cancellation in graphs.

At 597c483 compare nano-expert-graph / nano-expert-unrolled /
nano-expert-graph using the same probe and require all five output
digests to match. The unrolled trial uses the existing MIT-attributed
spark.cu unpack and scale helpers, retains the exceptional scale path
and preserves the 32 sequential FMAs and final scale FMA. Both W1
and W2 used 40 registers per thread versus 36. Neither uses shared
memory. The CUDA occupancy API returned a limit of 12 active blocks
of 128 threads per SM in both cases. This is a resource limit, not
a hardware counter measurement.

| Run | Eager before / trial / after µs | Captured before / trial / after µs |
| --- | --- | --- |
| First | 1503.892 / 1472.554 / 1503.541 | 1498.621 / 1464.856 / 1498.252 |
| Repeat | 1503.891 / 1471.708 / 1502.496 | 1498.592 / 1464.901 / 1498.076 |

All five digests matched in both runs. These are synthetic matrix
timings. Use a separate full decoder control before drawing conclusions
about token latency.

### Indexed expert projections on the packed decoder

Run the same guarded single-GPU ordinary field request as the signed
1f37f11 baseline. First append -unroll before -lane, -benchmark and
-executor at f68286f. This produced 91.287 tok/s (sample SD .041)
between 91.137 and 91.117. TTFT was 350.15 ms and total 678.80 ms.
On the 180-step timeline W1 fell to .728 ms but W2 rose to .772 ms,
versus .766 and .760 ms. Keep 1f37f11 as the named comparison baseline.

At 522f52c the -pair specialization reuses each activation load across
two consecutive output rows. The two FP32 accumulators are independent.
A scale requiring overflow checks takes the attributed helper for both
rows. Use the single-row fallback for odd extents. Invalid routes
zero both outputs and set the existing status word. No change to
membership, weights, activation function, reduction width or stream.

On the synthetic probe at 21193ef, nano-expert-pair matched all five
original output digests twice. Two rows used 48 registers per thread,
zero shared bytes and a resource limit of ten blocks per SM, down from
twelve. Median eager µs before / pair / after for the first arm of each
probe were 1480.882 / 916.742 / 1479.199 and 1479.940 / 916.694 /
1479.024 against nano-expert-unrolled. The paired completion times
after graph replay were 942.969 and 944.612 µs. Do not extrapolate
from only the faster initial arm.

At b147fff use -pair in place of -unroll and the archived 1f37f11
benchmark executable for both controls. Check the original binary
digest before running. One cold and six warm samples each.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Packed before | 91.086 | .0358 | 350.96 | 680.33 | 10.972/11.005/11.018 | 153.50/3.134 |
| Paired | 96.380 | .0369 | 329.91 | 641.19 | 10.372/10.408/10.416 | 151.73/3.103 |
| Packed after | 91.098 | .0347 | 350.98 | 680.31 | 10.975/11.006/11.019 | 154.22/3.107 |

Both trials passed the timing and traffic checks, retained 55,694,440,452
device bytes and matched all three full traces across 36 positions.
Executor cancellation, callback stop, repeat and release retry passed.
The paired run with test/nano_timeline.py --split --pair covered 180
steps at 96.142 tok/s. The mean step fell from 11.001 to 10.401 ms.
W1 used 28 launches of grid width 128 totalling .434 ms and W2 used
28 of width 96 totalling .467 ms. The combined .901 ms implies
1,039 GB/s of logical matrix bytes. The time saved in these kernels
(.626 ms) accounts for the observed step reduction (.600 ms), with
a small increase elsewhere. No graph replay in either decoder trial.

At ce40fb0, nano-pair-cuda passed the guarded checkpoint controls.
On the 257-row MXFP4 fixtures with 768 and 4096 columns, the subgroup
reference had maximum absolute errors of 8.24e-8 and 1.53e-7 or less
against FP64. The indexed test compared swapped 128-row ranges bitwise
against that reference and exercised invalid routes. These operator
checks do not resolve the fifth prediction disagreement.

The paired typed chat target passed the same two retrieval prompts
through EOS (4096 and 8064 input tokens, 17 and 18 generated).
Reported device allocations were 55,778,920,452 and 55,860,185,092
bytes respectively. Both GPUs returned to idle (2 and 26 MiB) with
hs-infer inactive and hs-metrics active as before. This covers two
retrieval examples within the 8192-token budget. Keep the paired
variant experimental and the signed 91.12 tok/s control reproducible.

### Parallel composition of ordered RMS sums

At e1a7291 build nano-rms-spans and nano-norm-span. Compare with
nano-norm-chunk. For each 32-square group the exact ordered control
already predicts a normal exponent and tabulates increments for both
incoming parities. Compose up to eight adjacent tables by warp shuffle.
The outgoing parity of the left span selects the right increment.
Only concatenate complete left spans with contiguous right spans
inside the warp and in the same predicted exponent. Saturate either
increment at 2^23 ULPs so an out-of-range endpoint always fails the
exponent test without unsigned wrap. Nonnegative squares make the
endpoint sufficient to bound all intermediate sums. On rejection
replay just the first group in order and try again at the next group.

All 2368 direct FP32 sums matched serial CPU results (NaN by class).
The in-place and out-of-place grid passed. Median 3072-wide times in
µs, seven batches of 512, were 10.0114 / 9.0887 / 10.0077 and
10.0057 / 9.0789 / 10.0072. Only width 3072 uses this path in the
decoder. Shorter rows retain the existing fallback.

At fde983d append -span after -pair before the lane, executor,
benchmark or chat suffix. Same guarded 300 W SM120a field workload,
one cold and six warm requests per arm, b147fff paired control.
All 36 positions across three full traces matched byte for byte.
All arms produced the expected field digest and used 55,694,440,452
device bytes. These comparisons retain the vector fifth ID 1682.
The ordered ID 3980 remains a separate qualification issue.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Paired before | 96.392 | .0341 | 329.89 | 641.14 | 10.372/10.403/10.433 | 152.54/3.164 |
| Spans | 97.430 | .0385 | 325.92 | 633.85 | 10.259/10.292/10.315 | 152.89/3.194 |
| Paired after | 96.375 | .0344 | 329.93 | 641.25 | 10.373/10.408/10.430 | 153.41/3.141 |

Executor cancellation, callback stop, repeat, release retry and
timing gates passed. Byte traffic stayed fixed at zero H2D, eight
D2H and 1,593,344 D2D bytes per decode step. The two independent
Nsight Systems captures below each include 180 warm steps. Use
`python3 -B test/nano_timeline.py --split --pair warm` on each
export. Assign each activity exactly once by kernel name or copy
kind, including all grid sizes for each GEMV family except the packed
GDP (4632) and vocabulary (2048) kernels. Count device activities
only. Divide idle intervals at the correlated API entry and return.
The 2.418 and 2.420 ms of overlapping host launch time are excluded
from the sum. A gap after API return alone cannot identify its cause.

| Activity | Count/step | Paired ms | Spans ms |
| --- | ---: | ---: | ---: |
| GDP input | 32 | 1.87411 | 1.87409 |
| RMS | 129 | 1.65738 | 1.53789 |
| MXFP8 GEMV | 104 | 1.36306 | 1.36320 |
| Vocabulary | 32 | 0.82574 | 0.82548 |
| Expert W1 and W2 | 56 | 0.90091 | 0.90062 |
| GDP convolution and update | 64 | 0.54373 | 0.54361 |
| Residual writes, mixes and broadcast | 174 | 0.69551 | 0.69385 |
| Other BF16 GEMV | 132 | 0.69089 | 0.69167 |
| Top-k and weighted sum | 56 | 0.29097 | 0.29095 |
| Row normalization | 16 | 0.20887 | 0.20861 |
| Sparse index, sort, softmax, values and status | 40 | 0.40394 | 0.40317 |
| Dynamic FP8 and scaled rounding | 248 | 0.25395 | 0.25354 |
| Square activations | 60 | 0.07985 | 0.07767 |
| Finite checks | 41 | 0.07051 | 0.07017 |
| Greedy selection | 2 | 0.00467 | 0.00464 |
| Copies and fills | 140 | 0.10053 | 0.10056 |
| Gap before API | 0 | 0.00561 | 0.00609 |
| Gap during API | 0 | 0.01363 | 0.01447 |
| Gap after API | 0 | 0.41693 | 0.41677 |
| Total | 1326 | 10.40078 | 10.27705 |

Totals use unrounded values. RMS saved .11949 ms of the .12373 ms
profiled step reduction. The isolated 3072-wide improvement cannot be
applied uniformly to the 129 launches. Profiled rates were 96.142
and 97.308 tok/s. The primary throughput estimates above exclude
profiling. At 97.430 tok/s, 100 tok/s requires another .264 ms.

Both typed retrieval cases also passed on fde983d with 17 and 18
generated tokens through EOS at 4096 and 8064 prompt tokens.

### Packed projection loop trial

At af6dbfd compare nano-bf16-band with nano-bf16-band-unrolled.
Change the 12-group loop unroll factor from four to twelve. Same
rotating synthetic GDP shape, four matrices, exact packed roundtrip
and FP32 comparison against the attributed BF16 implementation on
every run. CUDA 13.5 cuobjdump reported 40 to 44 registers per thread,
zero local, stack and shared bytes. Packed medians in µs (seven
batches of 128) were 57.7281 / 55.3754 / 57.7085 and
57.7214 / 55.3828 / 57.7154. Raw arms ranged from 71.18 to 71.22.
The [later matrix census](nano-125.md#matrix-traffic-and-conditional-ceilings)
corrects the GDP logical byte estimate for this profile. This excludes cache
effects and does not measure physical DRAM throughput.

For the integrated 5b7a2dd trial append -loop after -pair-span.
The same packed kernel serves both matrix sizes. All three full
captures matched, the executor passed its stop, cancellation, repeat
and cleanup checks, and timing and traffic gates passed. Same
allocation, field workload, hardware and sample counts as fde983d.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Spans before | 97.450 | .0466 | 325.87 | 633.74 | 10.261/10.292/10.305 | 152.46/3.143 |
| Full unroll | 97.886 | .0307 | 322.99 | 629.48 | 10.213/10.247/10.257 | 152.20/3.218 |
| Spans after | 97.464 | .0384 | 325.85 | 633.66 | 10.257/10.288/10.304 | 152.07/3.167 |

In 180 profiled steps, mean 10.23780 ms, GDP fell from 1.87409 to
1.79259 ms. Vocabulary regressed from .82548 to .86629 ms.
The shared change therefore gives up half the GDP gain. Test
selective unrolling by shape separately.

### Four-row expert projections

At 11355c2 compare nano-expert-four with nano-expert-pair. On the
signed 9a99b87 probe all five digests matched across both triplets
including invalid route controls. First eager medians in µs were
937.298 / 821.558 / 939.923 and 942.354 / 823.595 / 944.208.
W1 used 56 registers, W2 used 60, versus 48 each for paired rows.
The resource limit fell from ten blocks per SM to nine and eight
respectively. These limits do not measure achieved occupancy.

At 70a5191 use -four-span-loop in place of -pair-span-loop and
`test/nano_timeline.py --split --four` for the 64 and 48 grids.
nano-four-cuda passed the same operator checks as nano-pair-cuda.
All three full captures, executor checks, traffic and timing passed.
Same ordinary field configuration and allocation as 5b7a2dd.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Paired before | 97.876 | .0251 | 323.02 | 629.55 | 10.214/10.247/10.255 | 152.45/3.168 |
| Four | 99.060 | .0181 | 318.74 | 621.61 | 10.090/10.125/10.137 | 151.83/3.179 |
| Paired after | 97.895 | .0205 | 322.91 | 629.38 | 10.211/10.246/10.258 | 151.75/3.178 |

Nsight measured 10.11751 ms across 180 warm steps. W1 and W2
used .40236 and .37697 ms. Their combined saving of .11772 ms
accounts for most of the .12029 ms overall reduction. This is
about 1,201 GB/s of logical matrix bytes with the same caveats.

### Selection by matrix shape

At b6ca06d use -four-span-shape. The checked adapter selects the
12-group unroll for 18528 rows and keeps four elsewhere. Both
specializations share the same kernel body. Against 70a5191 the
three traces, executor, transfer and timing checks passed with the
same field workload and device allocation. The 180-step profile
measured 10.08200 ms. GDP stayed at 1.79296 ms and the vocabulary
tiles recovered from .86638 to .82574 ms.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Full before | 99.091 | .0232 | 318.62 | 621.36 | 10.089/10.125/10.137 | 151.89/3.181 |
| Shape | 99.447 | .0268 | 318.61 | 620.29 | 10.053/10.086/10.095 | 151.90/3.175 |
| Full after | 99.053 | .0199 | 318.76 | 621.65 | 10.094/10.125/10.141 | 152.20/3.182 |

### Initial ordered RMS groups

At f0886a5 use nano-rms-seed and compare nano-norm-seed with
nano-norm-span. One lane of the spare fourth warp folds the first
128 squares from zero during table construction. Thread zero resumes
after the barrier at group four. All 2368 direct comparisons and
the grid passed. Median 3072-wide times in µs were
9.0698 / 8.6580 / 9.0677 and 9.0660 / 8.6535 / 9.0710.

At 39992b9 select -four-seed-shape against b6ca06d. The 36 full
trace positions matched and executor, traffic and timing gates passed.
RMS fell from 1.54103 to 1.50663 ms on the 180-step capture.
Profiled mean step time was 10.04365 ms. Same device allocation.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Shape before | 99.482 | .0298 | 318.51 | 620.09 | 10.050/10.087/10.093 | 152.32/3.134 |
| Seed | 99.802 | .0188 | 317.51 | 618.11 | 10.017/10.052/10.061 | 152.49/3.119 |
| Shape after | 99.499 | .0252 | 318.51 | 620.04 | 10.047/10.079/10.094 | 152.55/3.105 |

Reject the local 44852bb eight-row MXFP4 probe. It matched the
five synthetic digests but used 92 registers for both projections,
limiting both to five blocks per SM. Eager medians in µs were
821.572 / 850.472 / 822.225 and 821.530 / 850.622 / 822.142.
Keep four rows. No eight-row change enters the decoder.

Both 4096 and 8064 typed retrieval prompts passed on 39992b9
through EOS (17 and 18 generated tokens respectively). Intermediate
-loop and -shape builds had the short controls only.

### MXFP8 projection and writeback

42dbcfb adds cuda/mxfp8_project.cuh, adapted from the pinned MIT
spark.cu implementation via cuda/spark_mxfp8.cuh. The new file
retains the MIT notice. The raw FP32 path remains unchanged. For
dynamic projections keep the same activation conversion, E8M0
endpoints, 32 FMAs per group, scale FMA and XOR reduction. Round
once to BF16 at the final store. A second specialization shares
the activation vector between two independent rows when even.
The single-row path handles odd counts.

Use nano-mx8-base, nano-mx8-fused and nano-mx8-pair. Each compares
the checked projection on six matrix sizes and their odd tails with
the separate checked linear operation on the converted input followed
by checked rounding. All twelve matched bitwise in each run. This
isolates the writeback change. The two paths share FP8 decoding.
It does not establish independent model accuracy.

Synthetic SM120a medians in µs for 104 projections over disjoint
matrices, seven batches of 32 after warmup. These timings include
activation conversion and exclude model execution.

| Run | Base | Fused | Paired | Fused | Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1586.632 | 1479.824 | 1390.930 | 1479.825 | 1586.469 |
| 2 | 1586.441 | 1479.897 | 1390.795 | 1479.378 | 1586.740 |

cuobjdump reported 44 registers per thread for the original and
single-row variants and 58 for paired rows, all with zero local,
stack and shared bytes.

### Nano-100 ordinary experimental baseline

Keep this comparison point fixed for the 125 tok/s campaign.
Signed source 14fc5376e2d0d667fba05a357b343eb11033a25c,
tree d61c060cdf30860e931edc072dba6a28fccf55de.
Use the -fused targets only. The -project targets in the same source
enable two-row sharing and are a separate experiment.

Checkpoint mistralai/NemoChonk-Nano-95B-A7B-Preview at
001e8a39c5a0559a4da5683056bcc5547f0a2a18. Verified all nine
SHA-256 identities against config/mistral-nano-pins.json including
all four weight shards. Keep the weights external. The private
core-1 evidence directory nano-100-14fc537 contains a separate
source archive verified against all 2615 regular files in the build
tree, the exact four binaries, comparison binary, generated pins,
environment, build log, guarded commands, full captures, raw samples,
traffic and executor results, retrieval logs and Nsight report and
SQLite export. The archive SHA-256 is
`d3ffa364b30e0b54dc26989b445ddb91561de96081792af5f9542f5b32d1e3bb`.

Rebuild from the signed source on Linux x86-64, GCC 13.3.0,
CUDA 13.5.37, driver 620.70.10, Nsight Systems 2026.5.2.
Use the same isolated Make build with GPU visibility disabled.

```sh
p=.build/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-four-seed-shape-fused
CUDA_VISIBLE_DEVICES="" BACKEND=epoll make -j4 CUDA_ROOT=/usr/local/cuda-13.5 CUDA_ARCH=120a \
    "$p-benchmark" "$p-lane" "$p-executor" "$p-chat" nano-check audit-check generated-check
```

For execution retain the exclusive reservation and idle UUID guard.
One RTX PRO 6000 Blackwell Max-Q at 300 W, batch one. Compare with
39992b96c9e7de7568937cd7c70b38d89821fb92 without -fused on both
sides. Use the fixed 35-token field request and 31 generated IDs
including EOS, one cold and six warm samples per arm. Ordinary greedy
vector decoding without speculative steps or graph replay. Require
the same output SHA-256
`9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c`.
Check -lane with --five, --literal and --turns, executor lifecycle,
--traffic and timing independently. All 36 positions matched
the original vector captures byte for byte. Executor cancellation,
callback stop, repeat, release retry, traffic and timing passed.
Device storage remained 55,694,440,452 bytes.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Seed before | 99.675 | .0494 | 317.86 | 618.80 | 10.028/10.071/10.121 | 154.95/3.249 |
| Nano-100 | 100.915 | .0298 | 313.56 | 610.86 | 9.907/9.942/9.953 | 153.77/3.134 |
| Seed after | 99.777 | .0360 | 317.51 | 618.20 | 10.020/10.054/10.065 | 152.04/3.146 |

For the separate 180-step profile use
`python3 -B test/nano_timeline.py --split --four --project 1 warm`.
The same single-stream accounting as the RMS comparison gives the
following means. Count changes refer to device activities. Host
launch time (2.221 ms on Nano-100) overlaps the measured interval.

| Activity | Count/step | Seed ms | Nano-100 ms |
| --- | ---: | ---: | ---: |
| GDP input | 32 | 1.79372 | 1.79416 |
| RMS | 129 | 1.50663 | 1.50729 |
| MXFP8 GEMV | 104 | 1.36319 | 1.37414 |
| Vocabulary | 32 | 0.82567 | 0.82549 |
| Expert W1 and W2 | 56 | 0.78007 | 0.78064 |
| GDP convolution and update | 64 | 0.54456 | 0.54414 |
| Residual writes, mixes and broadcast | 174 | 0.68774 | 0.68737 |
| Other BF16 GEMV | 132 | 0.68667 | 0.68560 |
| Top-k and weighted sum | 56 | 0.28926 | 0.28924 |
| Row normalization | 16 | 0.20907 | 0.20867 |
| Sparse index, sort, softmax, values and status | 40 | 0.40353 | 0.40172 |
| Dynamic FP8 and scaled rounding | 248/144 | 0.25828 | 0.16893 |
| Square activations | 60 | 0.08183 | 0.08070 |
| Finite checks | 41 | 0.07097 | 0.07039 |
| Greedy selection | 2 | 0.00471 | 0.00471 |
| Copies and fills | 140 | 0.10065 | 0.10057 |
| Gap before API | 0 | 0.00624 | 0.00589 |
| Gap during API | 0 | 0.01492 | 0.01405 |
| Gap after API | 0 | 0.41595 | 0.38494 |
| Total | 1326/1222 | 10.04365 | 9.92865 |

Each step replaces 104 separately rounded projections with fused
stores. Eight separate rounding launches remain. The projection
itself took .01095 ms longer. Dynamic FP8 and rounding saved .08935 ms
and the three gap classes saved .03223 ms together. The 100.720
profiled tok/s run provides attribution separately from the warm
100.914578 tok/s median.

Both typed retrieval cases passed via test/nano_quality.py --recall-run
through EOS (4096 and 8064 prompt tokens, 17 and 18 generated).
The independent fifth-position discrepancy remains open. This
checkpoint records repeatable experimental performance on one field
request and the listed controls. It confers no production approval.

The private read-only snapshot has 32 entries in SHA256SUMS,
digest `a6ba2826e63052914a46481427bf6b8e80bd53c00a56cbe53317b1725e651c95`.
Verify the detached GPG signature with the trusted signing key
and check every entry before reuse. Check checkpoint.sha256 from
the external weights directory. Keep follow-on output separate.
The manifest covers the actual benchmark binary
`e4586bb60364912f879ac10f51457233c162808e71c51a7443bbfa4dc926dd6b`.

### Toward 125 tok/s, P0 and P1

At 14fc537 switch only the -fused suffix to -project and bracket
with the actual Nano-100 benchmark binary. Keep four-row MXFP4.
The two-row MXFP8 trial matched all 36 frozen trace positions,
the executor lifecycle and all timing and traffic checks. Same
device allocation and ordinary field methodology as Nano-100.
Both typed retrieval prompts passed through EOS at 4096 and 8064
prompt tokens with 17 and 18 generated tokens respectively.

| Build | Warm tok/s | SD | TTFT ms | Total ms | Interval p50/95/99 ms | Load/prepare s |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Frozen before | 100.895 | .0434 | 313.63 | 610.99 | 9.909/9.940/9.954 | 153.04/3.118 |
| Two-row MXFP8 | 102.108 | .0353 | 309.52 | 603.34 | 9.791/9.823/9.835 | 154.43/3.139 |
| Frozen after | 100.891 | .0330 | 313.61 | 610.98 | 9.909/9.949/9.955 | 153.34/3.101 |

Use --split --four --project 2 with the same timeline tool. Profiled
decode reached 101.872 tok/s. All 180 steps had 1222 activities,
including 104 projections and eight separate rounding calls.
Mean step time fell from 9.92865 to 9.81718 ms. MXFP8 projections
fell from 1.37414 to 1.26671 ms, accounting for .10743 ms of the
.11147 ms reduction. Reaching 125 from the primary unprofiled
measurement requires another 1.79 ms per step.

At a2df483 nano-mix-rms compares two separate operations with one
128-thread block that keeps the BF16-rounded mixture in shared
memory and reuses the ordered sum. All 64 synthetic mixtures
matched in each run, including zero and saturated gate cases.
Seven warm batches of 512 gave 11.5206 / 10.9896 / 11.5186 and
11.5170 / 10.9886 / 11.5161 µs. See the residual fusion results below.

### Remaining BF16 storage feasibility

A CPU scan of the pinned four shards used the existing
cuda/bf16_band_pack.cuh exception predicate over contiguous groups
of 256 words. Count four index bytes per group, plus 384 payload
bytes if every exponent is in [108, 124) and 512 otherwise.
The table excludes any additional allocation alignment or workspace.
It measures eligibility only. The existing checked packed GEMV has
a fixed input width of 3072. Different widths require explicit
extent checks, corresponding strides and operator qualification.

| Matrix, output × input | Count | Raw groups / total | Original bytes | Packed bytes |
| --- | ---: | ---: | ---: | ---: |
| GDP output 3072 × 1536 | 32 | 19923 / 589824 | 301989888 | 231401856 |
| Indexer coefficients 4 × 3072 | 8 | 51 / 384 | 196608 | 155520 |
| Indexer key 128 × 3072 | 8 | 655 / 12288 | 6291456 | 4851584 |
| Gate 512 × 3072 | 28 | 5441 / 172032 | 88080384 | 67444864 |
| Latent down 768 × 3072 | 28 | 8861 / 258048 | 132120576 | 101256832 |
| Latent up 3072 × 768 | 28 | 4933 / 258048 | 132120576 | 100754048 |
| Total | 132 | | 660799488 | 505864704 |

Estimated saving 147.76 MiB (23.45%). The 132 BF16 launches cost
.68500 ms on the paired MXFP8 profile. No proportional timing claim
follows from the storage scan. Start with the GDP output and compare
against the exact uncompressed kernel before changing storage policy.

### GDP output packing probe

On the paired MXFP8 trace, distinguish the two 768-block BF16
launches by their preceding kernel. Over 180 warm steps the 32
launches after ifn_gdp_update cost .23404 ms per step, the 28 after
ifn_rms_row cost .11780 ms. The GDP output alone accounts for
70,588,032 bytes of potential savings. Eliminating its full kernel
cost would cap the profiled rate at 104.35 tok/s with all other
durations held constant.

Build nano-bf16-short to compare 32 rotating 3072 × 1536 matrices
with the attributed raw BF16 kernel. This isolated trial uses the
existing verified append format, six groups per row and one raw group
every 30 groups (615 of 18432 per matrix). It checks rejection of
incorrect extents and misalignment, split append, capacity failure,
packed bytes, decoded words, unrounded FP32 and rounded BF16 outputs.
Keep the existing nano-bf16-band control at 18528 × 3072 and twelve
groups per row. Require both raw arms to be slower in two independent
guarded runs before considering a decoder storage change.

A local C++20 UBSan host simulation of the device arithmetic passed
one matrix of each shape, including comparison of each lane with
a direct traversal of the original BF16 data before shuffle. A
deliberate five-group stride instead of six failed at row one.
The host simulation substitutes CUDA intrinsics. See the native
checks below.

### Residual fusion and GDP output controls on SM120a

The signed db1eebc -project-mix diagnostic combines the mixture and
ordered RMS for 101 reads per step. The 28 other RMS calls stay separate.
Use the same Nano-100 checkpoint, RTX device and field request protocol
as above. Compare with the paired 14fc537 -project binary on each side.

| Warm median | Before | Fused | After |
| --- | ---: | ---: | ---: |
| Decode tok/s | 102.080 | 102.600 | 102.021 |
| TTFT ms | 309.64 | 307.92 | 309.71 |
| Total ms | 603.56 | 600.35 | 603.79 |

Fused inter-token p50/p95/p99 were 9.744/9.783/9.792 ms. Allocation
stayed at 55,694,440,452 bytes. The field digest, transfer counts,
executor checks and all three traces (36 positions) passed. Exact
retrieval through EOS passed at 4096 and 8064 prompt tokens with
17 and 18 generated IDs. Fifth ID remains 1682. This tests preservation
of the vector diagnostic only.

Over 180 warm steps, nano_timeline.py --split --four --project 2 --mix
measured 9.76719 ms per step against 9.81718 in the earlier paired
profile. Mixture and RMS time fell from 1.82238 to 1.80669 ms including
the remaining standalone RMS. Only 15.69 µs of the 49.99 µs difference
is directly attributable to those kernel times. Keep the target opt-in.

At 7719fee each of two guarded runs matched all 32 short matrices,
including pre-rounding sums. Seven warm medians per arm in µs per
projection gave 7.5989 / 6.3218 / 7.5982 and 7.5992 / 6.3198 / 7.5993.
The four wide controls matched in both runs and measured
71.2004 / 57.7155 / 71.2025 and 71.2123 / 57.7402 / 71.1989.

At 4444707 the -mix-short diagnostic reserves 2048 raw exceptions per
GDP output matrix. Admission must fail on overflow. Require exactly
64,749,568 fewer device bytes than db1eebc across 32 layers and the
same transfers, outputs and lifecycle checks. Add --short to the
timeline command to require 32 packed and 28 remaining raw projections
with grid width 768 per step. Compare with db1eebc on both sides.

The first 4444707 run stopped before writing a single trace row.
A CPU rescan confirmed 19,923 exceptions in total, but layer 70
alone requires 4,244. The second largest needs 789. The initial
budget was insufficient. Keep the overflow rejection and increase
the per-matrix allowance to 4,352. The new expected device saving
is 55,312,384 bytes including spare capacity. The last synthetic
matrix now exercises 4,244 exceptions and the exact-capacity and
short-capacity checks. Keep the original 7719fee timing separate.

### Packed GDP output results on SM120a

Signed d8b375c passed the revised 32-matrix fixture including the
outlier (9,437,184 raw bytes, 7,694,848 packed). Under the same
field protocol, compare the -mix-short candidate to the signed
db1eebc -mix benchmark on both sides.

| Warm median | Before | Packed | After |
| --- | ---: | ---: | ---: |
| Decode tok/s | 102.596 | 102.867 | 102.606 |
| Decode SD | .038 | .032 | .035 |
| TTFT ms | 307.86 | 307.06 | 307.89 |
| Total ms | 600.28 | 598.71 | 600.28 |

Candidate load and preparation took 154.28 and 3.11 seconds.
Inter-token p50/p95/p99 were 9.717/9.760/9.768 ms. The device
allocation was 55,639,128,068 bytes, exactly 55,312,384 fewer.
The field digest, both traffic phases and timing gate passed.
Executor cancellation, callback stop, repeat and release retry passed.
All 36 vector trace positions matched byte for byte. Typed retrieval
matched through EOS at 4096 and 8064 prompt tokens (17 and 18 IDs).
The fifth ID remains 1682. Independent numerical acceptance is open.

Over 180 warm steps the combined grid-768 projections fell from
.35253 to .31844 ms (.19974 packed and .11870 raw). Mean step time
fell from 9.76719 to 9.75222 ms. The rest of the profile cost about
19 µs more. No physical DRAM counters were collected. The 1.79733 ms
GDP inputs, 1.65062 ms fused reads and .82601 ms vocabulary projection
remain the largest individual kernel groups. Removing even the whole
fused read cost would leave 8.10160 ms at fixed other durations.
Reaching 125 tok/s requires improvements across multiple groups.
Both trials remain qualification-only. No graph replay or speculation.
