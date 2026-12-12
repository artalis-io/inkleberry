# CPU reference backend for Inkling 2 Mini

The roadmap covers an installable CPU inference
provider with scalar C11, x86-64 AVX2, and AArch64 NEON 128 execution. All
three support text prefill, singleton autoregressive decode, and fixed
cohorts of two independent requests. Scalar qualifies first. SIMD throughput
work follows scalar correctness. The existing CUDA provider and goldens are
the baseline for CUDA compatibility.

## Provider and backend boundary

| Owner | Contract |
| --- | --- |
| Shared host and model code | Verified safetensors mapping, tensor roles and logical dimensions, tokenizer, chat rendering, sampling and output filtering where the policy agrees. Reuse these contracts from the canonical source groups. |
| CPU provider | Its own installable module with the existing `ifn_infer_get_api` discovery symbol and a distinct backend identity. It owns CPU model/session handles, memory plans, capability reporting and request retirement. |
| CPU executor | Owns CPU weight views, FP32 history, recurrent state, scratch and forward execution. A private CPU operator table selects scalar, AVX2 or NEON for the whole prepared session. |
| CUDA provider and executor | Retain their current module, numerical profiles, CUDA arenas, kernels, streams and graphs. |
| Clients and serving | Embed through the public inference tables. A later serving configuration can explicitly select the CPU provider. Existing routing, HTTP adapters and cohort scheduling stay above inference. |

Today the model facade parses a CUDA device ordinal and the session defaults
to `fp8-graph`. `src/engine/` contains the CUDA-specific execution state.
Keep those implementations intact. Use a separate CPU provider and reuse
small, genuinely backend-neutral utilities where both providers already need
the same contract. The existing public ABI is the seam between CPU and CUDA.
There is no need for a cross-device operator table or a shared device arena.

Proposed source homes are `src/cpu/` for the executor and kernels and
`src/infer/cpu/` for provider composition. Use `config/sources.mk` for the
optional CPU build, with a CPU SDK/package target. A CPU-only build and
installed consumer must work without the NVIDIA SDK, driver or CUDA libraries.
A loader opens the desired provider explicitly. Prepared handles belong to
that provider instance and stay there for their full lifetime.

Expose a distinct CPU FP32 execution profile and report the resolved ISA.
An explicit scalar request stays scalar. An unsupported explicit SIMD request
returns a capability error. An optional automatic selection resolves once
during preparation and records the result. For AVX2, check both hardware and
OS vector-state support from baseline code. Compile SIMD in separate
translation units with target-specific flags and check the emitted baseline
binary for accidental SIMD dependencies. FMA changes rounding and needs its
own evidence if introduced. The first SIMD paths use the same FP32 policy
with independently qualified reduction order.

## Weights, mathematics and memory

- Use the existing pinned Inkling 2 Mini checkpoint and tokenizer. Validate
  the complete artifact identity, tensor roles, extents and scale metadata
  before execution. The checkpoint uses several tensor encodings. Inventory
  the actual NVFP4, MXFP8 and other roles from the checkpoint and shared model
  contracts before defining an unpacker.
- Unpack the original stored values to FP32 using explicit nibble order, block
  scale and outer-scale rules. Keep validated packed data mapped and immutable.
  Decode bounded tiles or selected expert rows into reusable CPU scratch.
  Whole-model FP32 expansion is neither an admission dependency nor an
  operator default. Build an independent small fixture for each source
  encoding, including signed zero and rejected nonfinite or malformed scales.
- Use FP32 activations, accumulators and K/V, with explicit rounding and
  reduction order in scalar C. Disable contraction and fast-math in that
  profile. Record the floating-point environment and check special handling
  for subnormals, infinities and NaNs at the applicable interfaces. Use an
  independent higher-precision fixture for dot products, normalization,
  softmax and other reductions. The scalar provider has FP32 execution
  semantics even when the fixture uses FP64.
- Model the full forward pass, including the verified position and masking
  rules, recurrent state, repeated layer visits, dense/controller projections,
  MoE routing and accumulation, and the LM head. Record exact index, routing
  order, and tie-breaking rules. A reference checkpoint loader or forward
  implementation must establish these from the artifact and model semantics.
- Independently budget mapped input, owned model/session memory, private
  lane state, scratch and peak allocations. Compute sizes with checked
  arithmetic before preparing the session or cohort. Report CPU allocations
  as host bytes; CPU device bytes are zero. Remain explicit about mapped pages
  and observed RSS because the host budget is not a measurement of both.
  Reject insufficient budgets before mutation, including in B=2.

## Prefill and decode

Define a token advance that takes a session lane, one declared token, and its
position. It returns logits and advances that lane's state under the provider
lease. Use this advance for scalar prefill and decode so a token has the same
state transition in either phase. Score prompt logits on demand for
qualification. Prefill handles actual causal and recurrent state through the
last prompt position; it must hand off exactly the state used for first decode.

A CPU cohort has two private lanes with independent history, recurrent
state, position, sampling state, output, cancellation and terminal result.
It shares immutable model weights and execution policy. Start with sequential
prefill and a fixed-cohort loop that advances each active lane. This qualifies
the B=2 lifecycle. It makes no grouped throughput claim. Include unequal
prompt lengths and an inactive lane in the first gate. Group shared
projections or expert work across lanes only after isolated reference
equivalence. Prioritize a correct grouped prefill and decode experiment after
the serial B=2 gate, with real input and occupancy measurements.

Negotiate the existing optional B=2 provider tables with a CPU-specific
execution profile. The public layouts already carry the profile as a byte
span. Current CUDA gates recognize MMA profile IDs; verify the CPU provider
and installed clients can compose through the public tables before changing
any serving selector. Reuse the existing caller ownership and cancellation
contract. A cancelled lane stops at a documented work boundary, publishes
one terminal outcome, and leaves the peer's state intact. Its input, result
and scratch remain valid until native retirement. Static cohort membership in
this milestone keeps rebind and refill out of the CPU executor. Preserve the
same arithmetic profile for a request regardless of cohort occupancy.

## Qualification

| Gate | Evidence required |
| --- | --- |
| Model and unpacking | Compare byte offsets, shapes, extents, logical orientation, exact unpacked values for hand-calculated fixtures, and independent checkpoint slice exports. |
| Scalar operators | Verify analytic fixtures and an independent FP64 or pinned external implementation. Include tails, unaligned data, edge contexts, tied expert scores, zero scales and rejection of invalid input. |
| Scalar model | Check teacher-forced states and logits on a pinned prompt/prefix grid. Compare real prefill to repeated token advance and test the prefill/decode boundary, recurrent state and MoE choices. Run semantic tasks separately. |
| AVX2 and NEON 128 | Qualify both against scalar and independent fixtures with operation-specific absolute/relative bounds, RMS where useful, and finite outputs. Select bounds and fixture coverage before looking at acceptance results. Test tails and baseline dispatch, including unsupported requests, on real x86-64 and AArch64. |
| Independent sequences | Compare singleton and B=2 lane-by-lane on identical inputs, across both lane orders, reused sessions, unequal lengths, one inactive lane, cancellation and budget/OOM faults. Repeat with deliberately different inputs so cross-lane contamination is detectable. |
| CUDA comparison | Feed the same teacher-forced tokens into both. Compare the first differing operator and top-token margins under the actual CUDA precision and layout. Preserve CUDA goldens and test results. |
| Installed artifact | Exercise existing C/C++ consumers, capability detection, actual competing backend loads, host-only dependency checks, ASan/UBSan, and thread/retirement tests. Validate failure, cancellation, reentry and deterministic run metadata before HTTP composition. |

Keep exact invariants for packing, token and lane positions, masks, and
ownership. For floating-point comparison, record the error budget for each
stage and identify the first failing operator. With a maximum per-logit error
of epsilon, a reference top-two gap exceeding twice epsilon should preserve the
top token. Investigate near-ties using teacher forcing before drawing
conclusions from natural generation. A different CUDA numerical profile may
produce different tokens. Native correctness requires both independent
arithmetic evidence and end-to-end task quality.

Report singleton and aggregate decode throughput, prefill throughput, p95
per-request token intervals, peak RSS and workload identity separately. Run
real prefixes and record the ISA, compiler flags, thread count/affinity,
model hashes and context. Count only live generated tokens in B=2 throughput.
The initial correctness gate has no minimum speedup. SIMD promotion requires
measured results against scalar on the same host. Grouped throughput claims
require actual shared execution and comparable latency/quality evidence.

## Implementation order

1. **CPU contracts and fixtures.** Inventory the pinned model and checkpoint
   encodings. Agree on per-operator reference budgets and define CPU build,
   capability and memory contracts.
2. **Scalar singleton.** Bring up the independent forward pass, real prefill,
   decode and an installed provider. Qualify against pinned checkpoints and
   independent references.
3. **Scalar B=2.** Qualify serial cohort ownership, prefill/decode consistency,
   batch plans, retirement and cancellation. Expose the optional batch tables.
4. **AVX2 and NEON 128.** Add each implementation independently, qualify
   operations and full model execution, then measure grouped work with
   frozen singleton and B=2 baselines.
5. **Serving and release.** Add explicit backend selection at the composition
   root with package receipts, lifecycle regressions and profile-specific
   performance evidence.

Packed CPU KV, strict scalar-order SIMD, vision, speculation, prefix reuse,
larger cohorts and dynamic admission are follow-up candidates. Start with
real batching evidence and a memory/performance profile before broadening
the first CPU release.

## Implementation evidence

The initial private CPU weight primitives decode NVFP4 (E2M1 with E4M3FN
block scales and an outer scale), MXFP8 (E4M3FN with E8M0 block scales),
and checkpoint BF16/F32. The pinned checkpoint header confirms NVFP4
for expert layers 0–19 and MXFP8 for layers 20–23. The CPU reference uses
a binary32 division for the outer scale, with a separate check for malformed
or non-finite metadata.

`make cpu-reference-check` runs hand-calculated format fixtures as part of
the host suite. On 12 December 2026, 64 actual expert blocks from both
projection banks and layers 0, 19, 20, and 23 matched an independent
Python calculation bit-for-bit on Linux x86-64 and AArch64. The sampled
checkpoint SHA-256 was
`65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
The scalar projection tests cover mapped expert row addressing, bounds
checks, and ordered FP32 dot products for BF16, NVFP4 and MXFP8. On the
same checkpoint, 32 complete expert row projections, spanning the
first and last experts and rows in each sampled bank, matched an
independent ordered FP32 calculation bit-for-bit on Linux x86-64
and AArch64.

The private scalar forward code now binds token embeddings, final
normalization and the LM head. It also implements the four-tap static
short convolution with caller-owned history for each lane and layer visit.
Synthetic checks compare RMS normalization and convolution with FP64
calculations, including history wraparound and failure without history
mutation. On both Linux architectures, the CPU code evaluated all 200,058
logical vocabulary rows using an embedding-derived test vector. Six
sampled readout values matched a separate ordered-FP32 checkpoint calculation
bit-for-bit. This directly exercises the embedding and readout stages.
The scalar token advance now runs local and global causal attention,
relative bias and sinks, static and dynamic short convolution, repeated-layer
controllers, top-eight MoE, and the final vocabulary readout. Prefill calls
the same advance as decode and can skip intermediate vocabulary projections.
Each cohort lane owns its own history. The scalar fixed-cohort loop advances
active requests serially and establishes the reference for future grouped work.

The separately installable CPU provider implements greedy token-ID input and
output on the v1 ABI and exposes the fixed-cohort v1 table. Session and batch
plans report separately owned heap allocations and zero device allocations.
Checkpoint mappings and thread stack are outside the heap budgets. Sampling,
text formatting, and tokenization can be composed by the caller. SIMD, HTTP
composition, cache reuse, vision, speculation, and incremental cohort tables
remain outside this qualification.

Use `make cpu-provider-model-check IFN_CPU_MODEL_DIR=/external/inkling-2-mini`
to run the installed-provider regression with the pinned checkpoint. A separate
numerical check captures four complete logits rows for two fixed prompts and a
teacher-forced continuation for each.

```sh
make cpu-reference-check
.build/cpu-projection --decoder \
  /external/inkling-2-mini/model-00001-of-00001.safetensors /external/scalar-logits.bin
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=/external/pinned-transformers/src /existing/torch-env/bin/python \
  tools/cpu_reference_logits.py --model /external/inkling-2-mini \
  --transformers /external/pinned-transformers --native /external/scalar-logits.bin
```

Against the clean Transformers revision
`b62646bbda836d467060b7e3d64028202079b77d`, the Spark scalar run
matched the greedy token in all four comparisons. The maximum absolute
logit error across the 800,232 values was `5.73e-5` and the largest
per-row RMS error was `1.63e-5`. The two independent short prompts
exercise initial prefill and continuation. Longer-context qualification
remains open.

The installed ABI consumer passed on Linux ARM64 (`spark-7468`) and x86-64
(`core`). On each host it reproduced the reference singleton token sequences
in B=2, verified independent cancellation and checked memory refusal before
preparing a second lane. The Spark executor test also compared all
200,058 logits bit-for-bit between independent singleton and cohort runs
for each decoded lane. It exercised an inactive lane, unequal prompt
lengths, and reset after an injected cancellation between layer visits.

## Sliding-window qualification

The model-backed driver uses public, synthetic field logs and the checkpoint's
tokenizer. It prefills 1,027 tokens for the long lane and 17 for its peer, then
feeds the next two fixture tokens to each lane under teacher forcing. Both
runs capture the same ten vocabulary rows. The long-lane captures include
positions 1,022 through 1,028 (zero-based), covering a partial local cache, a
full local cache, the first eviction, and continuation. In cohort mode the
short lane retires early. The singleton driver completes each lane independently.

Use a fresh output directory and keep the checkpoint external.

```sh
make -j4 inkleberry cpu-context-driver
python3 tools/cpu_context_fixture.py --cli ./inkleberry \
  --tokenizer "$MODEL/tokenizer.json" > "$WORK/tokens.txt"
for mode in singleton cohort; do
  /usr/bin/time -v .build/cpu-context "$mode" \
    "$MODEL/model-00001-of-00001.safetensors" "$WORK/tokens.txt" "$WORK/$mode.bin"
done
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$TRANSFORMERS/src" /existing/torch-env/bin/python \
  tools/cpu_context_reference.py capture --model "$MODEL" \
  --transformers "$TRANSFORMERS" --tokens "$WORK/tokens.txt" --output "$WORK/reference.bin"
python3 tools/cpu_context_reference.py compare --reference "$WORK/reference.bin" \
  --singleton "$WORK/singleton.bin" --cohort "$WORK/cohort.bin"
```

The numerical gate checks all logits against the pinned FP32 reference with
the short-case tolerances, requires all greedy decisions to agree, and
requires bitwise singleton/cohort equality on the same host. Record toolchain,
wall time and peak RSS for both native runs. The driver uses one scalar CPU
thread per process and can take hours. The fixture and captures also serve as
controls for future SIMD qualification.

## SIMD qualification

The opt-in `cpu-avx2-fp32-v1` and `cpu-neon-fp32-v1` profiles select a
private CPU operator table during session creation. ISA flags are scoped to
the corresponding translation unit. AVX2 checks CPU and OS vector support.
AArch64 Linux checks ASIMD in the OS capability word. A request or cohort
never changes profiles in response to its membership.

A short Spark profile of real checkpoint inference timed 18.93 seconds in
BF16 row projections, 40.45 seconds in NVFP4 expert projections, and 14.57
seconds in MXFP8 expert projections. The timings come from process CPU
clocks around the scalar row functions, with separate sampling used to
identify hot functions. The instrumentation adds overhead and the short run
does not measure long-context attention cost. BF16 widening and NVFP4
unpacking were chosen for the first vector kernels.

`make cpu-reference-check` compares SIMD and scalar arithmetic over BF16
encodings, unaligned rows and tails, and all NVFP4 byte and scale encodings
with selected outer scales. `make cpu-context-check` uses an independent
rolling-window calculation to check attention before and after a local
cache wraps. The fast test includes both a three-position window and a
seeded 1,024-position window. The model-backed provider test also takes an explicit profile.

```sh
make cpu-provider-model-check IFN_CPU_MODEL_DIR="$MODEL" \
  IFN_CPU_TEST_PROFILE=cpu-avx2-fp32-v1
```

Use `cpu-neon-fp32-v1` on ARM64. For complete-vocabulary comparisons,
`cpu-projection --decoder` takes the checkpoint, output file and optional
profile. Compare the scalar and SIMD files on the same host with `cmp`.
The long-context driver accepts the profile after its logits output path.

In the short checkpoint run all four captured logits rows were bit-identical
to scalar on the same host for both SIMD profiles. The installed-provider
B=2 tests passed with both profiles, including cancellation and budget
refusal. One diagnostic timing on each host gave these process user times
for the short capture workload.

| Host and profile | Scalar | SIMD |
| --- | ---: | ---: |
| `core` x86-64, AVX2 | 186.25 s | 47.06 s |
| `spark-7468` ARM64, NEON | 70.84 s | 53.82 s |

The short tests, native MSVC and clang-cl host checks, and focused Linux
sanitizer runs cover the vector kernels and the unchanged CPU provider ABI.
The diagnostic timings include short singleton and cohort probes. They
are single runs and should not be read as sustained throughput.

For a separate ISA's long capture, pass `--native` to the comparison
tool without a peer. This checks against the reference without making a
bitwise cross-architecture claim. Pass `--peer` for two captures that are
expected to be bit-identical.

## Long-context results

The 1,027-token prompt and its 17-token peer completed both continuation
steps on the pinned Inkling 2 Mini checkpoint. All ten greedy decisions
matched the pinned Transformers FP32 reference. The Spark scalar singleton,
scalar cohort and NEON cohort produced identical capture hashes across
2,000,580 logits. AVX2 also passed the independent reference comparison.

| Host and execution | Wall time | Peak process RSS | Maximum absolute error | Maximum per-row RMS error |
| --- | ---: | ---: | ---: | ---: |
| `spark-7468` scalar singleton | 1:44:40 | 15.42 GiB | 2.6572e-4 | 1.1380e-4 |
| `spark-7468` scalar B=2 | 1:47:31 | 15.34 GiB | 2.6572e-4 | 1.1380e-4 |
| `spark-7468` NEON B=2 | 1:23:55 | 15.44 GiB | 2.6572e-4 | 1.1380e-4 |
| `core` AVX2 B=2 | 1:15:12 | 15.61 GiB | 1.6379e-4 | 7.6396e-5 |

These are single real-model qualification runs. Each native process used
one CPU thread. Runs overlapped on Spark and RSS includes pages from the
shared checkpoint mapping. The independent eager reference used eight
CPU threads. The native toolchain on both hosts was GCC 13.3 with
`-O2 -fno-fast-math -ffp-contract=off`. The two scalar runs used the
frozen executor from `fd2f0e1`.

Token fixture SHA-256
`62c7353e0148358a3720ae0a81a75460613833916db01c37afad4ea772af39b7`.
The shared Spark capture SHA-256 was
`e34644f976c00c1c1455b564df0f74f6cdb04c3d8bb1cb783344c05697e11a14`.

## Related contracts

[Provider ABI](../inference-abi.md) · [Provider B=2](../provider-batching.md) ·
[Source ownership](../project-structure.md) ·
[Numerical qualification](architecture-and-numerical-consistency.md)
