# Complete vision encoder — private V1 candidate

**Status: the explicit FP32 profile passed 13/13 encoder cases on the RTX.
The original BF16 profile remains 5/13.**
The encoder remains private and opt-in. There is no public image provider or HTTP
endpoint, no deployment, no image-cap promotion and no change to default text
execution. Both profiles retain their frozen feature gates; no BF16 goldens were replaced.

## Implementation

`src/engine/engine_vision_encoder.c` composes the existing patch owner, all 23
vision blocks and the merger/projector. Preparation validates all 422 original
BF16 tensors and copies them into owned storage. The mapping is not borrowed
after preparation, including failed preparation. Device allocations are fixed;
runs allocate no library-owned memory. All layers share one context, stream,
cuBLAS handle, checked block arena and retirement path.

Every layer selects its own 18 original tensors and consumes the preceding GPU
output. The merger skips the single class token and views the already cell-major
patch states as N×4096, with no host round trip or new shuffle. Two bias-free
projections and the existing exact GELU produce N×2304 BF16 features. Projector
intermediates reuse the block scratch; only the final feature buffer extends the
arena. No final normalization or extra text scaling is inserted.

The previously qualified block CUDA operators are an immutable byte prefix of
`cuda/vision_block.cu`; `test/fixtures/vision-kernel-prefix.json` enforces this.
Projector entry points append to that file and reuse its GELU kernel. The additive
BF16 implementation added three bridge functions; with the separate FP32 entries,
the internal bridge has 82 prototypes, 10 records and 105 independent layout checks.
The [standalone Small FP32 comparison](design/small-vision-contract.md) uses a
separate 4608-wide output. The Mini results below apply only to Mini.
Public ABI, quantization, decoder mathematics, Keel and serving policy are unchanged.

Cancellation is polled between synchronized operators/attention tiles. Partial
encoder features are never readable. Backend failures poison execution; unknown
physical completion retains all resources for close retry. A diagnostic trace
borrows synchronized host staging until callback return; trace errors also prevent
publication. Tracing is absent from ordinary measured runs. No new scheduler,
execution thread or process-global device owner is introduced.

`ifn_vision_encoder_forward` is the same production loop with a private checkpoint
entry used by diagnosis. It is not a second forward implementation or public
feature-input API. The extraction reproduced all 364 existing complete captures
byte-for-byte. The existing single-block path reproduced its 120 frozen captures.

## Executed BF16 qualification — 10 December 2026

RTX PRO 6000 Blackwell Max-Q, sm_120a; CUDA 13.5.37; driver 620.70.10. The checkpoint
is `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`; pinned Transformers source is
`2ee140de2a64a4fcfc9a31a1f8d81422c9343ba7`. CPU reference: Python 3.12.3, Torch
2.13.0, NumPy 2.3.5, safetensors 0.8.0. All model bytes and bulk captures remain
external. The machine-readable [report](validation/vision-encoder-2026-12-10.json)
records exact source revisions and evidence hashes.

| Gate | Result |
| --- | --- |
| Native complete execution | 13/13 images; 422 weight identities; 364 boundary captures |
| CPU preprocessing correspondence | Bit-exact canonical FP32 input for all 13 images |
| Repetition | Five measured repeats per image; exact feature hashes |
| Cancellation / recovery | Mid-encoder cancellation hides features; recovery and intervening shape changes reproduce the original output |
| Same-input layer comparisons | 299/299 passed the retained 0.3% RMSE / cosine budget |
| Projector | 26/26 FP64 original-weight projection bounds, 13 GELU checks and 13 exact class-exclusion/layout checks passed |
| CUDA memory safety | Largest 8193-position complete encoder: memcheck 0 errors / 0 leaked bytes; complete small encoder: initcheck 0 errors; racecheck 0 errors, warnings or hazards |
| Host ownership | Mock faults, cancellation at every pipeline boundary, failed traces, poisoned execution and retained close; focused Linux ASan/UBSan passed |
| Existing text / block path | Frozen block outputs unchanged; separate before/after text controls retained four golden checks each; no complete encoder/decoder worker integration claim |
| Full CPU feature parity | **Failed: 8/13 images** exceed the frozen 1% row-RMSE / cosine gate |
| Same-device Transformers BF16 parity | **Failed: the same 8/13 images** under the same budgets |

The final-feature failures are cases 0, 2–7 and 12: tiny/odd/narrow images and the
public repository logo. Ordinary generated 64/256/1024/2048-token grids passed.
The logo's worst row differs by 20.08% from CPU BF16 and 11.05% from CUDA BF16.
These are worst individual feature rows, not whole-image task error rates.

The CPU encoder exactly reproduces the frozen V0 41×41 projector export. Its
repeat is bit-exact. Thus the original reference was not silently changed.

### Diagnosing the numerical failure

All local layer/operator budgets pass, but local agreement does not imply a bound
on 23-layer composition. Replaying progressively later CPU checkpoints through
the identical GPU loop reduces final drift. Isolating the last projector yields
much smaller differences. This supports accumulated rounding sensitivity rather
than an identified wrong tensor binding; it is not a proof of task quality.

Independent controls demonstrate substantial reference sensitivity:

- Disabling only CPU MKLDNN changes the logo's worst feature row by 14.98%.
- Pinned Transformers CPU versus CUDA BF16 changes that row by 18.07%.
- Native, CPU BF16 and CUDA BF16 all differ from higher-precision controls; no
  implementation is uniformly closest across both diagnostic images.
- FP64 CPU and strict FP32 CUDA controls preserve BF16 input/weights exactly but
  remove intermediate BF16 rounding. Reference FP32 position/RoPE helpers remain.
  They are diagnostic controls, not replacement goldens or a new accepted profile.

The original and vectorized FP64 metric reductions agree within 2.23e-16 on all
composed results. The vectorized grader avoids millions of Python-object
allocations; it does not change budgets or remove the failed verdict.

No BF16 rounding imitation, kernel rewrite, relaxed threshold or replacement
reference is adopted here. The candidate must not be called fully qualified.
The next decision is an explicit numerical/visual-task acceptance contract;
image-conditioned decoder semantics and held-out visual tasks remain untested.

### Measured encoder execution

One prepared owner, one warmup, five timed repetitions; synchronous canonical-pixel
encoder call only. CPU image preprocessing, preparation/upload, trace/D2H and
text decoding are excluded. This is not HTTP TTFT or queued-text latency.

| Image tokens | Median ms |
| ---: | ---: |
| 1 | 7.06 |
| 4 | 7.44 |
| 64 | 30.07 |
| 256 | 103.61 |
| 512 (public logo) | 207.65 |
| 1024 | 447.60 |
| 2048 | 1051.74 |

Maximum sampled device allocation for the 2048-token prepared owner was 1822 MiB.
Sampling can miss transients and excludes decoder/KV state. The earlier workspace
planner is not this diagnostic arena's complete reservation. No shipping image
cap or resource limit is selected. Legacy block A/B medians changed −1.44% and
+0.89% at the measured small/large geometries; this is not a new text benchmark.

## Reproduction and operational evidence

```sh
make vision-encoder-owner-check vision-encoder-qualification-check
make CUDA_ARCH=120a .build/vision-encoder-native .build/vision-encoder-replay .build/abi-probe
# All model-backed clients must run under tools/run_cuda_smoke.py on an approved idle GPU.
# Full probe: CHECKPOINT INPUT_DIRECTORY NEW_EMPTY_OUTPUT
# Safety-only subset: append --memory-only CASE_INDEX
```

The offline exporter and comparator accept explicit checkpoint, pinned source,
V0 inventory and output paths. The exporter also accepts the pinned public
`logo-small.png` via `--logo`; it is not a private/customer fixture. The checker
requires original canonical inputs, complete receipts, every weight identity and
all boundary hashes. A failed gate returns nonzero and preserves its report.

Use the explicit CUDA 13.5 Compute Sanitizer binary
`/usr/local/cuda-13.5/compute-sanitizer/compute-sanitizer`, with `--error-exitcode 86`.
The old system-PATH tool is unsuitable, as documented in the preceding scale gate.

Raw inputs, original references, all native traces, checkpoint replays, precision
controls and exact guarded commands remain at
`core:/data/scratch/ifn-vision-complete-20261210/`. Scalar/controller evidence is
copied to `~/artalis.io/data/ifn-vision-complete-20261210/`. The first run's final
handoff invocation incorrectly supplied native features to a deliberately
fixed-reference client; it rejected the hash before inference. That pin was
preserved, and corrected control invocations passed in `retry-02/`.

All service pauses used hsctl after checking the vLLM queue was empty, with
restoration in `finally`. The CUDA-reference process's nonzero exit is its failed
parity gate, not a CUDA crash. No driver, package, service configuration, gateway,
SSH or production application configuration was changed.

Final restoration completed at **2026-12-09 23:41:02 UTC**: HTTP 200 on port 8086,
active/running, `NRestarts=0`, original 87,286/87,310 MiB GPU allocations. All three
reservations restored successfully. Host/install/contract, lint, reference-free
and deterministic extracted-release checks passed. MSVC CI identified const
qualification warnings in pointer-array `memcpy`; explicit pointer assignments
replace those copies without changing values or arithmetic. Hosted CI reruns
that portability fix independently of the still-failed numerical gate.

## Follow-up: unchanged 13-image gate

The [follow-up report](validation/vision-parity-2026-12-10.json) preserves the
failed gate. No production numerical change was adopted. Native source and
frozen policies/goldens remain unchanged; new code is diagnostic/test tooling.

| Complete comparison against pinned CPU BF16 | Passed images |
| --- | ---: |
| Original native encoder | 5/13 |
| Pinned Transformers CUDA BF16 | 5/13 |
| Native with explicit pedantic cuBLAS accumulation | 5/13 |
| Pedantic accumulation plus CPU-style layernorm affine ordering | 5/13 |

Both experimental native variants completed all execution/lifecycle checks but
failed the same final-feature cases. Pedantic accumulation raised the largest
image's median from about 1.05 s to 15.26 s; it is not a shipping fix.

A paired probe fed **54 blocks** the exact pinned CPU checkpoint at their input
and captured all 15 operators (**810 comparisons**). Residual/layer-scale
operations were bit-exact. The largest paired operator relative RMSE was
0.000376, below the existing local 0.003 budget. These comparisons do not prove
23-layer composition or semantic quality. The first 1×1 image Q discrepancy is
near a BF16 rounding midpoint: native −1.15625, CPU −1.1640625, independent FP64
−1.1601561531133484. Native is closer in that example. Across all differing
projection elements in this probe, CPU was closer in 54,292, native in 5,778,
and one was tied. Neither implementation is an exact-arithmetic oracle.

An additional independent control computes linear/normalization/GELU/attention
operations in FP64 but **retains every BF16 tensor boundary**, original model
bytes and reference FP32 position/RoPE helpers. It also exceeds the original
feature budget on diagnostic cases 0, 2, 7 and 12 (worst row RMSE respectively
1.47%, 2.11%, 7.54%, 15.33%). This is different from the earlier all-FP64-activation
control, which removed those BF16 boundaries. Neither is a replacement golden.
The maintained control reproduced the exploratory control's four outputs exactly.

The evidence does not establish a native defect whose correction will make the
CPU BF16 gate pass. It also does not prove that exact CPU compatibility is
impossible. Continuing requires distinguishing implementation-specific CPU BF16
compatibility from an independently qualified higher-precision profile. The
current gate remains failed while that numerical contract is reviewed.

### Repeating the new diagnosis

`vision-encoder-replay` retains the earlier checkpoint mode and adds
`--operators` for diagnostic cases 0, 2, 7 and 12. It reuses the actual prepared
owner and forward implementation; it is not a second encoder. Each output folder
must be newly created. It captures all 23 blocks, each starting from the CPU
checkpoint, and cannot produce a complete-encoder qualification receipt.

```sh
# On an explicitly reserved idle device, after the normal build:
# REF is the unchanged complete CPU reference; RUN is a new external evidence root.
for case in 0 2 7 12; do
  mkdir "$RUN/operators-$case"
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
    .build/vision-encoder-replay "$CHECKPOINT/model-00001-of-00001.safetensors" \
    "$REF" "$case" "$RUN/operators-$case" --operators
done
"$REFERENCE_PYTHON" tools/vision_encoder_operators.py \
  --transformers-source "$TRANSFORMERS_SOURCE" --checkpoint "$CHECKPOINT" \
  --v0 "$V0" --reference "$REF" --native "$RUN" --output "$RUN/operators.json"
"$REFERENCE_PYTHON" tools/vision_encoder_precision.py \
  --transformers-source "$TRANSFORMERS_SOURCE" --checkpoint "$CHECKPOINT" \
  --v0 "$V0" --reference "$REF" --native "$ORIGINAL_NATIVE" \
  --mode bf16-operators --cases 0 2 7 12 --output "$RUN/rounded"
```

The reference Python/PYTHONPATH are the pinned environment above. Both Python
commands are offline CPU diagnostics; they cannot qualify/promote an encoder.
`--mode bf16-linear` isolates FP64 linear operations; the default precision-tool
mode preserves the earlier FP64-activation control. Native client output now
explicitly labels its passes as lifecycle checks, with parity checked separately.

New bulk artifacts and exact experimental sources/commands remain at
`core:/data/scratch/ifn-vision-parity-20261210/`; scalar evidence is copied to
`~/artalis.io/data/ifn-vision-parity-20261210/`. Two cuBLAS/kernel-order experiments
were external copies, not changes to maintained CUDA files. The first exploratory
FP64 script completed its linear cases but rejected a function assigned to a
PyTorch child module; a proper module wrapper and the maintained tool completed
the all-operator control. The failed attempt is retained.

The empty-queue hsctl reservation was restored at **2026-12-10 01:12:32 UTC**:
HTTP 200, active/running, zero restarts, original 87,286/87,310 MiB GPU allocations.
No service configurations, driver settings, original references or model payloads were modified.

Host/install/contract checks, focused owner/qualification tests, lint,
reference-free checks and deterministic extracted-release checks passed after
the diagnostic additions. No experimental CUDA change was adopted, and no new
GPU sanitizer or text-GPU campaign is claimed for those rejected variants.

## Explicit FP32 profile — 13/13 encoder cases passed

The separately selected `IFN_VISION_FP32` profile is private and is immutable for
an owner's lifetime. `ifn_vision_patch_create` still selects BF16; FP32 requires
`ifn_vision_patch_create_profile` with a matching backend. A mismatched backend
fails before allocation. The same checked owner, block loop, cancellation,
synchronization and retained-retirement path serves both profiles.

All 422 original BF16 weight tensors are lifted exactly to owned FP32 during
preparation. Canonical pixels are FP32 without a BF16 truncation. All patch,
normalization, attention-score/probability, block, merger and final feature
storage is FP32. Outputs are N×2304 FP32; any future BF16 decoder conversion is
an explicit later handoff, not part of this encoder. FP32 uses separate CUDA
entry points with strict FP32 cuBLAS accumulation, no TF32, no fast math and no
FMA contraction in the vision operators. The frozen BF16 CUDA files are unchanged.

The FP32 policy is pinned separately in
`test/fixtures/vision-encoder-fp32-policy.json` before native execution. It retains
the 1% final-row RMSE and 0.99995 cosine limits. Its CPU reference uses the pinned
Transformers revision/environment and original checkpoint bytes, lifted to FP32,
with highest FP32 matmul precision. It consumes the same canonical FP32 images.
References and receipts are explicitly typed; BF16/FP32 receipts cannot be mixed.
The original BF16 gate remains failed and is not replaced by this qualification.

The native client selects FP32 with `--fp32`; the reference exporter also requires
`--fp32`. `tools/compare_vision_encoder_fp32.py` checks all 364 boundary captures,
original tensor hashes, the frozen policy hash, final rows, FP64 projector bounds,
GELU and exact class-exclusion layout. This is not a public image-serving feature.

### FP32 qualification evidence

The [machine-readable FP32 report](validation/vision-fp32-2026-12-10.json) records
all 13 image results and exact source/executable/reference identities. The same
pinned checkpoint, Transformers revision, CPU environment, images and final-row
limits are used under the explicitly different FP32 contract.

- **13/13 final feature gates passed**; worst row RMSE 0.00003255 (0.003255%),
  minimum row cosine 0.99999999951. Limits remain 0.01 and 0.99995.
- All **364** boundary comparisons passed their aggregate budget. All 26 FP64
  projector bounds, 13 GELU checks and 13 exact class-exclusion checks passed.
- Two independent reference exports reproduced all **390** artifact hashes.
  The reference receipt binds the frozen FP32 policy SHA256; the checked-in
  `test/fixtures/vision-encoder-fp32-reference.json` pins that exact receipt.
  Substituted references fail even if their claimed profile matches. The
  stricter pinned-receipt checker reproduced the identical 13/13 report.
- Five repeated native executions per image were bit-exact. Cancellation hides
  partial features, recovery and intervening shape changes reproduce the output.
- Largest-geometry memcheck: zero errors and zero leaked allocations/bytes;
  small complete-encoder initcheck: zero errors; racecheck: zero hazards/warnings.
- Linux ASan/UBSan exercised both profile owners, exact BF16→FP32 conversion,
  nonfinite-weight rejection, backend/profile mismatch, cancellation/trace faults,
  profile-dependent read sizes and retained cleanup.
- All **364 BF16 captures** remained bit-exact after the shared host changes.
  Before/after frozen-reference decoder controls each retained four golden checks.
  Native FP32 feature injection into the decoder is still unqualified.

| Image tokens | Median FP32 encoder ms |
| ---: | ---: |
| 1 | 7.92 |
| 4 | 9.36 |
| 64 | 51.15 |
| 256 | 146.96 |
| 512 (public logo) | 305.98 |
| 1024 | 641.49 |
| 2048 | 1429.32 |

Timings exclude preparation/upload, CPU preprocessing, trace/D2H and decoding.
One prepared owner, one warmup, five timed repetitions per image; the full report
contains all samples. Maximum sampled allocation was **2840 MiB**, excluding the
separate sanitizer run and any decoder/KV reservation. This is not HTTP latency,
queued-text responsiveness or a shipping image-cap decision.

The explicitly selected native command is:

```sh
python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  .build/vision-encoder-native "$CHECKPOINT/model-00001-of-00001.safetensors" \
  "$FP32_REF" "$NEW_NATIVE_OUTPUT" --fp32
"$REFERENCE_PYTHON" tools/compare_vision_encoder_fp32.py \
  --transformers-source "$TRANSFORMERS_SOURCE" --checkpoint "$CHECKPOINT" \
  --v0 "$V0" --reference "$FP32_REF" --native "$NEW_NATIVE_OUTPUT" \
  --output "$NEW_QUALIFICATION_REPORT"
```

Generate `FP32_REF` using the existing complete exporter with `--fp32` and a new
output directory. Unchanged BF16 references cannot satisfy this profile check.
All bulk captures remain external at
`core:/data/scratch/ifn-vision-fp32-20261210/`; scalar evidence is copied to
`~/artalis.io/data/ifn-vision-fp32-20261210/`. The source files used for native and
reference execution match the recorded implementation commit exactly.

The hsctl-controlled reservation finished successfully at **2026-12-10 05:45:53
UTC**. Independent follow-up verified HTTP 200 on 8086, active/running, zero
restarts and the original 87,286/87,310 MiB allocations on both cards. All model
and bulk evidence stays outside Git. No public image endpoint was enabled.

Host/install/contract, lint, focused Linux ownership ASan/UBSan and deterministic
extracted-release checks passed. One hosted HTTP test assumed a completed
response implied physical retirement and saw 429 under TSan; a separate test-only
commit now uses the existing quiescence wait before its independent disconnect
probe. Ten real-socket repetitions passed without changing serving or Keel code.
Hosted CI reruns that synchronization fix separately from the passed GPU profile.

To repeat qualification, preserve the original reference receipt and vectors (or
reproduce their exact pin in the matching reference environment). A different
reference export requires an explicit reviewed pin update; the qualifier has no
bypass flag. Both hosted TSan jobs passed on the retirement-wait fix revision.
