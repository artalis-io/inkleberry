# Reference-feature decoder handoff qualification

This diagnostic qualifies the existing decoder before implementing a native
vision encoder. It does not enable image requests, change kernels or add a
public embedding override. V1 remains gated on a real reserved-RTX run and
numerical review against the pinned reference.

## Native probe

`test/vision_handoff.c` uses the existing `IFN_TEST_NUMERICS` hooks compiled into
**test-only** forward/prefill objects. Production archives keep their original
embedding behavior. The probe:

1. Checks the exact V0 `[4,2304]` BF16 feature file and its frozen SHA256.
2. Loads one model/session and checks an externally supplied **existing** text
   golden. It never generates a replacement golden to make this test pass.
3. Injects the four feature rows after text embedding normalization, without
   another normalization, in two 2,065-token synthetic prompts. The spans begin
   at 2,047 (crossing the 2,048-token prefill boundary) and 2,061 (ending at the
   final prompt token, including the scalar tail).
4. Requires each feature row exactly once and verifies the actual bulk/chunk/
   scalar paths. Captures selected post-injection embeddings and final decoder
   norms, then full logits for teacher-forced tokens `[40,12,309,17]`.
5. Retires the test attachment and checks the same existing text golden after
   each image case on the same loaded session. Only normal public reset is used;
   no worker restart or extra state repair is allowed.
6. Publishes `native.json` only after successful checks and resource cleanup.
   Failed runs/partial captures are never qualification evidence. Require the
   guarded process to exit zero, not merely a receipt file to exist.

The golden file is whitespace-separated decimal integers:

```text
WEIGHT_MODE KV_FORMAT PROMPT_COUNT EXPECTED_COUNT
<PROMPT_COUNT existing prompt IDs>
<EXPECTED_COUNT existing expected generation IDs>
```

Modes: `0` is source-mixed `exact`, `2` is NVFP4; KV `0` is BF16, `1` is FP8.
The recorded golden must match the pinned checkpoint, native numerical profile,
greedy generation (seed 42), no graphs, no MTP/speculation/lookup, and source
revision compatibility. Counts are bounded to 4,096 prompt and 64 output tokens.
Preserve the original golden/manifest; record their hashes alongside the launch.
Do not silently substitute a golden from another device/profile or shorten it
after a mismatch. A matching fresh baseline alone is not an existing golden.

```sh
make -j4 CUDA_ARCH=120a .build/vision-handoff
mkdir /external/new-native-handoff
INKLEBERRY_TEST_GPU_UUID="$RESERVED_RTX_UUID" \
  INKLEBERRY_TEST_TIMEOUT_SECONDS=900 \
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  .build/vision-handoff /external/pinned-checkpoint \
  /external/reference-03/projector-41x41-rgb.bf16 \
  /external/approved-existing-golden.txt /external/new-native-handoff
```

The output directory must be new and empty; preserve interrupted runs and use a
new directory for each retry. GPU compilation requires no device reservation;
model execution does. Never bypass the UUID/idle guard to run beside an existing
inference workload. Record source/binary/checkpoint/golden hashes, driver and CUDA
versions, exact launch command, process exit status and device identity before
considering the run evidence. Reuse existing qualification provenance tools.

## Independent reference and comparison

`tools/vision_handoff_reference.py` loads the V0-pinned Transformers/checkpoint
**offline on CPU**, using its original BF16 conversion. It requires a successful
native receipt and at least 192 GiB currently available RAM to avoid disturbing
other workloads during model expansion. It uses eight CPU threads. It never
runs the vision encoder: the frozen projector rows are inserted through a
reference embedding forward hook after normalization. The same chunk boundaries,
positions and teacher-forced tokens are used. Reference captures are checksummed.

```sh
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  /external/reference/python -B tools/vision_handoff_reference.py \
  --transformers-source /external/transformers-2ee140de \
  --checkpoint /external/pinned-checkpoint \
  --features /external/reference-03/projector-41x41-rgb.bf16 \
  --native /external/new-native-handoff --output /external/new-reference-handoff
python3 tools/compare_vision_handoff.py \
  --native /external/new-native-handoff --reference /external/new-reference-handoff \
  --features /external/reference-03/projector-41x41-rgb.bf16 \
  --output /external/new-comparison.json
```

The grader rejects missing/extra rows, changed reference files, nonfinite values,
wrong vector lengths, incomplete receipts and altered/renormalized image rows.
All 72 captures must be present. It reports per-row RMSE, relative RMSE, maximum
absolute error and logit top-1 indices. Structural success **does not** promote V1.
The BF16 reference is not quantization-matched to the native mixed expert/dense
formats or FP8 KV. Differences need profile-aware review and, where necessary,
first-divergence analysis using the established numerical tooling. Do not invent
or tune acceptance tolerances after seeing a failing run, change kernels/goldens,
or count finite but unrelated logits as fidelity evidence.

## Current evidence

- Passed: native diagnostic host compilation, CPU placement schedules (including
  real chunk/scalar boundaries, failed copy and duplicate injection), and eight
  dependency-free grader/schedule regressions. These reject renormalization,
  missing final-position captures, altered reference states, NaN logits and
  incomplete golden evidence; zero-error fixtures still report pending review.
- Passed: CUDA `sm_120a` diagnostic build/link on `core`; no model executed.
- Pending: guarded RTX execution with an approved existing golden, full reference
  decoder collection and numerical comparison. Both RTX cards remain occupied
  by the pre-existing vLLM workload. Service interruption requires authorization.
- Passed: full local `make -j4 check install-check install-contract-check`, lint,
  focused ASan/UBSan placement tests, eight Python grader/schedule regressions,
  source packaging and package-policy tests. No production runtime was changed.
- Pending: full hosted CI on this follow-up. V0's CI is separate evidence.

```sh
make vision-handoff-host-check
```

Reference collection and native execution are explicitly unexecuted at this
stage. No native encoder, production service or inference math has changed.
