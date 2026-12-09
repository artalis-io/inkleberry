# First-stage vision composition contract

This is a candidate **validation contract**, not a new inference profile or a
change to native arithmetic. The old pointwise comparison and failed evidence
remain unchanged. Passing this check does not enable vision or automatically
approve the next encoder milestone.

## Why a separate contract

The original two-ULP test was applied to the composed result as if each output
had only local rounding error. It fails under cancellation: a one-ULP difference
in a valid patch projection can become several ULPs at a smaller embedding value.
Increasing the allowed ULP count would conceal this problem rather than check
which operation produced it.

The candidate instead checks every dependency:

1. Require the existing 32 matched-input operator checks, with all original
   thresholds and the independent FP64 patch-dot bound unchanged.
2. Require the original composed aggregate relative-RMSE/cosine limits for all
   captures, exact packing and the original class token.
3. Export original positional values directly from the pinned CPU implementation,
   independently of native projections. Require the exact BF16 result of adding
   each certified native projection to its positional value, including the FP32
   addition and final BF16 rounding boundary.
4. Check normalization against an independently derived FP32 enclosure using the
   observed, already-verified embedding and original norm weights/biases. Do not
   copy the CUDA reduction implementation into an oracle.
5. Re-run the legacy comparator and preserve its separate verdict. Only its known
   pointwise BF16 rejection can coexist with candidate success; malformed data,
   nonfinite values, changed identities and other failed gates remain fatal.

Native intermediates are used downstream only after their upstream check passes.
The independent original-weight patch-dot calculation anchors the chain; position
data is exported without reading native captures. This prevents a shared upstream
error from being accepted merely because a same-input replay agrees downstream.

The reference exporter explicitly requires `--composition-data`, rejects combining
it with native-operand replay, verifies the frozen 422-role inventory and six
weight hashes, and requires the V0 Python/Torch/NumPy/safetensors versions.
Original captures and references are not overwritten. Original norm bytes are
hash-bound to the native weight identities. The contract binds the current
vision-kernel source hash; edits require derivation/review again.

## Normalization bound

For each 1024-element BF16 input row, let `u=2^-24` and
`gamma(k)=k*u/(1-k*u)`. Four serial additions followed by eight tree levels give a
reduction depth of at most 12 in the current kernel. This is a depth bound, not a
replay of its thread/lane reduction order.

Compute the independent binary64 mean with `fsum`. The FP32 mean error is enclosed
using `gamma(12)` times mean absolute input. Add `gamma(1024,2^-53)` for the
independent host sums and explicit gradual-underflow terms. Form outward FP32
intervals for each centered value and square. Bound their nonnegative sum by the
same reduction depth, divide by 1024, and add the actual FP32 epsilon literal.

Propagate outward intervals through precise square root, reciprocal, scale and
bias, rounding at each FP32 boundary. Finally round both endpoints to BF16 using
round-to-nearest-even; the native result must lie between them. Binary64 endpoint
operations are widened with `nextafter` before monotone FP32 casts. No adjustable
absolute floor, observed maximum error or output-ULP multiplier enters this norm
bound. Overflow/nonfinite intervals fail closed.

Assumptions are the recorded default IEEE CUDA arithmetic: gradual underflow,
precise division/square root, and disabled FMA contraction in the new kernel.
[NVIDIA's floating-point guide](https://docs.nvidia.com/cuda/floating-point/index.html)
documents these defaults. The tested build excludes fast math and uses
`--fmad=false`. The FP64 host calculations assume ordinary correctly rounded
binary arithmetic/square root. This is a numerical engineering enclosure under
those assumptions, **not** Lean verification or a proof of arbitrary vendor math,
hardware failures, full vision quality, or all possible inputs.

## Regression authority

Synthetic tests include exact BF16 ties, a closed-form constant-row norm, malformed
geometry, nonfinite arithmetic, changed kernel identity and tampered norm data.
Two important mutants introduce a one-ULP error accepted by the old local
pointwise tolerance: incorrect position addition and incorrect normalization.
The candidate must reject both. A separate midpoint/cancellation fixture must
pass the derived check while retaining its failed legacy verdict and a
`requires-review` promotion decision.

```sh
make vision-composed-check
# CPU oracle: same pinned external environment as the earlier vision stage.
/external/reference/python tools/vision_patch_reference.py \
  --transformers-source /external/pinned-transformers \
  --checkpoint /external/pinned-checkpoint --v0 /external/frozen-v0 \
  --composition-data --output /external/new-composition-reference
python3 tools/vision_composed.py --native /external/native-captures \
  --reference /external/new-composition-reference \
  --operators /external/matched-operator-reference --output /external/new-result.json
```

This workflow reuses immutable native captures; it launches no CUDA work, pauses
no service and changes no model, kernel, golden, runtime setting or old policy.
Review the contract/evidence before adopting it as a promotion gate and proceeding
to one vision transformer block.

## Executed evidence — 9 December 2026

[Machine-readable results](validation/vision-composed-2026-12-09.json) record the
first application of the committed contract (`0ecf4f6`) to the unchanged RTX
captures from `7914f7`. All eight cases passed: 32 prerequisite operator checks,
exact position/class composition and 340 normalization rows (348,160 values),
with zero derived-bound violations. The widest BF16 output enclosure is 0.0625;
this is a bound width, not the measured error or an adjustable threshold.

All 48 original reference numerical files (32 BF16 captures and 16 FP64 dot
auxiliaries) are byte-identical in the new reference export. The legacy rejection
of `641x41-c3.embeddings.bf16` remains failed and preserved. No arithmetic,
threshold or golden was changed after this evaluation.

The exact V0 Python 3.12.3, Torch 2.13.0, NumPy 2.3.5 and safetensors 0.8.0
versions were verified before export. Six synthetic regression tests passed,
including the two rejected one-ULP mutants and retained legacy midpoint failure.
No GPU run, service pause, deployment or new package installation was needed.

External reference data/logs remain under
`core:/data/scratch/ifn-vision-composed-20261209/` and
`~/artalis.io/data/ifn-vision-composed-20261209/`. Only scalar results and hashes
are checked in. Host/package checks and hosted CI have their own PR evidence.
The contract still reports `promotion: requires-review`.

Host/installed/installation-contract, lint and reference-free checks passed.
The first extracted-package attempt failed two unchanged HTTP fixture checks
(budget error matching and an incomplete SSE read). Both passed isolated reruns,
and the complete extracted source/runtime/embedding retry passed. No HTTP code
or timeout policy was changed. The synthetic fixture reuses identical constant-row
enclosures to avoid redundant work; the real capture replay remains uncached.
Both failed and successful logs are retained in the external evidence directory.
