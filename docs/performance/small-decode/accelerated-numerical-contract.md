# Accelerated Small numerical contract

**Approved for experimental qualification · 18 December 2026 · `small-bf16-nvfp4x4-review-v1`**

Keep Small experimental. Preserve the FP32 fallback, exact controls, causal
prefix checks and existing goldens. The two original exact comparisons still
disagree on accelerated builds. Run those comparisons with the FP32 controls. For accelerated builds
use the mandatory checks below. No serving profile or API changes.

The original checkpoint stores NVFP4 and MXFP8 weights. The measured path
retains those weights and reorders scale bytes for the device. It rounds
some activation operands to BF16 and approximates others with four scaled
FP4 components. Weight storage precision alone says nothing about arithmetic
equivalence. This contract covers the two [reviewed fixtures](fp64-operator-review.md)
and isolated NVFP4 matrix operations on SM120a. MXFP8 arithmetic, general
attention distributions and other architectures require separate evidence.

## Required checks

Require both arithmetic fidelity and an independent FP64 error budget.
Reject nonfinite data. Define γ(n) = n / (2²⁴ − n). Products of absolute
values below denote ordinary sums of absolute products, before cancellation.
All budgets use the inputs and operation counts. Sample maxima play no role.

### Grouped attention

For the uniform-score fixture, let n count visible values including the
current one. One additional sink contributes to the denominator. The analytic
FP64 result r is the cumulative signed sum divided by
2(n+1)√(1+5×10⁻⁶). Let A use n in place of that signed sum.

* Preserve the first 36 narrow outputs exactly. For the 65 wide outputs
  require exact round-to-nearest-even BF16 of r, computed by spacing and
  integer rounding independently of the GPU and scalar output. Also retain
  the scalar-to-BF16 diagnostic. A midpoint discrepancy needs review.
* Budget B = γ(n+32) A for upstream FP32 work. The n term allows a serial
  signed reduction. The allowance of 32 covers the equivalent of two depth-7 reductions
  and 18 scalar steps for scaling, normalization, sink division and gating
  in this sparse fixture. This is a conservative engineering model.
* Require |y − r| ≤ B + (|r| + B)/256 + 2⁻¹³⁴. The second term is
  BF16 unit roundoff and the last covers half the smallest subnormal.
  This envelope alone would allow an adjacent value near a midpoint.
  One reviewed interval [r−B,r+B] crosses a rounding boundary.

### NVFP4 expert projections

For each block of 16, start with the FP32 input. For gains 16, 128, 1024
and 8192 in order, round peak × FP32(gain/6) to E4M3, then round the
residual times FP32(gain/scale) to E2M1 with ties to even. Zero scale
gives zero gain. Subtract the decoded component in FP32 before the next
plane. Require byte equality of the low-nibble-first input, all four scale
planes and the retiled checkpoint scales against an independent host
implementation. Require exact ordered FP32 merging of the four observed
products with factors 1, 1/8, 1/64 and 1/512.

For a weight row w before its outer multiplier, let pⱼ be each reconstructed
input plane, x the original input, k the dot width, and dⱼ = w·pⱼ in FP64.
Use the following absolute-plus-relative limits per output.

```text
Mⱼ = |w|·|pⱼ|
Bⱼ = (γ(16+k/16) + k·2⁻⁵²) Mⱼ + 2⁻¹²⁶
|scaled_plane_outputⱼ − dⱼ| ≤ Bⱼ
|merged − w·x| ≤ |w|·|x − Σpⱼ| + ΣBⱼ
                 + γ(3) Σ(|dⱼ| + Bⱼ) + k·2⁻⁵² |w|·|x|
```

The depth allows 16 terms per scale block and a serial reduction
over blocks. This sets an engineering requirement without assuming a
particular cuBLASLt reduction tree. The FP64 allowance covers reference
dot rounding. Exact binary scaling and three additions account for the
merge. The first absolute term charges only independently reconstructed
packing error. It remains meaningful at cancellation and zero. Byte
equality prevents a faulty packer from increasing its own allowance.

For the repeated positive synthetic gated expert use the independent
four-plane model m and uncompressed FP64 result r. Require |y−m| ≤ F
and |y−r| ≤ |m−r| + F, where F = γ(32+16+144)|m| + 2⁻¹²⁶.
Here 144 is 2304/16. The additional 32 unit-roundoff steps allow the
single nonzero up term, outer multipliers, two merges and positive gated
activation including elementary functions. This is a fixture-specific
engineering budget. It assumes the same rounding cells. Validate scale
and rounding transitions separately. The observed two FP32 ULPs against
m remain a diagnostic, never a global ULP allowance.

## Measurements on core-1

Both plain and fused-QKV reports agreed apart from their library hashes.
Counts below are per build. The independent CUDA FP32 attention and expert
controls passed, as did the accelerated direct-chunk causal-prefix and
scalar-continuation test.

* All 65 wide outputs matched analytically rounded BF16. The largest
  absolute error was 1.19348e−4 at zero-based position 41, with 0.046630859375
  versus 0.04651151162834302. Peak relative error was 0.34205%.
  The largest budget fraction was 83.01%.
* The synthetic expert's 258 values differed from m by 0 / 1 / 2 / 2 ULP32
  at p50 / p95 / p99 / max. Row 1, column 0 gave 3.295898978e−6 versus
  3.295898594e−6. Maximum fidelity budget usage was 1.45%.
* The three captured experts below had zero mismatched bytes among
  3,538,944 packed activation bytes, 442,368 activation scale bytes and
  all retiled weight scales. All 9,437,184 scaled plane values matched
  the FP64 packed dot results on these inputs. The ordered FP32 sum
  matched all 2,359,296 merged outputs. These counts do not imply that
  other tensor-core inputs accumulate exactly.
* The isolated down projection uses the same FP32 input derived from FP64
  gate/up on both sides. The table shows absolute errors against uncompressed
  input before the checkpoint outer multiplier. The budget percentage is
  the largest fraction of the full FP64 envelope used.

| Layer / expert | Rows | Matrix | p50 | p95 | p99 | Max | Worst row / column | Budget |
|---|---:|---|---:|---:|---:|---:|---|---:|
| 0 / 259 | 32 | W13 | .441 | 1.312 | 1.753 | 3.351 | 9 / 3680 | 9.23% |
| 0 / 259 | 32 | W2 | .0593 | .213 | .308 | .645 | 5 / 3210 | 21.46% |
| 19 / 14 | 64 | W13 | .643 | 1.922 | 2.586 | 5.097 | 0 / 2816 | 9.08% |
| 19 / 14 | 64 | W2 | .119 | .406 | .583 | 1.343 | 9 / 1330 | 16.03% |
| 39 / 326 | 160 | W13 | 1.428 | 4.308 | 5.815 | 13.322 | 81 / 1721 | 10.35% |
| 39 / 326 | 160 | W2 | .259 | .873 | 1.239 | 3.010 | 142 / 746 | 18.84% |

At the worst W13 coordinate the result was 13895.302734 versus 13908.624390.
Applying the layer's outer multiplier reduces that absolute difference to
about 4.16e−4. The 160-row case exercises the wide GEMM plan.

### Small values and deliberate faults

The scale grid probes 126 E4M3 midpoints at four gains and three adjacent
FP32 inputs each. These 1,512 block peaks are initial inputs. Earlier
planes can change the residual before a later gain sees it. The first
positive E4M3 scale is 2⁻⁹. For a uniform tiny block the last gain therefore
rounds to zero through 6 × 2⁻¹⁰ / 8192 = 7.152557373046875e−7. The GPU and
host agreed below, at and just above this boundary. The next FP32 value
reconstructed to the threshold. A 1e−6 input reconstructed to 9.536743e−7.
Across captured inputs, 247 of 1,769,472 nonzero elements reconstructed
to zero. A larger neighbour in the same block can set the scale.

At the uniform tie a 2,304-term sum of unit weights returned zero against
0.00164794921875. This consumes essentially the entire packing allowance.
A cancellation probe with opposite groups of 1,024 values of magnitude
128 and 256 small positive terms returned 0.0025634765625 versus FP64
0.002560000401. A relative-only test would mischaracterize these cases.

Negative controls perturb the diagnostic inputs or outputs in memory.
They leave kernel binaries intact. BF16 truncation disagreed on 38/65
wide rows. Swapping nibbles changed 3,286,277 bytes. Flipping the scale
low bit changed 442,368 scale bytes. Doubling plane gain exceeded
9,433,659 plane limits. Omitting the last term changed 2,359,190 outputs.
Reversing accumulation changed 648,836. These mutations exercise the
individual checks, including cases an aggregate FP64 budget could miss.

### Decision sensitivity

For each of three captured residuals (layers 0, 19, 39) and fourteen
unit-RMS mean embedding vectors (seven repository-code and seven held-out
prompts sampled every 64 tokens), scale the baseline by ⅛, 1 or 8. Add
matched reference and accelerated fixture vectors or each layer's
worst W2 row after outer scaling. Recompute RMS normalization and project
through pinned weights in FP64. Each percentile describes the maximum
absolute coordinate change per comparison.

| Readout | p50 | p95 | p99 | Max | Ordinary changes | Constructed changes |
|---|---:|---:|---:|---:|---:|---:|
| Vocabulary | 2.13e−5 | .001210 | .002111 | .002217 | 0/1071 | 16/32 |
| Router 1 | 1.72e−6 | 9.55e−5 | .000208 | .000212 | 0/1071 | 16/32 |
| Router 20 | 2.78e−6 | .000131 | .000224 | .000226 | 0/1071 | 16/32 |
| Router 40 | 2.38e−6 | .000121 | .000273 | .000277 | 0/1071 | 16/32 |

Router errors measure raw scores. Rankings use sigmoid plus checkpoint
bias. All ordinary top-eight sets and their ordering stayed fixed.
The worst logit and router-40 changes used the layer-0 residual at ⅛
and the layer-39 W2 row. The smallest ordinary top-two logit gap was
0.006764. The smallest eighth-to-ninth rank gap was 7.89e−6.

For each readout, bisect 16 decision transitions between adjacent
baseline vectors for 36 steps. Add the same worst-case perturbation to
both sides of each transition. Each pair changed one decision. The gaps
were below 4.4e−10 for logits and 2.1e−11 for router ranks. This is a
deliberate sensitivity test. Its flip rate has no frequency interpretation.
These projections isolate local effects. They do not measure error
propagation through a full prompt, an entire decoder or generated text.

## Running the gate

Run from the Linux checkout with CUDA 13.5 and NumPy. Supply the Small
experiment libraries in one directory. The exact attention and scalar
expert controls use exact.so and maya1.so. The plain and shared QKV
accelerated builds use plain.so and qkv.so. Use a fresh output directory.
The [runner](../../../test/inkling2_small_contract.sh) takes the campaign
lock, uses the idle GPU guard, runs both original controls, checks causal
continuation on both accelerated builds and requires both reports to pass.

```bash
export CUDA_ROOT=/usr/local/cuda-13.5
export INKLEBERRY_TEST_GPU_UUID="$GPU0"
bash test/inkling2_small_contract.sh "$libraries" "$model" "$receipt" \
  "$capture" "$residuals" "$code_json" "$held_json" "$out" "$lock"
```

The [qualification probe](../../../test/inkling2_small_contract.py)
pins the selected routed rows from experts.bin, captured residuals and
ordered prompt ID sets by digest. Input locations for the reviewed
campaign appear below. The model and captures remain external.
A nonzero exit, missing report or nonempty failures list blocks the profile.
The ordinary decision fixtures require unchanged top-one and ordered
top-eight results. Each constructed boundary pair must expose one flip.
Neither routing nor greedy predictions are guaranteed identical on
arbitrary inputs. A failure on another hardware or library stack requires
a separate review. This gate does not promote Small to a public provider.

## Historical review evidence

RTX PRO 6000 Blackwell Max-Q, CUDA 13.5, checkpoint
`885d78bfca61a7e9a498e33cfa7ad35850533b8c`. Existing libraries from the
PR #159 recheck of head `1ef2bca1a6a6a703176a406697c05f8a189a11bd`.
The [diagnostic](../../../test/inkling2_small_contract.py) and
[operator capture](../../../test/inkling2_small_nvfp4.cu) are review
changes on top. The operator benchmark uses the same packing and GEMM
headers and a test merge in the same order as the native path.
The synthetic routed fixture separately exercises the integrated path.

Raw reports and guard script on core-1 are under
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400/pr159-numerical`. The following assumes this directory and its sibling
checkpoint receipt, capture, test corpus and recheck builds are available.
The guard takes the shared campaign lock and checks idle GPU identity.

```bash
source guard.sh
export OPENBLAS_NUM_THREADS=3 INKLEBERRY_TEST_GUARD_STDERR=1
model=/data/models/safetensors/inkling-2-small-885d78bfca61
receipt=/data/scratch/ifn-small-stream.ZItDaVgo/verified-identity.json
residuals=/data/scratch/ifn-small-split.3QOHG22Q/split-final-capture
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 -gencode arch=compute_120a,code=sm_120a -I$b/test -I$b/cuda -I$b/src test/inkling2_small_nvfp4.cu -lcublas -lcublasLt -o probe
for lib in plain qkv; do
guard test/inkling2_small_contract.py "$b/$lib.so" "$model" "$receipt" ./probe ../ep4/capture/long8192 "$residuals" --family ../pr159-check/Code-plain/long8192/generation.json --family ../pr159-check/Held-plain/long8192/generation.json >"$lib.json"
done
sha256sum probe test/* plain.json qkv.json
guard "$b/test/inkling2_small_cuda_state.py" "$b/exact.so" --wide-dense --long-prompt >exact.log
guard "$b/test/inkling2_small_cuda_route.py" "$b/maya1.so" --overlap --reuse 4 --rows 1023 >route.log
guard "$b/test/inkling2_small_cuda_state.py" "$b/plain.so" --direct-chunk >causal.log
for f in exact route causal; do tail -c 170 "$f.log"; done
```

Use the architecture-specific gencode above. A preliminary build using
only `-arch=sm_120a` also targeted generic SM120 and failed on the E2M1
conversion instructions. The explicit target built successfully.

| Artifact | SHA-256 |
|---|---|
| plain.so | `1da2424db7205e41c543c63a324417591dc309f21d2e6819615c04812937171b` |
| qkv.so | `5846d4f10de3ccf8fabc9acbb3f2f13396376d5edea812c1f64c379e4b950d1f` |
| plain.json | `e2193d41a685ac612e1a8ec3a779c5daa7b2c5e9221ec2cd1b219aa4b74dbb49` |
| qkv.json | `84b63acc8fbafe233fef3d6926ed4c037f424b0c617f9cfe3ea3e0111777030a` |
