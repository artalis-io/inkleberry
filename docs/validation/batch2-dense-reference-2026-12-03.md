# Dense B=2 numerical investigation — 3 December 2026

Exact greedy agreement remains the initial promotion gate. Controller coalescing
is independently qualified in [PR #81](https://github.com/artalis-io/inkleberry/pull/81).
This investigation neither relaxes that gate nor changes a production CUDA body,
public ABI, singleton dispatch, precision default or golden.

## First divergent operators and fixed operands

The first modified dense operator is the first visit's fused Q/R/G/S projection,
followed by K/V. For output-only grouping it is that visit's attention output
projection. Capture runs use the original prefill and continuation; the diagnostic
verifies every preceding token through the first different decision, rather than
feeding a changed generated prefix. Captured first-visit B=1 and B=2 projections
receive the **same resident FP16 inputs and weight views**. No previous grouped
dense operator precedes the QKV capture. The output-only capture retains B=1 QKV.

The first token differences remain index 11 (QKV) and index 74 (output). Their
normalized-vector/head controls still locate the change upstream of the LM head.
The reference below measures the first divergent operator, not every operator
at the later changed-token frontier, and does not establish full-model quality.

## Independent higher-precision reference

`tools/batch2_projection_reference.py` uses the existing independently tested
NVFP4/E4M3 format decoder, exact FP16 products in FP64, `math.fsum` and the captured
global scale. It does not invoke CUDA decoding, cuBLAS or either GPU reduction
algorithm. It checks shapes, byte lengths, finite values and scale encodings and
records operand hashes. This reference measures the arithmetic over the
**represented quantized weights**, not quantization error against original weights.

| Projection / lane | B=1 RMS error | B=2 MMA RMS error | B=1/B=2 error ratio | Rows where B=2 is closer |
| --- | ---: | ---: | ---: | ---: |
| Q/R/G/S / both | 3.8796e-4 | 5.1377e-7 | 755.1× | 6,548 / 6,552 each |
| K / both | 3.7088e-04 | 3.8072e-07 | 974.1× | 1,024 / 1,024 each |
| V / both | 3.7880e-04 | 4.5085e-07 | 840.2× | 1,024 / 1,024 each |
| Output / 0 | 4.1784e-5 | 4.2884e-8 | 974.3× | 2,303 / 2,304 |
| Output / 1 | 4.4393e-5 | 4.4669e-8 | 993.8× | 2,301 / 2,304 |

B=2 is much closer to this reference on these captured operands. A changed token
therefore must not be described as proof that the grouped computation is wrong.
It still fails the agreed equivalence gate. No global accuracy or release-policy
conclusion is drawn from four first-visit operators.

## Rounding, scale placement and accumulation

Source inspection identifies two different arithmetic paths:

- B=1 decodes E2M1 values, evaluates half2 products/FMA chains and a half2 subtotal,
  converts that subtotal to FP32, applies the block E4M3 scale through FP32 FMA,
  then reduces 16 lane accumulators and applies the global scale.
- B=2 MMA first multiplies E2M1 values by E4M3 scales into FP16, performs FP32
  tensor-core accumulation, combines split-K partials and applies the global scale.

The E2M1 × E4M3 product is exactly representable in FP16 for this format, so weight
preparation is lossless here. The quantized codes and scale bytes are identical;
this is not evidence of different quantization inputs. Moving the block scale
across rounded intermediate dot products is nevertheless numerically significant.

`tools/batch2_rounding.py` independently models the B=1 path using rational
arithmetic and explicit round-to-nearest-even binary16/binary32 steps. It reproduces
**all 128 sampled native B=1 outputs bit-for-bit**: 16 evenly spread output rows ×
two lanes × four operators. This is sampled validation, not a proof over all inputs.
A second counterfactual keeps the FP16 block rounding but sums/scales those block
results in FP64. Its deviation from native B=1 is at most 1.83e-7 in these samples,
while its error relative to the reference remains around 3.6–3.7e-4 for QKV and
4.7–5.1e-5 for output. Intermediate FP16 block rounding dominates these examples;
FP32 accumulation/reduction order contributes much less.

An initial operand capture mistakenly recorded inactive K/V normalized slots on
a local visit, where Q's input is actually reused. The reference exposed the
mismatch; capture selection was corrected and both diagnostic campaigns rerun.
Only `*-fixed` operand receipts are used above. Earlier captures are retained
externally and excluded. The existing B1/B2 projection-output comparisons were
unaffected; their actual launches already selected the effective input correctly.

## Can grouped execution preserve singleton arithmetic?

A qualification-only executable instantiates the **existing**
`ifn_cuda_linear_nvfp4_h_kernel<2, false, 16>` template. It shares weight loads across
two rows while preserving B=1's half2 operations, block order and half-warp
reduction. A thin test adapter dispatches QKV and output with that template and
coalesces controllers. It includes the unchanged GEMV translation unit and links
before the static GPU archive, so this executable uses one GEMV implementation;
production libraries and dispatch remain untouched. No new CUDA device body is
introduced.

The combined candidate passes 105 pair executions, physical-row permutations,
mixed lengths, masked-lane probes, activation redzones and three restored
singleton replays. The grouped LM head remains constant in both controls and
candidates. Ten measured control/candidate/control blocks follow warmup.

| Workload pair | Median aggregate decode tok/s | Median decode change | Range |
| --- | ---: | ---: | ---: |
| Arithmetic / prose | 230.78 | −6.50% | −6.55 to −6.46% |
| C / JSON | 260.41 | +3.83% | +3.72 to +3.85% |
| Extraction / retrieval | 249.02 | +4.50% | +4.37 to +4.71% |

**Correctness passes; performance promotion fails.** This implementation does not
meet the 10% combined-path gate and loses to controller-only grouping. The result
shows exact grouping is possible, not that it is fast enough. The unfused,
non-PDL template is an experiment, not a production replacement. Profiling a
separate fused/prefetched implementation preserving the same arithmetic would be
a subsequent experiment; no speedup is assumed.

## Reproduction and limits

On the reserved idle RTX GPU, using the same model/toolchain as PR #81:

```sh
python3 tools/run_batch2.py "$MODEL" --gpu "$INKLEBERRY_TEST_GPU_UUID" \
  --mode grouped-exact --out "$EVIDENCE/exact-candidate"
python3 tools/batch2_projection_reference.py "$EVIDENCE/qkv-fixed" --operator qrgs
python3 tools/batch2_projection_reference.py "$EVIDENCE/qkv-fixed" --operator key
python3 tools/batch2_projection_reference.py "$EVIDENCE/qkv-fixed" --operator value
python3 tools/batch2_projection_reference.py "$EVIDENCE/output-fixed" --operator output
```

The native `--diagnose-qkv` / `--diagnose-output` flags capture operands into
`INKLEBERRY_TEST_BATCH2_OUT` under an exclusive GPU reservation, as documented in
PR #81. Their nonzero token-gate exits are expected negative evidence, not passing
qualification. Capture data remains external; only small reports/hashes enter Git.

`batch2-state-check`, lint, host compilation of the ordinary and exact clients,
and four synthetic reference/rounding regressions pass locally. Tests include
RNE ties/subnormals, malformed/nonfinite/truncated captures and a case where B=1
half rounding is demonstrably less accurate. GPU correctness/performance results
are actual RTX GPU 0 runs; no GB10/Ampere, wider cohorts, serving, sampled batching,
concurrent prefill or full 32K input qualification is claimed. This work does not
change the already qualified singleton engine, and does not rerun its performance
suite as if test-only dispatch were a production change.

[Machine-readable evidence](batch2-dense-reference-2026-12-03.json).
