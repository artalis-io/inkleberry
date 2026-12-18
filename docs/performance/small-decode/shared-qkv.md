# Small decode experiment · one shared-input QKV grid

18 December 2026 on core-1, checkout 091e842 plus this experiment.
[Campaign root](../inkling2-small-results.md#reproduction).
The [critical path](width-critical-path.md) suggested testing
projections that benefit scalar and speculative decode together.
Keep 15/16 fixed and the cost controller experimental.

## Budget before implementation

In dec18WidthCritical/Long-auto the three BF16 projections for one
local layer totalled about 53.59, 56.98 and 70.36 µs at widths 1, 2
and 4. Reading 8,192 × 4,608 BF16 weights once at 1,792 GB/s would
take 42.13 µs. With 40 eligible layers, that leaves 0.46, 0.59 and
1.13 ms per step respectively at ideal streaming bandwidth. This
estimate assumes no L2 hits, ignores host launch savings and gives
no credit for work hidden by concurrent projections on the peer.

## What changed

Define `IFN_SMALL_SHARED_QKV` only for the Small CUDA qualification
build. In `ifn_small_attention_run` the packed, static, resident,
shared-input path can issue one grid with four warps per block.
K and V each have 1,024 rows, Q has 6,144. Each warp still reads eight
consecutive BF16 values per lane, accumulates in the same FP32 FMA
order and uses the same XOR reduction. V temporarily occupies unused
result scratch. No new allocations. The dynamic layers and other
shapes retain the original dispatch. No changes to Mini, the public
API, checkpoint, numerical tolerances or prompt kernels.

## Reproduction and isolated results

Use CUDA 13.5 under the existing idle-card UUID guard. From the checkout

```sh
nvcc -O3 -std=c++20 --fmad=false --Werror all-warnings \
  -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
  test/inkling2_small_qkv_bench.cu cuda/kernels_gemv.cu -o "$OUT/bench"
# In the guarded campaign shell, with OUT outside the checkout
for d in "$GPU0" "$GPU1"; do
  INKLEBERRY_TEST_GPU_UUID=$d guard "$OUT/bench" >"$OUT/$d.csv"
done
```

dec18QkvBench/run.sh also invokes Compute Sanitizer memcheck and
initcheck on GPU 0 with the check-only argument. Both reported zero
errors. All FP32 outputs matched byte for byte on both devices at all
widths across eight weight banks (576 MiB). Each measured value below
is a median across 20 CUDA event samples after four warm-ups, 64
calls per sample, alternating baseline and trial order. Units are µs.

| Width | GPU 0 separate | GPU 0 shared | GPU 1 separate | GPU 1 shared |
|---:|---:|---:|---:|---:|
| 1 | 54.13 | 47.99 | 54.19 | 47.97 |
| 2 | 57.01 | 50.86 | 56.75 | 50.82 |
| 4 | 66.67 | 54.44 | 66.96 | 55.46 |

## What reached the application

Rebuild dec18QuadBoth/nv.so with the single extra define as in
dec18QkvDevice/values.sh. CUDA SHA-256 prefixes a1a96541e042 and
eeaa4f9cbcc7, host 8f1d2281cc34. dec18QkvHeld/run.sh and
dec18QkvCode/run.sh record all environment settings for
`bash tools/benchmark_small_campaign.sh extended`. Each arm starts a
new process, runs one cold request and six distinct warm requests of
8,192 inputs and 512 outputs. No prefix reuse. Report pooled rates
over 3,066 useful warm transitions and 49,152 prefill tokens. Percentiles
use observed decode steps, including rejected drafts. A speculative
step can commit multiple tokens. Rows follow execution order.
Each directory's `python3 -B summary.py` reads the saved results.

| Panel | Mode | Build | Decode tok/s | Warm min–max | Prefill tok/s | p50 / p95 / p99 ms | Upload GiB | J/token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Held | plain | before | 39.315 | 37.62–41.63 | 1071.9 | 24.62 / 32.05 / 37.72 | 407.53 | 9.732 |
| Held | plain | live | 39.886 | 38.27–42.06 | 1071.6 | 24.21 / 31.82 / 37.01 | 407.63 | 10.075 |
| Held | plain | after | 39.224 | 37.50–41.60 | 1073.0 | 24.66 / 32.25 / 37.73 | 407.58 | 10.187 |
| Held | auto | before | 59.676 | 55.97–63.91 | 1068.1 | 41.85 / 64.98 / 73.96 | 445.42 | 6.963 |
| Held | auto | live | 59.863 | 56.20–64.17 | 1063.7 | 41.94 / 65.90 / 74.39 | 445.40 | 6.912 |
| Held | auto | after | 59.770 | 56.02–64.15 | 1071.2 | 41.45 / 65.45 / 74.86 | 445.44 | 6.940 |
| Code | plain | before | 29.053 | 27.51–31.75 | 912.7 | 32.33 / 51.02 / 63.28 | 1364.74 | 11.756 |
| Code | plain | live | 29.401 | 27.82–32.38 | 911.9 | 31.93 / 50.61 / 64.52 | 1364.74 | 11.779 |
| Code | plain | after | 29.038 | 27.53–31.65 | 911.5 | 32.28 / 51.38 / 65.45 | 1364.72 | 11.956 |
| Code | auto | before | 31.882 | 28.47–35.87 | 913.3 | 40.67 / 76.51 / 106.21 | 1508.18 | 10.890 |
| Code | auto | live | 31.991 | 28.58–35.96 | 907.6 | 40.59 / 76.56 / 108.05 | 1508.20 | 10.819 |
| Code | auto | after | 31.908 | 28.45–35.88 | 913.7 | 40.78 / 76.40 / 107.39 | 1508.20 | 10.850 |

Energy uses both GPU board counters during warm decode, excluding host
power. The highest sampled VRAM was 92,162 / 92,724 MiB across the
template arms. Samples can miss peaks. All arms matched the scalar
reference or the previously scalar-checked 15/16 control for prompts,
tokens, prefill and continuation logit hashes, tensor-core pick counts
and applicable proposal events. Zero reported swap or warm decode
process storage reads. No isolated sanitizer result establishes full
application coverage.

## Why verification scales differently

The dec18QkvTrace captures repeat the second Holdout request. Use
the same width analyzer as for the original captures. The fused grid
appears exactly 40 times per step, 20,440 times for ordinary decode
and 3,200 / 920 / 4,000 times for width 1 / 2 / 4 in automatic mode.
These are consecutive positions of one request.

Run `PYTHONPATH=test:tools python3 -B tools/analyze_small_qkv.py`
with the same baseline SQLite paths as in the width report. For
the candidate use `dec18QkvTrace/Holdout-auto/long8192.sqlite --fused`
and substitute plain for auto for the scalar capture. The tool compares the later of the owner's query and
KV preparation with completion of the peer gate's D2H copy. Keep the
40 static layers. Match device identities and widths using the
27,840-byte per-row return and upload sizes. Average only the positive
part of the return delay across **all** eligible layers, counting zero
where the gate arrived early. The upload gap measures the time from
owner readiness to the start of the corresponding H2D copy. These
intervals overlap. They are diagnostic, never added to throughput.

| Width in auto | Separate QKV µs | Fused µs | Late return before / after µs | Upload gap before / after µs |
|---:|---:|---:|---:|---:|
| 1 | 53.60 | 48.00 | 0.00 / 0.05 | 6.00 / 6.35 |
| 2 | 57.02 | 51.07 | 0.00 / 11.00 | 9.53 / 17.22 |
| 4 | 67.89 | 55.78 | 0.64 / 18.35 | 5.18 / 27.22 |

The peer projection was largely hidden behind the original owner work.
The new owner finishes sooner. At width four the late return alone
now covers 0.734 ms per attempt, larger than the 0.484 ms saved in
QKV kernel durations. Removing the entire positive return delay at
all widths could recover only about 0.164 ms per committed token in
this capture, assuming everything else stays fixed. The same wait is
just 0.03 µs per layer in the separate ordinary run with fusion enabled.

## Decision

Relative to the arithmetic mean of the two bracketing pooled rates,
ordinary decode improved 1.57% on templates and 1.22% on repository
code. Each of the 12 candidate warm requests beat both corresponding
ordinary controls. At 39.886 tok/s the next 45 tok/s milestone needs
another 2.85 ms per token. On templates the speculative gain was 0.23%,
within the range where repeated rotations matter, leaving 1.32 ms per
committed token to reach 65. The repository scalar p99 sits between
the two controls. The traffic differences are small but nonzero even
when token sequences match.

On repository code with speculation the 0.30% throughput gain came
with a 108.05 ms p99 versus 106.21 and 107.39 ms and 0.65% lower
prefill throughput versus the control midpoint. The corresponding
template prefill dip was 0.56%. The prefill implementation is unchanged
but these measurements do not establish non-regression. Peak sampled
VRAM on the code arms was 92,162 / 92,728 MiB. All 84 requests across
the 12 arms passed the generation checks.

Keep the experiment opt-in. One rotation on each panel does not
qualify a new default. The 21,800-token fresh prefill benchmark, MTP,
concurrent users, rollback and endurance were outside this change.
