# Per-row attention: exact long outputs with a measured speculative gain

The private B2 one-proposal DSpark variant now invokes the existing attention
kernel once per temporal row, retaining grouped dense/controller/expert execution.
It passes the full frozen long-output gate and both short/long timing repeats on
core-1's RTX PRO 6000 Blackwell Max-Q. CUDA kernels, goldens, released singleton
execution, public ABI and serving are unchanged.

## Correctness

**62/62 native trials passed.** The four frozen grouped-AR references were
reproduced exactly, including their complete EOS-terminated outputs:

| Task | Generated tokens |
| --- | ---: |
| Explicit JSON sequence | 3,411 |
| Copying records | 5,247 |
| C code generation | 2,720 |
| Extraction | 3,733 |

The 8,192-token-budget suite covers forced matching, wrong, alternating, lookup
and learned proposals, both lane orders, cancellation of each lane at token
1,024, continuation after rejected future rows, inactive-lane handling, cohort
sentinels and final released-singleton replays after restoring pointers.
**34,750 independent learned draft-state checks passed**, with 33,874 proposals
accepted across the repeated/cancellation corpus. This statistic is distinct from
the measured timing acceptance rates below.

The original [temporal-attention mismatch](batch-speculative-trace-2026-12-05.md)
is retained as negative evidence. Per-row attention restores AR tile anchoring;
this is a compatibility result, not a demonstration that AR attention is more
accurate than temporal attention against a higher-precision oracle.

## Matched decode timing

Aggregate native decode rates below exclude prefill/preparation and include
correctness instrumentation. Controls use grouped B2 AR with draft computation and
commit disabled during measured decode, while keeping the same MTP model resident.
Each campaign has one warm-up and six measured AR/speculative/AR repetitions per
pair. Each candidate is compared with the faster neighboring control.

| Corpus / campaign | Grouped AR tok/s | Per-row speculative tok/s | Median gain | Gain bootstrap 95% CI |
| --- | ---: | ---: | ---: | --- |
| Short / 1 | 288.43 | 329.45 | 14.24% | 14.16–14.28% |
| Short / 2 | 288.12 | 328.98 | 14.21% | 14.13–14.26% |
| Long / 1 | 273.23 | 350.24 | 28.18% | 28.13–28.26% |
| Long / 2 | 273.08 | 350.20 | 28.22% | 28.03–28.29% |

All four campaigns pass the predeclared throughput/stability gate: positive median
and bootstrap lower-bound gain, timing CV at most 3%, exact frozen outputs,
independent proposal-state checks and uncontended execution. Long campaign 2's
candidate min/max is 348.12–350.26 tok/s; the receipt retains every range rather
than only the winning median. Short campaigns use eight capped natural requests;
long campaigns use the four complete structured tasks above.

Measured acceptance was **70.94% short / 98.02% long** in both repeats. These are
corpus-specific values. The previous temporal-attention short experiment measured
approximately 365 tok/s; the new compatible variant is roughly 10% lower. That is
a historical comparison between separately recorded AR-bracketed experiments,
not a direct old/new bracketed campaign. The previous temporal path failed the
long exact-output gate and therefore supplies no qualified long comparison.

## Token delivery and resources

These are pooled inter-token gaps, excluding references and warm-ups and using
the faster neighboring AR control. Per-request percentile summaries are also
retained in the receipt and full raw summaries; pooled tails are not substitutes
for individual-request tails.

| Corpus / campaign | Mode | p50 gap | p95 gap | p99 gap |
| --- | --- | ---: | ---: | ---: |
| Short / 1 | AR | 6.58 ms | 6.88 ms | 7.14 ms |
| Short / 1 | Speculative | 6.84 ms | 10.29 ms | 10.66 ms |
| Short / 2 | AR | 6.59 ms | 6.88 ms | 7.14 ms |
| Short / 2 | Speculative | 6.85 ms | 10.31 ms | 10.67 ms |
| Long / 1 | AR | 6.84 ms | 7.12 ms | 7.17 ms |
| Long / 1 | Speculative | 6.59 ms | 11.15 ms | 11.33 ms |
| Long / 2 | AR | 6.85 ms | 7.13 ms | 7.18 ms |
| Long / 2 | Speculative | 6.59 ms | 11.16 ms | 11.34 ms |

Speculation publishes pairs in bursts: 41.2% of short and 49.5% of long gaps
are below 0.1 ms. P95 gaps worsen by approximately 49–57%. This is a throughput
win with exact tested outputs, **not an interactive-tail-latency win** or a general
no-regression promotion. TTFT, prefill and HTTP scheduling latency were not measured.

Peak GPU usage was **18.90 GiB** in every campaign. Peak temperature was 84°C;
busy-sample mean board power was 259–267 W, covering the combined native workload,
not a separate per-mode energy measurement. Clocks/power limits were unchanged.
NVML reported no foreign GPU activity or polling errors; all source/binary hashes
were rechecked after execution and matched. Native correctness wall time was
1,546.53 s including loading/reference/replay work; it is not a decode denominator.

Hardware/toolchain: GPU `GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, RTX PRO 6000
Blackwell Max-Q, driver 620.70.10, stock 300 W limit, CUDA 13.5.37 / sm_120a.
Model/tokenizer/MTP and binary hashes are pinned in the
[machine-readable receipt](batch-speculative-row-attention-2026-12-05.json).
Native source is `030bca0`; `19efeb2` only corrects completed-versus-pending
qualification labels and adds its receipt regression. No inference changes were
made during the campaigns.

## Ownership and reproduction

The per-row position array is a small trial-owned GPU allocation. Positions are
uploaded once per forward from stable trial storage; there are no per-visit host
copies or per-token history copies. Original causal convolution/KV preparation
remains temporal, and existing singleton attention consumes each row's own
position. The one-row control still calls the original attention phase. Allocation,
headroom accounting, stream retirement and cleanup include the new buffer.

This remains private launch-policy scaffolding. Its copied preparation launch
sequence must be reconciled with the shared phase boundary before production
integration; the prototype intentionally avoids changing production mathematics.

```sh
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_LONG_B2" --learned --long-output --row-attention \
  --out "$NEW_CORRECTNESS_OUTPUT"

python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --queue-width 2 --speculation --row-attention --out "$NEW_SHORT_OUTPUT"

python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --queue-width 2 --speculation --row-attention --long-baseline "$FROZEN_LONG_B2" \
  --out "$NEW_LONG_OUTPUT"
```

Executed with model `/data/models/safetensors/inkling-2-mini-c9d028302cd0`, the GPU
UUID above and frozen baseline `/data/scratch/ifn-mma-long-width2-20261203-01`.
Every output directory was new. Existing >=32 GiB free-memory admission, exact
process checks, serialized lock and monitored timing remain enabled. No forced
GPU timeout/kill or resident-process admission was used.

Host/install/installed-contract, focused policy/layout/receipt/trace regressions,
lint, reference-free and extracted release checks passed. Source implementation CI
passed all 20 reported checks. The final evidence-only commit has its own CI.
Receipt tests reject substitution of an old attention-policy binary. Independent
controller-side reassessment confirms all raw hashes, native correctness and all
four timing summaries. This corpus does not qualify sampled decoding, actual
maximum reserved-context occupancy, speculative graphs, B4, public provider/HTTP
batching or other GPU architectures.

vLLM was stopped through hsctl job `hs-job-service-stop-7f3b73b3` and restarted
through `hs-job-service-start-adce2c5d`, with operator authorization. Restoration was verified before handoff: `/health` HTTP 200, active/running,
zero restarts. No direct systemd mutations, kills, gateway
changes, host installs or power/clock changes were made.

Raw artifacts and the pinned source archive are in
`/data/scratch/ifn-spec-row-20261205`, mirrored at
`/Users/mark/artalis.io/data/ifn-spec-row-2026-12-05`.
Keep this qualified compatible variant as the reference for the next graph
experiment, with the same correctness gates and explicit latency reporting.
