# Fixed B2 speculative target/head graphs

This experiment captures the qualified per-row-attention speculative target
forward and grouped LM head. Draft generation, verification, publication and
cancellation remain eager. CUDA kernels, goldens, released singleton execution,
public ABI and serving defaults are unchanged.

## Correctness and ownership

The short suite passed **124/124 trials** with eight exact frozen AR references,
6 captures and 7,754 launches. The long suite passed **62/62 trials**, with
6 captures and 168,516 launches. Complete long outputs match the frozen grouped-AR
references: JSON 3,411 tokens, copying 5,247, code 2,720 and extraction 3,733.

Both suites cover forced matching, wrong, alternating, lookup and learned drafts,
both lane orders, cancellation of either lane, rejected-future overwrite,
inactive lanes and released-singleton replays. The long suite passed 34,750
independent learned draft-state checks, with 33,874 proposals accepted. These
corpus-wide counters are separate from timing acceptance rates.

The cache belongs to fixed model, activation/history arenas and stream. Keys
distinguish active mask, physical row mapping and execution order. Tokens and
positions are uploaded outside capture; draft/verifier allocations are never
captured. Cache hits explicitly restore grouped-head host bindings before D2H
reads. Capture restores host-only MoE counters. There is no eager fallback after
graph failure.

The B2 owner fault suite exercises all twelve valid keys and begin/body/end,
launch, null executable, synchronization and destruction failures. Poisoned owners
reject further work. Physical retirement precedes freeing referenced arenas;
unproved retirement retains ownership until process exit. The real Linux
ASan/UBSan owner suite passed with leak detection enabled.

## Measurement contract

Each campaign compares **eager speculation / graphed speculation / eager
speculation**, using the same model, per-row attention, outputs, proposals,
acceptances and target-step counts. Two warm-up rounds cover both lane orders;
six measured rounds follow. Each candidate is compared with the faster neighboring
control. Measured candidates must create zero graphs. All cold records remain in
the raw artifacts.

Two campaigns are required. The predeclared long-timing condition was that both
short campaigns pass the positive median/bootstrap-lower-bound gain and <=3%
timing-CV gate. They passed. This is an incremental graph experiment; the earlier
speculation-versus-AR gains are not graph gains. Decode rates exclude prefill and
preparation and include correctness instrumentation. HTTP, TTFT and prefill
performance are not measured here.

## Results

| Corpus / campaign | Eager spec tok/s | Graphed spec tok/s | Median gain | Gain bootstrap 95% CI |
| --- | ---: | ---: | ---: | --- |
| Short / 1 | 329.38 | 330.23 | 0.262% | 0.211–0.288% |
| Short / 2 | 329.70 | 330.61 | 0.278% | 0.254–0.289% |
| Long / 1 | 350.46 | 351.32 | 0.236% | 0.110–0.279% |
| Long / 2 | 350.48 | 351.37 | 0.261% | 0.210–0.274% |

All four campaigns pass the predeclared incremental gate, including monitor
validity, exact outputs, matching speculative work and warm-only measured graph
execution. The measured gain is **small: 0.24–0.28%**, not a substantial decode
speedup. Long campaign 1 retains a candidate range of 350.75–351.49 tok/s and a
queue-gain range of 0.031–0.288%; individual task-panel blocks include a small
negative result. No records are discarded. Graphs do not change weight traffic or
kernel mathematics; this result does not justify expanding graph scope solely on
an assumed large dispatch benefit.

Measured learned acceptance is 70.94% short / 98.02% long, unchanged between
matched eager and graph blocks. The native implementation remains a qualification
prototype. There is no production-default promotion.

## Token delivery and resources

Pooled inter-token gaps below exclude reference/warm-up blocks and use the faster
neighboring eager speculative control. Per-request percentile summaries are
retained in the receipt and full raw summaries; pooling is not a substitute for
individual-request tails.

| Corpus / campaign | Mode | p50 gap | p95 gap | p99 gap |
| --- | --- | ---: | ---: | ---: |
| Short / 1 | Eager | 6.840 ms | 10.296 ms | 10.662 ms |
| Short / 1 | Graph | 6.830 ms | 10.278 ms | 10.627 ms |
| Short / 2 | Eager | 6.828 ms | 10.281 ms | 10.652 ms |
| Short / 2 | Graph | 6.823 ms | 10.258 ms | 10.622 ms |
| Long / 1 | Eager | 6.585 ms | 11.138 ms | 11.321 ms |
| Long / 1 | Graph | 6.573 ms | 11.112 ms | 11.291 ms |
| Long / 2 | Eager | 6.583 ms | 11.140 ms | 11.323 ms |
| Long / 2 | Graph | 6.570 ms | 11.113 ms | 11.303 ms |

Graphs slightly reduce observed gaps but retain speculative pair-delivery bursts:
41.2% short / 49.5% long gaps are below 0.1 ms. The throughput result does not
establish better interactive scheduling or HTTP latency.

Peak GPU usage is 18.91 GiB; maximum sampled temperature is 86°C. Busy-sample mean
board power is 266–272 W across campaigns; this covers the combined experiment,
not separate per-mode energy. All campaigns report uncontended execution and valid
NVML monitoring. Source and binary hashes match after execution. No power limits,
clocks, drivers or global packages were changed.

## Reproduction

```sh
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_SHORT_B2" --learned --row-attention --spec-graphs \
  --out "$NEW_SHORT_CORRECTNESS"
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_LONG_B2" --learned --long-output --row-attention \
  --spec-graphs --out "$NEW_LONG_CORRECTNESS"
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --queue-width 2 --speculation --row-attention --spec-graphs \
  --out "$NEW_SHORT_TIMING"
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --queue-width 2 --speculation --row-attention --spec-graphs \
  --long-baseline "$FROZEN_LONG_B2" --out "$NEW_LONG_TIMING"
```

Native source: `74391aaa1eb4c3a6edd1012ace98be156448ea01`.
Hardware: core-1, RTX PRO 6000 Blackwell Max-Q,
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, driver 620.70.10,
CUDA 13.5.37 / sm_120a, unchanged stock 300 W power limit.
Model: `/data/models/safetensors/inkling-2-mini-c9d028302cd0`.
Frozen short baseline: `/data/scratch/ifn-batch2-reference-20261203/mma-queue-isolation2-01`;
long: `/data/scratch/ifn-mma-long-width2-20261203-01`.
The existing >=32 GiB free-memory guard, exact process snapshot, serialized GPU
lock and NVML timing monitor remain enabled. No forced GPU timeout or kill is used.

Raw artifacts and the pinned source archive are retained under
`/data/scratch/ifn-spec-graphs-20261205` and mirrored at
`/Users/mark/artalis.io/data/ifn-spec-graphs-2026-12-05`.

This qualifies only fixed B2 greedy one-proposal native target/head graphs on the
tested device and corpora. Sampled decoding, actual maximum-context occupancy,
B4, graphing the draft/verifier, provider/HTTP integration and other GPU
architectures remain separate gates.

The [machine-readable receipt](batch-speculative-graphs-2026-12-05.json) pins
source, model/tokenizer/MTP, binaries, raw records and telemetry. Controller-side
reassessment independently reproduces both correctness summaries and all four
timing summaries, retaining full raw token timelines outside Git. The final
assessment-only change corrects a pending-graphs label and adds its regression;
the native source remains the revision above.

Host, installed-consumer, installed-contract, focused receipt/graph-owner tests,
lint, reference-free and extracted release checks passed. Native source CI passed
all 18 reported checks, including Linux sanitizers and Windows host builds.


vLLM was stopped through hsctl job `hs-job-service-stop-9d45533d` and restored
through `hs-job-service-start-28542ba7`. Before handoff, `/health` returned HTTP
200, the unit was active/running and `NRestarts=0`; both original TP workers were
resident again. No direct systemd mutations, kills, gateway changes, host installs
or power/clock changes were made.
