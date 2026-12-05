# B2 learned speculative decode: measured throughput

On core-1's RTX PRO 6000 Blackwell Max-Q (GPU 0), the private eager B2
one-proposal DSpark prototype improved aggregate natural-output decode throughput
by **26.5%** in two independent campaigns. It also increased tail token gaps;
this is a native throughput qualification, not an interactive serving promotion.

## Matched measurements

| Campaign | Grouped AR tok/s | Learned speculation tok/s | Median gain | Gain bootstrap 95% CI |
| --- | ---: | ---: | ---: | --- |
| 1 | 288.18 | 364.45 | 26.47% | 26.43–26.51% |
| 2 | 288.51 | 364.88 | 26.48% | 26.45–26.50% |

Each campaign executes eight natural requests in four B2 pairs, with one warm-up
and six measured AR/speculative/AR repetitions per pair. Controls disable draft
computation and draft commit during measured decode; the same model and MTP
sidecar remain loaded. Each speculative timing is compared with the faster of its
two neighboring controls. All four pairs improved: approximately 18.2%, 21.4%,
28.1% and 40.2%. Both campaigns passed the predeclared throughput/stability gate
(CV at most 3%, positive median gain and bootstrap lower bound).

Each campaign accepted **1,626 / 2,292 proposals (70.94%)** over its measured
repetitions. Complete capped target outputs matched all eight frozen grouped-MMA
sequences. Independent AR-prefix draft-state checks and GPU/CPU acceptance checks
passed. There were 176 successful trial records across the two campaigns,
including references and warm-up records; timing summaries exclude warm-ups.
Correctness instrumentation is included in the measured native client.

## Token delivery trade-off

Pooled inter-token gaps below use all 3,900 emitted gaps per mode per campaign,
excluding warm-ups and reference capture. They differ from the separately retained
per-request percentile summaries; pooled tails can hide a short request's tail.

| Campaign | Mode | p50 gap | p95 gap | p99 gap |
| --- | --- | ---: | ---: | ---: |
| 1 | AR | 6.59 ms | 6.87 ms | 7.15 ms |
| 1 | Speculative | 6.13 ms | 9.30 ms | 9.51 ms |
| 2 | AR | 6.59 ms | 6.87 ms | 7.13 ms |
| 2 | Speculative | 6.13 ms | 9.30 ms | 9.52 ms |

Speculation delivers 41.2% of these gaps below 0.1 ms, reflecting paired token
publication. Longer verification cycles raise pooled p95 by about 35%. Median
per-request p95 also worsens (about 6.8 to 9.2 ms). The throughput gate therefore
passes, but a general no-regression latency gate does not. No HTTP, prefill, TTFT,
long-output/context, sampled-distribution or B4 performance claim follows.

## Resources and reproducibility

Peak device usage was **18.90 GiB**. Campaign wall times were 83.21 and 83.36 s,
including loading and qualification work; these are not decode denominators.
Busy-sample mean board power was 239.7 / 260.0 W; peak temperature 72 / 82°C.
Clocks and power limits were unchanged. Monitoring reported no foreign GPU
activity, no polling errors, and unchanged process snapshots. Binary and recorded
source checksums were rechecked after execution and all matched.

Native source: `908c20d7e9031a0ae9bfe698b8da3d78dec77058`.
Binary SHA-256: `64ee1c31b6840f9db262d61d4c93ec106146f9106324d5efc9f867afd0423f79`.
CUDA 13.5 / sm_120a; model, tokenizer, MTP and source hashes are in the
[machine-readable receipt](batch-speculative-timing-2026-12-05.json).

```sh
python3 tools/run_mma_throughput.py \
  /data/models/safetensors/inkling-2-mini-c9d028302cd0 \
  --gpu GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05 \
  --queue-width 2 --speculation \
  --out /data/scratch/ifn-batch-spec-20261205/throughput-01
```

The existing idle-device/free-memory guard and serialized lock remained enabled.
With explicit operator approval, vLLM was stopped through
`hsctl node service stop rtx-85b4 ds41-1017-rig --wait`, then restored through the
matching `start` command. Neither direct systemd mutations nor process kills were
used. The gateway was inactive before the experiment and remains unchanged.

Raw artifacts: `/data/scratch/ifn-batch-spec-20261205/throughput-01` on core-1,
mirrored at `/Users/mark/artalis.io/data/ifn-batch-spec-2026-12-05/throughput-01`.
Earlier connection failures and the earlier preflight refusal remain separate
from these successful runs. The [correctness checkpoint](batch-speculative-frontier-2026-12-04.md)
remains valid; its original performance hold is superseded by this authorized run.

Next: long-output/context qualification and explicit latency policy, followed by
speculative graphs and broader cohorts. Public ABI/HTTP integration and production
promotion remain separate gates. Production kernels and singleton defaults are
unchanged.
