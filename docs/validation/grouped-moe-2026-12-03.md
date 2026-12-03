# Existing-kernel grouped MoE — 3 December 2026

The private grouped forward now reuses the existing row-aware router, expert up
and expert down kernels. It introduces no CUDA kernel or change to kernel
mathematics. The production singleton, public ABI, serving scheduler, weights,
quantization, KV precision, goldens and default execution policy are unchanged.
This remains native fixed-cohort research, not serving promotion.

## Implementation and ownership

`test/moe_grouped.h` replaces repeated lane-level expert phases with one existing
multi-row expert phase when two or more lanes are active. It binds the existing
contiguous cohort routing IDs, routing weights, inputs, expert activations and
outputs. No new allocator, packing format, host sorter or GPU workspace is added.
Attention, recurrent history, positions, rings and post processing remain private
to each sequence. These are one-token-per-sequence rows, not the original temporal
prefill workspace; CPU sentinel tests flatten every lane/top-k/feature boundary
and verify that activation rebinding leaves history pointers unchanged.

When only one lane is active, use its original row-bound expert phase. The dense,
controller and head profile remains fixed. This is the same existing expert
kernel family and accumulation policy, not a fallback to the legacy dense
arithmetic. Probes explicitly force the full-width expert path during solo cases
and compare it with the original path before restoring the selected single-row
execution. Thus late occupancy changes cannot silently select an unqualified
numerical profile.

`single_lane_steps` and `grouped_steps` receipts must match sequence lengths,
masking and EOS. Their expected values are independently derived from the longest
and second-longest output lengths. These count authoritative dispatch decisions;
probe builds additionally run diagnostic reference calls. Timing builds exclude
all reference execution and readbacks.

## Numerical and state gates

At generated-token counts 1, 17, 65, 1,025, 2,049 and 4,097, compare identical
operator inputs through per-lane and grouped execution at every one of 48 visits.
Require bitwise equality of all eight routing IDs and weights, every FP16 expert
activation and every FP32 expert output for each active lane. No tolerances,
golden changes or numerical-policy adjustments are allowed.

The short corpus is the same eight requests used by the frozen B=2/B=4 scaling
benchmarks. It exercises padded solo lanes, row permutations, repeated cohorts,
peer masking, recovery and final legacy replay. Long qualification reuses all
four frozen 8,192-budget tasks, natural EOS, at least 2,048 generated tokens per
response, three co-located repeats and peer masking after token 1,024. Full
natural MMA token sequences must match the published frozen baselines, not just
newly captured candidate references. Per-field device redzones remain mandatory.

## Rejected first policy

Always using the physical expert width is numerically valid on the executed
corpus, but is not selected:

| Width | Frozen-MMA control tok/s, two campaigns | Always-full-width MoE tok/s | Incremental gain |
|---|---:|---:|---:|
| B=2 | 273.70 / 273.36 | 271.25 / 270.89 | −0.89% / −0.91% |
| B=4 | 314.53 / 314.70 | 335.69 / 336.01 | +6.75% / +6.77% |

Padded-solo B=4 steady token intervals increased from about 4.6 ms to 6.0 ms.
Inactive expert rows have no useful cross-request reuse. This observed regression
motivates the explicit single-active-lane rule; it was not hidden by reporting
only aggregate B=4 throughput. Original source/binary snapshots, failed gain
checks and all measurements are retained externally. Source checkpoint:
`4ade57c`; occupancy-aware dispatch checkpoint: `d2f4793`.

The original full-width variant passed 68 B=2 / 46 B=4 short trials and 9,504 /
6,432 sampled operator checks, plus the full B=4 long suite (15 trials, 3,984
sampled checks). Numerical validity alone did not justify accepting its latency
and B=2 regression.

## Selected-policy results

| Width | Frozen-MMA controls, campaigns 1 / 2 | Selected MoE, campaigns 1 / 2 | Paired incremental gain |
|---|---:|---:|---:|
| B=2 | 273.58 / 273.31 tok/s | 288.55 / 288.25 tok/s | +5.47% / +5.48% |
| B=4 | 314.34 / 314.57 tok/s | 335.66 / 335.77 tok/s | +6.79% / +6.75% |

Both widths pass both monitored campaigns, frozen prediction checks and the
predeclared incremental confidence/variation gate. This is a repeatable gain,
below the illustrative 14% hypothesis; it is not presented as that prediction
being reproduced.

| Width | Control per-request steady p95 range | Selected per-request steady p95 range |
|---|---:|---:|
| B=2 | 7.00–7.35 ms | 6.68–6.96 ms |
| B=4 | 12.31–12.68 ms | 10.72–11.28 ms |

These are nearest-rank quantiles of pooled native token intervals from twenty
measured repetitions for each of the eight requests. Exclude the first interval,
which includes sequential peer prefill/handoff. Choose the faster whole-cohort
neighboring control for each bracket, not the fastest individual request. This
is not HTTP latency or TTFT. Single-active B=2 p95 intervals remain essentially
unchanged: 4.276 / 4.652 ms control versus 4.278 / 4.653 ms candidate for the two
requests with solo tails. Padded-solo B=4 long-run medians are again 4.57–4.66 ms,
matching the frozen observations. The latter are correctness-run observations,
not an independently monitored latency promotion.

| Qualification | B=2 trials / sampled visit checks | B=4 trials / sampled visit checks |
|---|---:|---:|
| Short mixed requests | 68 / 9,504 | 46 / 6,432 |
| Long natural outputs | 18 / 4,608 | 15 / 3,984 |

All 147 trials and 24,528 sampled visit checks pass. Short qualification includes
eight independent solo references and eight final legacy replays at each width;
long qualification includes four of each. Complete natural long-output sequences
match the frozen baselines and each other across widths, with lengths 3,411 /
5,247 / 2,720 / 3,733 tokens. No golden or expected task answer was changed.

Sampled additional device memory is unchanged from the frozen baseline:
17.73 GiB at B=2 and 19.19 GiB at B=4; minimum sampled free memory is 23.30 /
21.84 GiB. Sampling is not a guaranteed continuous peak. After all jobs, GPU 0
returns to 55,295 MiB and untouched GPU 1 to 55,299 MiB, with only the original
resident processes present and zero observed utilization.

The [machine-readable receipt](grouped-moe-2026-12-03.json) retains distributions,
confidence intervals, per-request p50/p95/p99, source/model/binary identities,
monitoring reports and raw evidence hashes. Raw artifacts and the receipt
collection script live under the external artifact root recorded there.

## Direct launch/copy evidence

The separate probe-free Nsight observer also passes frozen output/token checks
and monitoring. Across each fully active eight-step window:

- Total kernels decrease from 15,504 to 10,896 (29.72% fewer launches).
- Expert up launches are `[144,32,1]`, showing four sequence rows. The tail uses
  `[144,8,1]`, showing the original one-row expert path.
- D2D copies remain 96 calls / 884,736 bytes. H2D and D2H counts/bytes are unchanged.
  There is no added packing or scatter transfer.
- MoE projection union time is 28.0–29.0 ms, versus the frozen 42.1–42.2 ms.
  Summed CPU launch-API duration is about 22.6 ms, versus 41.9–43.8 ms previously;
  these CPU durations overlap GPU work and include profiler interposition.
- The single-active tail retains 4,752 kernels, the same copy counts and a
  37.62 ms captured GPU window, matching the frozen bounded observation.

These long-task windows and the eight-request throughput mix are different
workloads. Instrumented window improvements must not be extrapolated into an
end-to-end throughput prediction. The frozen routing diagnostic is reused and
explicitly labeled; grouped router correctness is established separately by
identical-input probes, not claimed as a new route readback collection.

## Executed validation and remaining scope

Real RTX GPU builds, short and long qualification at both widths, two monitored
timing campaigns per width, Nsight launch/copy analysis, all-width CPU row-layout
checks and frozen singleton launch traces passed. Full host/install/reference-free
and release checks passed; focused protocol regressions, lint and source packaging
also passed. The implementation revision's eleven CI checks are green, including
Linux sanitizer/fuzz checks and both Windows compilers. Evidence-only updates have
their own CI run.

The new grouped path has not been qualified on GB10 or Ampere and is not wired
into the public provider/HTTP scheduler. Graphs, speculative batching and continuous
batching remain separate work. Default production inference and the original
single-stream path are untouched.

## Measurement contract

Use the same eight requests and 644 teacher-forced decode steps at each width.
Run two independent NVML-monitored campaigns, each with warm-up and ten measured
old-MMA / candidate / old-MMA blocks per cohort. Controls retain the frozen dense,
controller and head mathematics with per-lane experts. Every control and candidate
argmax trace must match within each bracket, and control traces must match the
published frozen per-request hashes. Model, tokenizer and kernel/forward source
identities are checked before measurement. The frozen executables are preserved
separately; the paired timing control is the equivalent path in the candidate
client, with its frozen predictions verified.

Report aggregate throughput and per-request token-ready latency. The incremental
MoE gate requires positive median gain with a positive bootstrap confidence bound
and timing variation at most 3%. It does not replace or weaken the earlier
combined grouped-path >10% gate. An operator need not independently contribute
10% to be useful. No HTTP, admission, CUDA-graph or speculative performance is
inferred from native decode measurements.

A separate Nsight observer checks actual launch shapes and copy traffic without
probes. Grouped full-cohort expert up launches must use four rows; the single-lane
tail must use one row. Kernel counts reject incomplete captures. The original
routing diagnostic remains explicitly labeled as the frozen routing reference,
not a newly captured grouped-router diagnostic. Kernel union/exclusive times,
CPU API durations and device-copy durations overlap and are not additive costs.

## Reproduction

All model inputs and raw artifacts stay outside Git. Existing resident vLLM
processes must be explicitly admitted and idle; GPU 0 on core-1 is the only test
device. No services, clocks, power limits, drivers or GPU 1 are changed.

```sh
# N=2 and N=4, with a different new output directory for each command.
python3 tools/run_grouped_moe.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --width "$N" \
  --baseline "$FROZEN_SHORT_ISOLATION" --out "$NEW_SHORT_OUTPUT"
python3 tools/run_grouped_moe.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --width "$N" --long-output \
  --baseline "$FROZEN_LONG_OUTPUT" --out "$NEW_LONG_OUTPUT"
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --queue-width "$N" --moe \
  --out "$NEW_TIMING_OUTPUT"
python3 tools/run_moe_profile.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --baseline "$FROZEN_B4_LONG" \
  --mode timing --grouped-experts --out "$NEW_PROFILE_ROOT/timing"
```

Reuse the original routing evidence read-only:

```sh
ln -s "$FROZEN_ROUTING_OUTPUT" "$NEW_PROFILE_ROOT/routing"
python3 tools/analyze_moe_profile.py "$NEW_PROFILE_ROOT" "$FROZEN_B4_LONG/run.jsonl" \
  > "$NEW_PROFILE_ROOT/summary.json"
```

Do not run these GPU jobs concurrently.

## Harness failures retained

The first B=2 native run passed, but its final validator reused baseline records
already annotated by preflight. Revalidation from fresh records passed; a CPU
regression now covers that reuse boundary. An initial long attempt stopped at
prompt loading because the new runner omitted its prompt/output environment
paths. Explicit path propagation, frozen prompt hashes and a regression correct
that setup failure. SSH interruptions were retried only after confirming whether
a worker had actually started. None of these failures was treated as successful
GPU qualification, and their original artifacts remain available.
