# B=4 MoE target-selection profile — 3 December 2026

This research pass observes the qualified grouped MMA implementation. It does
not implement grouped experts, change numerical policy, or alter the frozen
B=2/B=4 throughput baselines. No production source, CUDA kernel, public ABI,
serving policy or dependency is changed.

## Executed findings

| Decode step | Active lanes | Expert-selection redundancy | MoE projection union / elapsed GPU window | MoE exclusive occupancy / window | Router union / window |
|---|---:|---:|---:|---:|---:|
| 16–23 | 4 | 29.13% | 41.24% | 37.43% | 7.35% |
| 1,024–1,031 | 4 | 26.89% | 40.57% | 36.83% | 7.21% |
| 2,048–2,055 | 4 | 29.97% | 40.23% | 36.51% | 7.16% |
| 4,096–4,103 | 1 | 0% | 29.23% | 26.60% | 6.78% |

Across the three full-cohort windows, 68.98–72.37% of selected expert/visit
instances serve one lane, 17.79–21.50% serve two, 6.06–7.25% serve three and
1.55–3.08% serve all four. The complete distributions, including each visit,
are in the [machine-readable receipt](moe-profile-2026-12-03.json). Reuse is
computed independently at each visit; experts in different layers are not
mistakenly treated as sharing weights.

Each full-cohort capture contains 15,504 kernels, including 3,072 up/down
projection kernels and 3,072 router kernels. The tail has 4,752 kernels, including
768 projections and 768 router kernels. Count checks reject truncated exports.
The elapsed GPU windows are approximately 102–105 ms for B=4 and 37.6 ms for
the tail. Each is one bounded instrumented sample, not a repeated throughput
benchmark or a speedup estimate.

CUDA launch APIs consume about 42 ms of summed CPU call duration per full-cohort
capture, overlapping GPU execution and including profiler interposition. Copy
API durations also include waits for queued work: they must not be interpreted
as packing cost. The actual recorded full-cohort device copies total 96 D2D
calls (884,736 bytes, about 90 microseconds summed device time), plus small H2D
and D2H transfers. These copies span the whole forward path; no expert-specific
packing/scatter cost is claimed. API groups and device copies remain separate
in the receipt.

Timing and routing campaigns exited zero after 265.59 s and 258.15 s respectively.
Both reproduced all eight frozen output files, all four complete natural MMA
sequences, four padded-solo baselines, a collocated replay and four final legacy
replays. These observers deliberately do not repeat the full earlier masking
suite and cannot replace it. NVML observed owned GPU work, no foreign activity,
and unchanged resident process snapshots; maximum polling gaps were 0.155 s
and 0.113 s. GPU memory returned to 55,295 MiB / 55,299 MiB on GPU 0 / GPU 1.

The B=2/B=4 throughput and long-output executables were copied into an external
read-only executable archive and verified against their recorded SHA-256 values.
The final observer rebuilds also match the measured binary hashes after replacing
literal expert-array bounds with the existing canonical geometry constant.
No inference rerun or baseline remeasurement was needed for that identical binary.

## First implementation candidate

The existing `ifn_cuda_moe_up_tc_kernel` and `ifn_cuda_moe_down_tc_kernel` already
accept up to eight rows and deduplicate matching expert selections internally.
Their launchers are currently invoked once per active lane by the grouped
forward. The cohort already owns contiguous routing IDs, routing weights, inputs,
expert activations and output rows.

First try one grouped expert phase through those existing kernels and buffers.
Do not introduce a host sorter, new matrix format, general dispatch framework or
new CUDA kernel before testing this reuse path. Preserve the top-k contribution
order, private history and explicit numerical profile. Validate teacher-forced
operator results and exact frozen natural outputs; investigate any difference
rather than changing goldens. A single-lane tail must also be measured, since
inactive fixed-width rows could add work without sharing useful weights.

Measure the candidate with matched control/candidate/control repetitions against
the frozen B=2 and B=4 executables, recording aggregate throughput, per-request
latency and actual dispatch/copy counts. The existing overall grouped-path
promotion gate remains separate from deciding whether one additional operator
provides a repeatable gain. The observations above justify this prototype;
they do not establish its performance or numerical equivalence.

## Validation

Native timing and routing builds/runs, strict export/occupancy/frozen-token
analysis, CPU regression checks, all-width state checks, frozen singleton launch
traces, lint and source packaging passed. PR #87's eleven CI checks are green,
including Linux sanitizers/fuzzing; the new profiling PR has its own CI gate.
GPU kernels and serving behavior were not modified.

## Measurement contract

Reuse the four frozen long-output tasks and exact model/tokenizer from the
[long-output qualification](mma-long-output-2026-12-03.md). At physical width
four, capture eight iterations beginning at decode steps 16, 1,024, 2,048 and
4,096. The first three windows have all four lanes active; the final window is
an explicit single-lane tail. These are absolute positions, not equal fractional
progress through every response, and the synthetic structured-output corpus is
not a general traffic distribution.

Two separate native executables share the same unchanged arithmetic:

- Timing: Nsight Systems captures the complete forward path in each bounded
  window, without route-ID readbacks. All four padded-solo baselines, one complete
  collocated replay and four final legacy replays must succeed.
- Routing: existing numerical taps read the eight selected experts from each
  active lane at each of 48 visits. Per-visit synchronization is deliberately
  confined to this diagnostic. Record all 384 visit histograms per window,
  including zero-selection experts and occupancies one through four.

Both observers must reproduce all eight frozen raw output files. Publication
also requires their complete natural MMA token sequences to equal the frozen
B=4 token baseline, rather than only matching a new observer-local reference.
NVML monitors the owned process tree and explicitly admitted resident processes;
foreign activity, missing own activity, excessive polling gaps or changed process
snapshots invalidate attribution. Existing idle vLLM stays loaded. GPU 1,
services, drivers and power/clock settings remain untouched.

Kernel durations overlap under PDL. Report projection union time and its share
of the captured wall interval, as well as exclusive MoE occupancy after removing
other-kernel coverage. Summed kernel, CUDA API and copy durations are retained
but must not be added into an exclusive wall-time budget. Whole-window copies
include existing dense/head/history operations, not just expert work.

There is no grouped-expert dispatch/packing/scatter implementation to time.
Candidate overhead is explicitly unmeasured, not zero. Selection redundancy is
a potential reuse opportunity, not measured DRAM savings or a speedup forecast.
No grouped-expert numerical contract is qualified by these observations.

## Reproduction

Use a new evidence root and the external, passed B=4 long-output baseline:

```sh
python3 tools/run_moe_profile.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --baseline "$FROZEN_B4" \
  --mode timing --out "$NEW_ROOT/timing"
python3 tools/run_moe_profile.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --baseline "$FROZEN_B4" \
  --mode routing --out "$NEW_ROOT/routing"
python3 tools/analyze_moe_profile.py "$NEW_ROOT" "$FROZEN_B4/run.jsonl" \
  > "$NEW_ROOT/summary.json"
```

The optional toolkit builds live in `mk/qualification.mk`; normal CPU tests do
not require CUDA or Nsight. Frozen performance clients remain separate targets.
