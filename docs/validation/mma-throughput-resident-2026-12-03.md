# Monitored resident-weight MMA throughput — 3 December 2026

Both repeated campaigns clear the predeclared >10% combined-path performance gate.
Resident vLLM weights did not prevent measurement: sampled NVML process activity
observed our worker running and detected no foreign activity. This is a **native,
teacher-forced eager comparison**, not generated-task, CUDA-graph or HTTP-serving
qualification. Grouped MMA is not promoted to production by this result.

## Matched work and measured results

Each campaign loads one model, then runs three workload pairs with a warmup
control/candidate/control block and ten measured bracketed blocks per pair.
Two campaigns supply 20 measured blocks per pair in total. The arithmetic/prose,
C/JSON and extraction/retrieval prompts are existing public benchmark fixtures;
the longest prompt has 8,844 actual tokens, with 32K reserved history per lane.

Both paths consume identical captured token targets and perform identical numbers
of decode steps. The control executes independent complete eager B=1 forwards and
B=1 LM heads. The candidate groups dense projections, controllers and the head,
while retaining independent histories and stateful work per lane. No operator
body, production dispatch, weight/KV format or golden was changed.

| Workload pair | Control aggregate tok/s, runs 1 / 2 | MMA aggregate tok/s, runs 1 / 2 | Paired median gain, runs 1 / 2 |
| --- | ---: | ---: | ---: |
| Arithmetic / prose | 238.36 / 238.83 | 265.24 / 265.69 | +11.29% / +11.23% |
| C / JSON | 236.13 / 236.38 | 288.31 / 288.47 | +22.06% / +22.02% |
| Extraction / retrieval | 224.98 / 224.77 | 272.49 / 272.13 | +21.07% / +21.03% |

Rates are aggregate **teacher-forced decode steps per second**, excluding prefill
and history handoff. Unequal natural target lengths and tail occupancy are retained
identically in controls and candidate. Candidate argmax disagreement is recorded;
its predictions do not choose benchmark length or continuation. Controls must
reproduce every legacy target; all measured control disagreements were zero.
Teacher forcing is not evidence that generated responses are correct.

Gains use the faster of the two adjacent controls. The representative C/JSON pair
was selected before measurements, not selected for its observed score. Its
bootstrap 95% median-gain intervals are **[21.99%, 22.08%]** and
**[21.97%, 22.04%]** (10,000 resamples with fixed seed). Timing CV across each
panel's measured controls/candidate stayed below **0.093%**, within the predeclared
3% stability threshold. All three pairs exceed 10% in both campaigns; the
representative clears the predeclared gate and confidence intervals exclude zero.
Six post-campaign singleton replays also passed. This does not replace the full
legacy release suite or the new profile's independent held-out quality gates.

## Hardware and resident workloads

- RTX PRO 6000 Blackwell Max-Q GPU 0, 96 GB, UUID recorded in the JSON receipt.
- Driver 620.70.10, CUDA 13.5.37, native target 120a; existing 300 W power limit.
- Both pre-existing vLLM worker PIDs remained present; no service, clocks, power
  limit, driver or host configuration was changed. GPU 1 remained outside our run.
- Test allocations left a minimum observed **23.30 GiB free** on GPU 0. After
  cleanup, usage returned to 55,295 MiB, matching the resident-only observation.
- During timed intervals, observed SM clocks ranged 1,950–2,295 MHz; memory clock
  stayed 13,365 MHz. Control/candidate median SM clocks differed by at most 15 MHz
  per campaign. Sampled power ranged about 204–301 W and temperatures 40–84 °C
  across the cold/warm campaigns. Existing clock-policy reason masks 0x4/0x400
  were recorded; adaptive clock/power policy remained enabled. These are sample
  ranges, not per-token energy or a continuous thermal-soak qualification.

## Monitoring and admission

`tools/run_mma_throughput.py` is a separate, explicit monitored benchmark entry.
It does not weaken the ordinary idle-device guard or reclassify the earlier
shared-correctness run. It requires the exact operator-admitted resident PID set,
32 GiB initially free, the existing exclusive experiment lock, a fresh checked
build and new output directory. Native preparation retains its 8 GiB headroom
check. Unknown/restarted contexts, preflight foreign activity, process-sampling
errors or lack of a positive utilization sample from our worker invalidate the
campaign. Activity detected during a run invalidates its measurements; the finite
worker is allowed to finish rather than force-killing queued CUDA work.

NVML process samples are polled about every 100 ms, with clock/power/temperature/
memory telemetry about every 500 ms and pre/post sampling windows. Our process
had positive activity samples in both campaigns; foreign activity samples were
empty, and resident PID snapshots were unchanged. Maximum saved telemetry gaps
were 0.565 s / 0.510 s. The current runner additionally invalidates polling gaps
above 1.5 s; retained telemetry for both executed runs passes that bound. The
current evaluator also rechecks monotonic timing boundaries. Executed tool bytes
and their hashes are archived externally alongside raw receipts; analysis-source
hashes are retained separately.

This is sampled process-utilization evidence, **not an exhaustive CUDA kernel
trace**. NVIDIA documents that the API returns per-process samples with nonzero
recent utilization; unsupported sampling fails rather than being treated as idle.
See [NVIDIA's process-utilization API](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html).
No inference is made from memory residency alone.

## Reproduction

Use an explicitly approved live PID snapshot and a new external evidence path:

```sh
python3 tools/run_mma_throughput.py "$MODEL" \
  --gpu "$INKLEBERRY_TEST_GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" \
  --out "$EVIDENCE/mma-throughput-resident"
```

The tool performs two campaigns without automatically retrying rejected samples.
It preserves model/tokenizer, source, binary and raw receipt hashes, forced token
sequences, per-block timings, process-utilization samples and telemetry. A negative
performance gate remains a negative result, even if execution itself completed.

Five new CPU regressions cover matched work, invalid monitor/process receipts,
wrong dispatch/step counts/timelines, resident-but-idle versus active processes,
and unsupported NVML sampling with cleanup. Existing focused suites, host-client
compilation, lint and source packaging pass. GPU results above are executed, not
inferred from those unit tests. Subsequent semantic/coding and independent
teacher-forced reference qualification remain required before profile promotion.

[Machine-readable evidence](mma-throughput-resident-2026-12-03.json).
