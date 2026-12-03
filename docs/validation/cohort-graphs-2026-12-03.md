# Fixed-cohort forward CUDA graphs

Private B=2/B=4 qualification for the existing grouped MMA/MoE implementation.
This adds no public ABI, HTTP batching, speculative batching or production default.
The released singleton path, CUDA kernels, graph implementation and goldens remain
unchanged. Native evidence below is specific to the RTX PRO 6000 Blackwell.

## Ownership and replay

`test/cohort_graph.h` owns a bounded cache attached to one trial's fixed device
arenas and stream. Keys include the active logical-lane mask, physical row mapping
and forward execution order. Cached graphs never migrate/compact histories.
B=2 permits at most 16 cache entries; B=4 permits at most 128. These are bounds,
not eager reservations: capture occurs on first use of a key and is reused.

Only the forward phases are captured. Token/position H2D uploads occur outside
capture and before each replay. Norm gathering, greedy LM head and output copies
remain on the same ordered stream outside capture. Graphs contain device pointers,
not mutable stack or request-input addresses. Capturing does not execute the
forward; the first real step launches the new executable exactly once.

Both controls and candidates retain identical grouped dense/controller/head
arithmetic and use grouped experts with multiple active lanes, the existing
per-lane expert path with one survivor. Inactive lane rows are cleared as before;
only active histories enter stateful attention/post phases. Mask transitions select
a corresponding graph without changing the numerical profile.

Capture or launch failure poisons the trial: there is no silent eager fallback.
Every successfully begun capture is ended, even if its body reports failure.
Graphs are synchronized and destroyed before their arenas. If retirement fails,
the qualification executable retains the owner until process exit, rather than
freeing referenced memory or attempting another inference. This is diagnostic
process behavior, not a new provider error-recovery contract.

## Measurement contract

The native benchmark uses the same eight-request queue, teacher-forced inputs,
model weights, greedy sampling, physical widths and 32K reserved context as the
frozen grouped qualification. It runs one warmup block plus ten ordered
control/candidate/control blocks, twice per width. The control is the identical
eager grouped MMA/MoE forward, not released speculative B=1.

Graph qualification does not use a subprocess timeout that force-kills live
CUDA work. Each generation is bounded by its configured token budget; suspected
driver hangs require operator investigation rather than an automatic hard kill.

All cold timing records remain in the raw receipts. Warm summaries exclude a
candidate block that creates a graph and require at least six fully warm queue
blocks. Capture/instantiation host wall time is recorded as `prepare_ns`, including
first launch submission. Warm decode rates and per-request token intervals are
reported separately from cold preparation. Short-output p99 values are estimates;
they are not a serving latency SLO. No prefill speedup is claimed.

Runs are serialized with `/tmp/inference-hillclimb.lock`. NVML monitoring checks
admitted resident processes for activity and preserves telemetry/process samples.
Resident vLLM allocations stay loaded and untouched; any observed foreign GPU
activity invalidates the run. Sampling cannot prove absence of all brief activity.

Natural qualification separately checks the frozen complete token sequences,
physical-row permutations, reversed execution, solo occupancy, cancellation and
released singleton replays. The long corpus uses the existing 8,192-token budget
and complete natural EOS outputs above 2,048 tokens; it does not establish full
32K-context retrieval or HTTP readiness.

## Reproduction

Use distinct new output directories and execute GPU jobs sequentially. Admission
requires an explicitly reviewed GPU UUID, resident process snapshot and free-memory
headroom. Do not copy example PIDs between machines or automatically admit peers.

```sh
make -j8 CUDA_ARCH=120a .build/cohort-graph-2 .build/cohort-graph-4
make cohort-graph-check
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --queue-width "$N" --cohort-graphs \
  --out "$NEW_TIMING_OUTPUT"
python3 tools/run_grouped_moe.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --width "$N" --cohort-graphs \
  --baseline "$FROZEN_SHORT_ISOLATION" --out "$NEW_SHORT_OUTPUT"
python3 tools/run_grouped_moe.py "$MODEL" --gpu "$GPU_UUID" \
  --resident-pids "$PID_A" "$PID_B" --width "$N" --cohort-graphs --long-output \
  --baseline "$FROZEN_LONG_OUTPUT" --out "$NEW_LONG_OUTPUT"
```

`N` is 2 or 4. The runner verifies frozen source/model/input identities and does
not alter model weights, goldens, services, clocks or power settings.

## Evidence

Two independently monitored campaigns per width passed. Each warm summary has
nine queue samples at B=2 or seven at B=4 (all cold blocks remain available).

| Physical width | Eager grouped control | Graph replay | Paired median gain | Median per-request p95, eager → graph |
| --- | --- | --- | --- | --- |
| B=2, campaign 1 | 288.13 tok/s | 291.01 tok/s | 1.014% | 6.755 → 6.685 ms |
| B=2, campaign 2 | 288.35 tok/s | 291.38 tok/s | 1.063% | 6.750 → 6.680 ms |
| B=4, campaign 1 | 335.88 tok/s | 339.26 tok/s | 0.979% | 10.943 → 10.822 ms |
| B=4, campaign 2 | 335.77 tok/s | 339.27 tok/s | 1.036% | 10.951 → 10.815 ms |

These rates count actual forced next-token predictions over the same fixed queue;
they are aggregate native decode rates, not per-request or HTTP rates. Median
per-request p99 improved from approximately 6.78–6.79 to 6.72 ms at B=2, and from
11.12–11.14 to 11.01–11.02 ms at B=4. They remain short-run tail estimates.

The complete queue blocks that created graphs were still 0.3–0.7% faster than
matched eager controls in these runs, with preparation included. Total preparation
host wall time across observed cache keys was 13.9–18.0 ms at B=2 (six captures)
and 49.3–49.7 ms at B=4 (twelve captures). These are sums across keys, not a
per-token or per-request preparation constant. Other short workloads may not
amortize preparation.

Sampled whole-device peak memory was 72.31 GiB at B=2 and 73.81 GiB at B=4,
including the unchanged resident vLLM allocations. Increment above the initial
sample was 17.74 and 19.25 GiB respectively; this includes the model, histories,
scratch, CUDA context and graph resources, not just graph metadata.

| Native qualification | B=2 | B=4 |
| --- | --- | --- |
| Short natural generation/isolation/cancellation trials | 68 passed | 46 passed |
| Long natural EOS/isolation/cancellation trials | 18 passed | 15 passed |
| Long complete output token counts | 3,411 / 5,247 / 2,720 / 3,733 | Identical |
| Long campaign wall time (not a speed comparison) | 513.4 seconds | 583.7 seconds |

All 147 trials matched the frozen natural sequences, including physical-row
changes, inactive lanes, reversed execution, cancellation, solo survivors and
released singleton replays. Long cancellations occur after 1,024 output tokens;
short cancellations occur after four. No kernel/math changes were needed.

The reviewed `2660905` build additionally repeated all 114 short native trials
successfully. Both cards returned to 0% utilization, with only the original
vLLM PIDs 2985662 and 2986011 resident; GPU memory returned to 55,295/55,299 MiB.
No resident process, service, clock or power limit was changed.

The measured gain is small but reproducible. Graph replay does not materially
change the current B=2/B=4 throughput–latency trade-off, and is retained as a
private opt-in building block. It is not a reason to enable public batching or
change the released singleton path.

## Provenance and checks

The [machine-readable receipt](cohort-graphs-2026-12-03.json) contains exact manifests, model/source/binary and raw
output hashes, monitoring reports, frozen-sequence checks, capture costs, latency
summaries and the final device snapshot. Raw artifacts and build logs are under
`/Users/mark/artalis.io/data/ifn-batch-design-2026-12-03/cohort-graphs`, mirrored by
`/data/scratch/ifn-cohort-graphs-20261203` on core-1.

Native timing used `254aa9d` at B=2 and `40d1787` at B=4; natural qualification used
`40d1787`. Reviewed native builds use `2660905`: changes after the first native
campaigns affect diagnostic formatting, poisoned retirement, invalid-mode rejection
and CPU tests, not forward arithmetic or kernels. Final analysis additionally
corrects inherited report labels and reports matched control latency. The new
runner mode disables forced timeout termination; no timeout occurred in any run.

Executed host checks: complete `make check`, installed consumers/contracts,
reference-free build, extracted release checks, clang-format/lint and source
packaging. The new cache lifecycle tests exercise identity/reuse, malformed rows,
begin/body/end/launch/null-executable faults, failed synchronization/destruction,
retained ownership and poisoned retry. They also passed under Linux ASan/UBSan.
Python regressions reject missing graph launches, wrong expert dispatch, incomplete
cold/warm evidence, insufficient warm samples and invalid natural receipts.

There was one Linux Clang build failure: fortified printf is a macro, so embedded
preprocessor directives in its argument list triggered a strict warning. Moving
the diagnostic conditional before the call corrected it without changing CUDA
execution. An initial missing timing printf argument was caught before inference;
SFTP was unavailable, so source transfer used SSH stdin. These setup failures were
not counted as successful qualification.

The [inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill)
was read before use; measurement reused the repository's serialized, monitored
runner rather than executing downloaded scripts. Full reserved-context retrieval,
full-capacity concurrent soak, other devices, B=8 graphs, public batching and HTTP
qualification were not run in this milestone.
