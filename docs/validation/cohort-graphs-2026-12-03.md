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

All cold timing records remain in the raw receipts. Warm summaries exclude a
candidate block that creates a graph and require at least six fully warm queue
blocks. Capture/instantiation CPU time is recorded as `prepare_ns`, including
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

Native qualification is in progress. Final results and executed/pending checks
will be recorded here and in the adjacent machine-readable receipt before this
PR is marked ready.
