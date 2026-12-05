# Long-output speculative qualification: blocked by token mismatch

The long-output B2 gate **failed** on core-1's RTX PRO 6000 Blackwell Max-Q.
The queued timing campaigns did not start. Short-output throughput evidence
remains recorded separately; it does not qualify this longer corpus.

The native binary at `3218d60` uses the existing frozen four-task corpus and an
8,192-token budget, independent draft checks, forced acceptance/rejection,
lane swaps and cancellation at token 1,024. CUDA kernels, production singleton
execution, public ABI and serving are unchanged.

## Executed evidence

The first pair (explicit JSON sequence and copying records) completed its
one-row grouped-AR reference. Its complete **3,411 / 5,247-token** outputs match
the previously qualified long-output grouped-MMA references exactly, checked
against the pinned original raw records.

The first two-temporal-row verifier trial, with forced matching proposals and
both lanes active, failed on the copying lane at **zero-based output index 30**:

```text
spec mismatch pair=0 lane=1 token=30 width=2 policy=0
```

This is not evidence that the learned drafter is at fault: learned proposals had
not yet been tested. It also occurred before cancellation or lane swaps. The run
exited 1 after 73.62 s; source/binary integrity remained unchanged. One AR reference
trial passed and one verification trial failed. Later policy trials, later tasks,
long-output timing and singleton cleanup replay were not completed.

The failure log did not record the actual/expected token IDs or logits. Follow-up
diagnostics now print IDs, temporal row and position. Numerical near-ties,
accumulated numerical differences and state/temporal execution errors have not
been distinguished. Do not waive exact agreement or change kernels/goldens based
on this result. Next isolate the first divergent operator using identical prefixes
and inspect logits/margins against the grouped-AR control.

## Harness review and host checks

Review also found a leftover four-token cancellation publication cap and a
serialization mismatch in the new long timing validator (the historical long
receipt hashes compact JSON, unlike the short receipt). Both were corrected
without changing reference tokens. Neither caused this native failure: the failed
trial had no cancellation and the timing validator never ran. The corrected native
diagnostics/cancellation path has not yet been rerun on GPU.

Focused receipt tests cover late token corruption, missing draft checks,
premature cancellation, incorrect long hashes and incomplete timing schedules.
Focused host tests/build, lint, host/install/installed-contract and
reference-free/extracted release checks passed on implementation checkpoints.
Final-head CI remains authoritative. Host checks cannot qualify GPU numerics.

## Reproduction and recovery

```sh
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline /data/scratch/ifn-mma-long-width2-20261203-01 \
  --learned --long-output --out "$NEW_OUTPUT"
# Only after correctness passes:
python3 tools/run_mma_throughput.py "$MODEL" --gpu "$GPU_UUID" \
  --queue-width 2 --speculation \
  --long-baseline /data/scratch/ifn-mma-long-width2-20261203-01 \
  --out "$NEW_TIMING_OUTPUT"
```

Both use the existing idle-device/free-memory guard and serialized lock. With
operator authorization, vLLM stop/start used hsctl jobs
`hs-job-service-stop-e92dbd2d` / `hs-job-service-start-4d044875`.
No direct systemd mutations, process kills, clock/power changes or gateway changes
were used. Service restoration is verified separately through port 8086 health.

[Machine-readable failure receipt](batch-speculative-long-2026-12-05.json).
Raw artifacts: `/data/scratch/ifn-batch-spec-long-20261205/correctness-01` on core-1,
mirrored at `/Users/mark/artalis.io/data/ifn-batch-spec-long-2026-12-05/correctness-01`.
Preserve the negative result. Do not proceed to speculative graphs or wider
cohorts until the mismatch is understood and the full qualification is rerun.


## Subsequent diagnosis

The [bounded trace and isolated replay](batch-speculative-trace-2026-12-05.md)
identify the first difference in temporal attention partitioning, with identical
KV bytes and a close reasoning-token decision. The original qualification remains
failed; no golden refresh or full-answer correctness claim follows.


## Per-row attention follow-up

The private [per-row variant](batch-speculative-row-attention-2026-12-05.md) now passes 62/62 long-output trials
with exact frozen outputs and measured short/long gains of 14.2% / 28.2%.
The original temporal-attention failure is retained as historical evidence.
Provider/HTTP integration, graphs and broader context/sampling qualification remain
separate gates; this is not production promotion.
