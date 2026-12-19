# Small P4 mixed-length admission and slot reuse

Signed native client `bc0cc617945277eda472b4a28ec79704006b2071`.
The experimental harness drives one worker from a bounded FIFO with
two GPU histories. It uses [scan protection](pair-scan.md) and combined
retention. [Synchronous restoration](pair-restore.md) remains disabled.
This exercise covers lifecycle correctness and interference. It leaves the
installed provider, serving stack, numerical profiles and Mini unchanged.

## Schedule

Use six isolated requests as oracles. Keep the same checkpoint and expert
cache loaded for two queue runs, reversing the starting slot. Both runs
admit the next waiting request whenever a slot becomes available. The final
two requests replay earlier inputs after multiple slot generations.

| Queue index | Input | Prompt tokens | Budget | Stop |
|---|---|---:|---:|---|
| 0 | Held 2 | 8,192 | 173 | Completion |
| 1 | Code 3 | 31 | 9 | Completion |
| 2 | Held 4 | 1,023 | 97 | Cancel after token 5 during paired decode |
| 3 | Code 5 | 1,025 | 65 | Completion while request 4 prefills |
| 4 | Code 2 | 47 | 21 | Cancel after token 11 while request 5 prefills |
| 5 | Code 6 | 8,192 | 512 | Completion after surviving two refills |
| 6 | Held 2 | 8,192 | 173 | Completion |
| 7 | Code 3 | 31 | 9 | Completion |

Each new prompt can yield one scalar peer step at each of 47 complete
layer boundaries. Only the prompt uses the future-layer eviction credit.
The peer resumes from its actual position. The cohort verifies its current
generation and pending budget before publication. A normal detach with work
remaining must return BUSY. Cancellation is injected synchronously after a
designated output. No further token from that request may appear.

During prefill the incoming prompt holds the execution owner and the
survivor occupies the other physical history, regardless of logical slot.
The reset guard permits only that peer, keeps the outer failure latch set
and verifies both device histories before resetting position. Subsequent
boundaries skip the retired peer. New admission waits for the outer call
to return. Every recycled slot rejects cancellation via its previous
generation. A partial reset poisons the cohort.

The native client checks tokens, full logit hashes and remaining budgets.
The independent report reader reconstructs the FIFO, yield order, terminal
counts and slot assignments. The two full-length inputs also check the first
four IDs from the pinned external oracle. Truncated prompts use isolated
execution only. Fixed budgets do not simulate natural EOS.

## Results on core-1

All 1,914 queued predictions matched isolated IDs and full logit hashes.
Both orders delivered 173, 9, 5, 65, 11, 512, 173 and 9 predictions.
Twelve requests completed and four cancelled. Of those sixteen requests,
two completed and two cancelled during another prompt. Each run served 290
peer steps during prefill. The full 8,704-position reservation was exercised
by request 5. Neither queue emitted after cancellation or accepted a stale
cancellation. Both ended empty.

| Starting slot | Admission to first token p50 / max | All gaps p50 / p95 / max | During prefill p50 / p95 / max |
|---|---|---|---|
| 0 | 5.33 / 9.72 s | 61 / 186 / 397 ms | 98 / 224 / 397 ms |
| 1 | 5.32 / 9.63 s | 61 / 181 / 407 ms | 97 / 215 / 407 ms |

Each order contributes eight admissions and 949 subsequent gaps, with
nearest-rank percentiles. Gaps include oracle checking and harness logging.
Admission starts when the owner takes a request from the queue. It excludes
waiting in the queue. These are native observations from one execution per
orientation, without network, client, or hard real-time guarantees.

The four cancellation hooks retired the peer in 0.003–0.006 ms measured
from delivery of the triggering token. This excludes the wait until a safe
boundary. Request 4's slot then sat idle for approximately **7.23 and
7.16 seconds** while request 5 finished prefill. The estimates subtract
the ten peer yield intervals from request 5's admission time. Retirement
safety and admission latency are separate properties.

Keep this schedule experimental. Before provider integration, bound or
explicitly account for this queue delay and test asynchronous cancellation
arrival, output backpressure and shutdown. An additional request cannot
borrow the resident prompt workspace while it holds a suspended prefill.

## Verification and reproduction

Use the [scan environment](pair-scan.md) and a fresh output directory.
Both reserved GPUs passed idle checks. The six post-oracle memory samples
were 91.74 and 93.05 GiB. Sampling does not establish a peak. Both GPUs
returned to 2 and 26 MiB after the run. No services were changed.

```bash
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident study turnover
python3 -B test/small_persistent/pair_report.py study/results turnover
make -j6 check small-admission-check install-contract-check
make audit-check lint
make formal-lanes-check
make formal-refill-check
```

The lab is `$campaign/p4-turnover` on core-1. Input SHA-256 matches
the scan study. Output files include `study/summary`, `study/inputs.sha256`
and `resources.log`.

| Artifact | SHA-256 |
|---|---|
| resident/pair | `029dc4a7f850224724036ced945c93b2d975c4885946a5ec32c8c865a5a01271` |
| study/results | `cf90e2f9b74b5fbaeecb3ea9f9b1e8757cd819afe5b59b8f1259d89241a8f197` |

The regenerated summary matched byte for byte. Six deliberate corruptions
were rejected, covering missing output, incorrect disposition, wrong slot,
missing yield, duplicate token index and missing completion. The previous
restoration report still parses unchanged. Host, installation, audit and
lint targets passed. The expanded CPU cohort test passed on macOS and under
GCC and Clang ASan/UBSan on Linux. A separate lab-only mock in `turn-host.c`
passed ten schedules including both device reset failures, incorrect slot
and missing outer prompt. No actual device failure was injected.

The existing LaneRetirement and LaneRefill checks passed with pinned TLC
1.7.4 and Lean 4.19.0 using fresh output directories after the initial
Lean installation lacked Std. Their C guard exports and proofs cover the
existing abstract lifecycle. They do not prove this new native schedule or
the CUDA implementation. Hosted CI and a serving soak were outside this run.
