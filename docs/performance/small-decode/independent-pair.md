# Small P4 independent decode on core-1

This experiment uses the [P3 worker](worker-recovery.md) at
`2dfef0ceb00a5b0637c7a82ba63dbffb30a99e6d` as its parent.
The signed code revision is `828dfee83ba512f0014a0953a19e84bba361e52a`.
Two unrelated requests share one owner, one mapped checkpoint, expert slots,
dense banks and prompt workspace. Each lane owns its GPU KV, convolution state,
stream, scratch and position. Both requests contribute one real decode token
per paired step. There is no speculation, temporal verification or prefix reuse.

The native client runs outside the installed provider. No public extension,
Mini path, serving policy, precision or kernel math changes. Small stays experimental.

## Method

The first attempt bound the second sequence like a new dense owner and failed
during preparation. The existing `ifn_small_cuda_sequence_share_dense` attaches
a child before either history starts. Teardown destroys that child first.

The first successful build ran fixed pairs in both orders. The next control
added generation tickets, cancellation, refill and wall timers. It reproduced
the slowdown at 8K. Attention took 16.37 seconds of 24.48 in AB. Eliminating
that entire interval with the other costs fixed would allow 31.59 aggregate
tok/s. The observed ceiling is conditional on this workload and residency.

The independent peer path in `ifn_small_attention_run` bypasses the remote gate.
With retained constants, `ifn_small_device_bf16` then stages slots 3, 4 and 5
in a single-layer buffer. Cycling through 24 layers per GPU invalidates those
entries each step. For 48 layers the implied BF16 traffic per two-token step is
`48 × (6144 + 48 × 16 + 48) × 4608 × 2` bytes, about 2.87 GiB.
This is source accounting, separate from the measured expert upload counters.
The candidate uses the existing packed two-row gate on the peer GPU while
keeping distinct attention cursors. The original staging path remains a control.

Each panel runs isolated A and B before AB and BA. Prompt lengths are 31/47,
1,023/1,025 and 8,192/8,192. Generated lengths including the first prediction
are 5/7, 10/8 and 129/129 respectively. Both lane orders must match every
isolated greedy ID and SHA-256 of every full FP32 logit vector, including
surviving singleton tails. The first four IDs of each full prompt also match
the pinned external fixture. The test uses fixed output budgets.

The timer starts after sequential prompts and excludes first predictions,
hashing, test logging and retirement. Each 8K pair yields 256 useful decode
tokens over 128 ticks. Step times include greedy selection in the instrumented
client. Percentiles use nearest rank. Callback wall times include waits and
cannot separate asynchronous GPU work from transfer overlap. The leading
instrumented control uses a separate process. The trailing control uses the
same worker after the refill trials. Expert-cache contents vary across passes.
These are qualification samples, not independent repeated throughput trials.

## Ownership and scope

The scheduler selects a slot. Admission checks bounds and the entire token
range before synchronous prefill. Each decode tick validates both winners
before publishing either. Retirement requires completion or explicit
cancellation at a synchronous boundary. Only a successful reset permits
reuse. A stale cancellation cannot target the next generation. A failed
prompt, partial step, invalid prediction or failed reset poisons the cohort.
Drain rejects admissions and permits existing members to finish.

The CPU schedules cover pressure, failed admission, partial publication,
invalid output, teardown failure, drain, late cancellation and generation
exhaustion. The existing pinned LaneRetirement and LaneRefill TLC/Lean suites
exercise the same abstract invariants against their existing native batch
guard exports. They do not prove the new Small C adapter or CUDA code.
The Linux GCC and Clang ASan/UBSan schedules passed. The local macOS ASan
runtime stalled during shadow initialization before main and was stopped.

Cancellation here is serialized between steps. Independent tickets are valid
only within one live cohort. Prompt admission occupies the worker for a whole
prefill. No queue fairness, interruptible prefill, HTTP throughput, long soak
or interactive latency guarantee follows from these results.

## Reproduction

Use the environment exports from [P1](persistent-worker.md), the same exclusive
reservation and a fresh output directory. Both GPU idle guards must pass.
The pinned Linux build used CUDA 13.5.37 and driver 620.70.10.

```bash
make -j6 check small-admission-check install-contract-check
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident final
python3 test/small_persistent/pair_report.py final/results
```

The pair binary SHA-256 is
`75d3c6773917340ad8d8aec3592d741505756a822a27ed133d768136a6f11ff0`.
The candidate persistent library SHA-256 is
`1d6e5ccc7a9ecc508a3db4df707d167ffe126c6798eacf5df43ac4521353cabb`.
The two-request fixture SHA-256 is
`dbe270dd3153e81957d55d079e4e8ade70e6bdd4058634a1d684700a25ba81bd`.
The lab at `$campaign/p4-native` holds the leading control in `pair3.log`
and candidate and trailing control in `final/results`. Run the summary
reader only after successful native exit. The original run invoked that
reader separately.

## 8K results and deployment decision

A is the held-out template. B is repository code. The instrumented singleton
runs used 3.198 and 4.537 seconds respectively. Executing these sequentially
gave 256 useful tokens in 7.735 seconds, or **33.10 tok/s**. Sequential
execution can specialize the expert cache after each prompt. The pair must
keep both working sets useful across decode steps.

| Execution | Aggregate tok/s | Per request tok/s | Step p50 / p95 / p99 ms |
| --- | ---: | ---: | --- |
| A alone | 40.02 | 40.02 | 23.90 / 31.94 / 35.18 |
| B alone | 28.22 | 28.22 | 32.34 / 58.73 / 64.26 |
| Leading local gate AB | 10.46 | 5.23 | 188.52 / 223.95 / 245.36 |
| Leading local gate BA | 10.75 | 5.38 | 183.52 / 208.83 / 222.35 |
| Resident gate AB | 26.70 | 13.35 | 70.01 / 108.68 / 124.40 |
| Resident gate BA | 30.67 | 15.33 | 63.56 / 85.98 / 96.48 |
| Trailing local gate AB | 10.42 | 5.21 | 187.60 / 226.98 / 246.73 |
| Trailing local gate BA | 10.77 | 5.39 | 184.04 / 207.47 / 220.12 |

All fixed panels and three refill trials passed. The two full-length resident
pairs matched isolated outputs at 516/516 prediction positions, including
the four first predictions. No generation was retried. The local host suite,
admission checks, install contract and lint passed. The evidence bundle
`inkleberry-small-p4-20261219` includes the controls, candidate, proof
summaries, build fingerprints and checksums. No hosted CI or rollout.

Each resident pair completed 6,144 grouped layer calls. Of 98,304 picks,
97,544 unique layer-step selections remained after grouping. Redundancy
was only 0.77%. The two singleton runs uploaded 88.82 GiB of expert
weights combined. AB and BA uploaded 255.86 and 229.54 GiB respectively.
This includes no prompt uploads. The leading controls had exactly the same
expert byte counts as the corresponding candidate. Attention fell to 1.63
seconds in either order. Staging took 6.23 and 5.02 seconds, respectively.
The change addresses repeated gate staging, leaving the expert working set
as the largest observed cost.

Sampled device usage after the panels was 91.74 and 93.05 GiB against
reservations of 93.57 and 94.02 GiB. Sampling does not bound transient peaks.
The backing store remains the single mapped checkpoint. The qualification
uses both 8,704-position histories with 8,192 input and 512 output limits.

The survivor waited 1.31, 5.84 and 8.40 seconds for 31, 1,023 and 8,192
token replacement prompts respectively, including the first resumed tick
and validation. This is too disruptive to enable interactive refill.
Retain the resident gate in the experimental native pair. Keep the public
Small provider single-request. Before exposing multi-user execution, compare
the existing prefill retention scores with a policy that preserves useful
experts from both prompts. Measure the same inputs under interleaved scalar
decode to separate cache pressure from grouped execution costs. Require
bounded prefill interference and matched numerical checks before admitting
a prompt alongside live decode.

See the [retention and interference study](pair-retention.md) for the matched
alternating scalar control and the layer-boundary prefill experiment.
