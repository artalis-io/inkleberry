# Small P4 cache retention and prefill interference

Follow-up to [independent decode](independent-pair.md) at
`db5336b7d530ed9e76abe7c25ef0900268e1f278`. Native test clients only.
Small remains experimental. The installed provider still accepts one request.
Mini, CUDA math, model precision and public interfaces are unchanged.

## Why the second prompt matters

The original scan seeds eviction scores from the last prompt. A second
admission overwrites the first request's scores, even though its history is
still live. The AB control previously spent 6.23 of 9.59 decode seconds in
staging. Removing that whole interval at zero cost would allow about 76
aggregate tok/s. That loose ceiling includes unavoidable work. Cutting the
interval by a fifth at fixed other costs would give about 31 tok/s.

A is the held template and B is repository code. Each has 8,192 input tokens
and 129 predictions. Each paired tick commits two independent predictions.
The 256 useful decode tokens exclude first predictions. No prefixes, MTP
or lookup drafts. The native harness checks each token and SHA-256 of its
full logit vector against the corresponding isolated execution. The first
four predictions of each full prompt also have a pinned external control.

The capture executable records layer, count, prompt flag and raw expert IDs
in native 32-bit integers. Treat traces as private workload data. Offline
replay splits by expert parity and encoding, with 3,400 NVFP4 slots per GPU
and **560 and 640** MXFP8 slots respectively. The current layer is protected.
Eviction takes the lowest score, breaking ties by oldest access. Prompt scores
change even for resident experts absent from the prompt. Missing that last
detail or assuming identical slot counts failed the byte comparison.

The candidate adds the live peer's score to the new prompt seed and caps
the sum at 28. Each decode hit adds four up to 31, once per distinct expert
per tick. Only eviction metadata changes. No extra GPU buffer or weight copy.
A maximum instead of a sum predicted 202.71/201.77 GiB of AB/BA decode
uploads. Halving scores every eight ticks predicted 241.36/240.02 GiB.
Only the capped sum went to the GPUs. Replay matched all eight native
prompt and decode upload totals exactly, including the return to control.

## Grouped execution

One loaded worker ran isolated A and B, then AB and BA under each policy
in order. Prompt time plus decode sums the timed compute calls, excluding
test validation, teardown and initial loading. Upload counters track expert
payload only. Intervals use nearest rank across 128 ticks. Each user gets
half the aggregate rate while both lanes run.

| Policy | Order | Aggregate tok/s | p50 / p95 / p99 ms | Prompt / decode GiB | Prompt + decode s |
|---|---|---:|---|---|---:|
| Control | AB | 28.71 | 64.75 / 105.24 / 124.28 | 369.06 / 255.86 | 27.777 |
| Control | BA | 30.38 | 64.93 / 86.10 / 97.10 | 326.06 / 229.54 | 25.678 |
| Combined | AB | 33.29 | 57.59 / 82.36 / 99.74 | 362.88 / 196.86 | 26.339 |
| Combined | BA | 32.83 | 59.55 / 81.47 / 86.91 | 367.09 / 196.02 | 26.632 |
| Control again | AB | 28.89 | 63.56 / 105.36 / 132.98 | 351.56 / 255.86 | 27.097 |
| Control again | BA | 30.43 | 62.44 / 91.28 / 98.39 | 326.06 / 229.54 | 25.701 |

Staging fell from 5.58 to 4.37 seconds in AB and from 5.09 to 4.46 in BA.
Attention stayed near 1.63 seconds. The isolated decode calls took
3.066 + 4.200 seconds for the same 256 tokens, about 35.23 tok/s.
BA spent an extra 41 GiB on prompt uploads and finished about 3.7% slower.
Keep this policy opt-in. The two orders are different workloads. There
is only one candidate observation per order, below the six-sample promotion
gate. These inputs also informed the policy selection.

## Alternating scalar control

The second worker repeats the schedule, running all 48 layers of one
history before switching to the other at each tick. It includes a host
copy of both logit vectors to preserve them for validation. Each panel
reported zero grouped layers. Replaying the isolated expert routes in
that order reproduced every upload counter across another eight panels.

| Order | Scalar control before / after tok/s | Scalar combined tok/s | Scalar combined p95 ms | Grouped combined tok/s |
|---|---:|---:|---:|---:|
| AB | 22.19 / 23.32 | 24.87 | 103.26 | 33.29 |
| BA | 23.16 / 24.68 | 26.56 | 94.86 | 32.83 |

Grouping gained 34% and 24% over alternating with the same retention.
Decode uploads differed by less than 0.1% between execution strategies.
The shared-cache penalty remains large. Isolated decode used 88.85 GiB
in total versus about 196 GiB for combined pairs. A combined grouped
request got 16.4–16.6 tok/s while its peer was active. Keep sequential
execution available and avoid promising a throughput gain over completing
one request at a time. The next comparison should isolate prefill scan
admission from decode scoring and include unrelated new workload pairs.
## Prefill while another request decodes

The mixed schedule loads a survivor in slot 1 and starts a fresh prompt in
slot 0 with combined retention. It yields to one survivor decode after each
of the first 47 layers. Prompt row count stays unchanged. Device-resident
handoff leaves the second host frame bank available for the borrowed scalar
forward. The owner swaps private histories and restores them on return.
The outer forward keeps its error latch set. A failed yield invalidates the
admission and poisons the cohort. There is no recursive scheduler entry.

| Incoming / survivor | Incoming prompt ms | Survivor p50 ms | p95 ms | Maximum ms |
|---|---:|---:|---:|---:|
| A / B | 11,644 | 237 | 333 | 388 |
| B / A | 12,582 | 248 | 401 | 427 |

All 94 borrowed predictions and logit hashes matched isolated execution.
Both lanes also matched on the next two paired ticks in each order. The
48 intervals per run start at admission, include oracle checks, and end
at the first validated paired tick. The last interval includes final
normalization, the incoming head and the paired decode. Both requests
retired cleanly.

The earlier uninterrupted refill paused one survivor for 8.40 s under
different cache conditions. The largest observed gap here was 0.427 s.
This bounds work by layer, without guaranteeing a wall-clock deadline.
The fresh prompt pays for all 47 extra decodes. Prompt elapsed time includes
their validation. The late layers deserve attention before interactive use.
No user-visible streaming, mid-layer cancellation, dynamic admission, short
survivor retirement or device fault injection is exercised by this schedule.
## Reproduction and limits

Use the [P1 environment](persistent-worker.md) on an exclusively reserved
pair. The following commands reproduce the sequence using the combined
test harness. Each invocation checks both GPUs and takes the reservation
lock. Output directories must be new.

```bash
make -j6 check small-admission-check install-contract-check
make audit-check
bash test/small_persistent/build.sh resident capture
bash test/small_persistent/build.sh resident pair
for mode in capture retention mixed serial; do
    bash test/small_persistent/qualify-pair.sh resident "study-$mode" "$mode"
done
python3 -B test/small_persistent/replay.py study-capture/picks.bin study-retention/results
python3 -B test/small_persistent/replay.py --serial study-capture/picks.bin study-serial/results
```

The measured runs used separate incremental client builds, GPU guards,
the same lock and the same verified P4 resident libraries. All ran on
core-1 with two RTX PRO 6000 Blackwell Max-Q GPUs, 300 W limits, driver
620.70.10, CUDA 13.5.37, GCC 13.3 and six OpenMP threads. The source
checkpoint was `inkling-2-small-885d78bfca61`. Raw files are in the private
lab at `$campaign/p4-retain`. The binaries ran as
`timeout 15m <binary> "$MODEL" requests [mode]`. Each row is a separate
process. Initialization is excluded.

| Log | Binary and mode | SHA-256 of executable |
|---|---|---|
| capture.log | resident/capture | `e6200eb8c1687ca455a866b3070574a1da3f00e196596033f5eaf17758b74663` |
| keep.log | resident/pair --retention | `f9957a92231f310c91a887d1193d2a61ffae284993bc9cab14611b6fe413ac71` |
| mixed.log | slices/pair --mixed | `765dc9b2782958bc543bf8a4151a4f6c208c78033a1e5b3980c6ed50709e5be6` |
| serial.log | control/pair --serial | `3f5a73dced868c314d43542a992729d62d817aede99659f1881de76ab1902a68` |

The immutable inputs and resident library match [P4](independent-pair.md).
The pick trace SHA-256 is
`3934572bcb90d64d3d20b3c6326284caa843811d9c7ddfccdfccc2294df98cf9`.
See `lab.inventory` for toolchain and hashes. Resource sampling in
`resources.log` started partway through retention. Per-panel device snapshots
are observations after completion and cannot bound transient memory.

The signed client revision is `060aa7d5a4ed9eb44a87fb6cfa913594053bff44`.
The later scalar replay extension changes only the offline analysis. The
original P4 report still parses. Truncating the final result and altering
one upload byte were rejected in separate negative checks. Local host,
admission, installation, lint and audit checks passed. All four guarded
native runs exited successfully. The final GPU readings were 2 and 26 MiB.
No service state was changed. The new wrapper modes were syntax checked
and the underlying commands exercised individually. No hosted CI, full
release qualification or serving soak was run for this feasibility study.

The [scan experiment](pair-scan.md) tests the two objectives separately on six new prompts.
