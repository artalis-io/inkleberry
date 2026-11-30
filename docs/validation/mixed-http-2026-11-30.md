# Mixed native HTTP qualification — 2026-11-30

Both seeded campaigns passed on core-1's reserved RTX PRO 6000 Blackwell Max-Q.
Each loaded one model/session and executed one five-episode warmup cycle followed
by five measured cycles. The cases combine actual 32K prefills, retained 16K tool
histories, queued short requests, per-principal saturation, active/content-stream
disconnects and cancellation of queued work before native execution.

| Seed | Episodes, including warmup | Independent ordinary-response checks | Intended cancellations | Intended HTTP 429s | Clean exit |
|---|---:|---:|---:|---:|---|
| 5090 | 30 | 72/72 | 24 | 6 | Yes |
| 935 | 30 | 72/72 | 24 | 6 | Yes |

Each campaign also validated three setup requests online: two clean deterministic
probes and a real tool call establishing the retained history. Each server admitted
and retired 99 jobs: 75 successful and 24 cancelled. All six queued cancellations
per seed were correlated to their actual admission IDs and did **not** call native
execution. There were no unexpected provider errors, deadlines, incomplete/output-
limited generations, dropped observations or leaked jobs/responses. All subsequent
recovery probes matched the clean baseline's exact content and usage.

The final independent grader also rejected mixed/reused completion IDs and reread
each wire response, lifecycle record and complete public-template token count.
Warmup remains in raw receipts but is excluded from reported timing distributions.

## Measured latency and resource behavior

Five measured repetitions of each case per seed:

| Queued short request | Seed 5090 median / maximum | Seed 935 median / maximum |
|---|---:|---:|
| Behind 32K prefill/tool call | 3.706 / 3.716 s | 3.663 / 3.697 s |
| Behind 16K retained tool result | 1.866 / 1.871 s | 1.870 / 1.874 s |

These are client elapsed times, including queueing and response consumption.
Server-side measured queue maxima were 3.674 and 3.657 seconds. Ordinary recovery
probes took approximately 39–41 ms in these runs. This exposes the current FIFO
head-of-line blocking; it does not demonstrate preemptive scheduling or independent
tenant fairness. Successful progress within existing deadlines is the gate.

Device memory stayed at **17,184 MiB** in all workload samples. Maximum sampled
host RSS was approximately **601.8 MiB**. From the first post-warmup idle checkpoint
to the final checkpoint, each campaign grew by **0.074 MiB RSS**, zero VRAM, zero
descriptors and zero threads. Idle checkpoints remained at 45 descriptors and eight
threads. Sampling every 0.5 seconds is not a guaranteed allocation-peak measurement.
The receipts retain CPU time, utilization, power and temperature samples. Campaign
wall times were 119.25 and 120.43 seconds, including loading, calibration and grading.

## Provenance and executed checks

Driver 620.70.10, CUDA toolkit 13.5.37, Linux x86-64 kernel
7.2.15-76070215-generic; the selected device reports compute capability 12.0,
97,887 MiB total memory and a 300 W power limit. The qualified AR server/provider
artifacts from the preceding native qualification were reused unchanged. Exact
build revisions, binary/model hashes, campaign revisions, final grader revision,
per-case distributions and receipt inventory hashes are in the companion JSON.
Later source changes add explicit GPU metadata and documentation only.

Executed commands follow [the operator guide](../mixed-http-qualification.md), with
seeds 5090 and 935, five measured repetitions and the external paths recorded in
each receipt. Final grading reran both captured campaigns with the stricter
completion-ID and warmup-separation checks. Neither kernels, sampling, numerical
goldens nor production serving policy changed.

Passed: full host/check and installed-consumer suites, direct serving install check
in a fresh build directory, lint/audits, extracted release and custom install
contracts, and 11 adversarial mixed-qualification regressions. A missing existing
Make prerequisite was exposed by the clean install check: the serving consumer
already linked the tools archive, but did not require its installation. That single
dependency is now explicit. No new native sanitizer or cross-GPU campaign was run;
native C/CUDA code is unchanged from the preceding qualified revision.

Two failed harness attempts remain preserved: the first selected tool counting for
a plain chat request and stopped before generation; the second completed 21 episodes
then missed the intended overlap because tokenizer subprocesses consumed the window.
The final harness pre-counts immutable shapes before contention and independently
recounts actual requests afterward. Both attempts failed closed; no prompts,
expected answers, output budgets or runtime code were changed to improve scores.

Receipts live under `/Users/mark/artalis.io/data/ifn-mixed-http-20261130` on the
controller and `/data/scratch/ifn-mixed-http-20261130` on core-1. Synthetic raw
histories and private key files remain outside Git. Servers stopped cleanly; the
selected GPU returned to 2 MiB and the untouched second GPU remained at 26 MiB.

HTTP disables prefix reuse by design. Cache hits remain qualified at the native
ABI layer. HTTP activation/content does not establish exact native cancellation
phase. This evidence covers RTX AR execution and these workloads, not GB10,
Ampere, speculative tool decoding, arbitrary coding quality or a production SLO.
