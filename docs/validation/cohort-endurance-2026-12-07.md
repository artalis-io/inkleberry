# Corrected mixed-cohort endurance — 7 December 2026

**Passed (scoped): 28,880.814 seconds — 8 h 1 min 21 s — in one loaded worker.**
The recorded post-run raw-wire grader passed. The controller restored vLLM through
hsctl and recorded HTTP 200, active/running, zero restarts at 18:06:49 CET.
[Machine-readable receipt](cohort-endurance-2026-12-07.json).

## Identity and workload

- Runtime main: `bbc84e8b659a8cee31d60fb33ff205cc5737a681` (timer fix PR #112).
- Qualifier: `4eb55bfff716bed7c874f14de6a8af52dd7f5199`, draft PR #106. Its runtime,
  public-header, CUDA and vendor file hashes match the reviewed main runtime;
  the result publication checked 536 such files against the captured manifest.
- Linux AMD64, one RTX PRO 6000 Blackwell Max-Q, `sm_120a`, Inkling-2-Mini,
  NVFP4 weights / FP8 KV, greedy AR, B=2 `grouped-mma-v1`.
- Throughput, FIFO refill and default bounded prompt slices enabled; prefix reuse
  and tools disabled. Context reservation 32,768 tokens, actual long prompt 16,384.
- Seed 5090; cohort wait 10 ms, retained 16, queued 8, per-principal 4,
  queue budget 5 s, total deadline 20 s, output stall 1 s.

The controller waited for sustained rig inactivity, paused the owned vLLM service
through hsctl, and required a passing 48-terminal-record smoke campaign before
launching the eight-hour run at 09:57:23 CET. Measured duration excludes startup
and warmup. Qualification/cleanup finished at 18:01:54 CET; service restoration
was separately verified afterward. These timestamps are not the measured workload
interval itself.

## Reproduction contract

Use the exact qualifier revision above with verified model hashes, an approved idle
GPU and a fresh external output directory. The campaign used the existing source
build and runtime packager; its controller selected the binaries recorded in the
receipt. With `INKLEBERRY_TOKENIZER_SHA256` / `INKLEBERRY_WEIGHTS_SHA256` set to the
verified receipt values, the qualification invocation from that source tree was:

```sh
export INKLEBERRY_SERVE_BUILD_ID=4eb55bfff716bed7c874f14de6a8af52dd7f5199
python3 tools/qualify_cohort_http.py \
  --server .build/inkleberry-serve --provider libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model /external/verified/inkling-2-mini \
  --gpu GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05 \
  --source-revision 4eb55bfff716bed7c874f14de6a8af52dd7f5199 \
  --source-manifest ../source-manifest.json \
  --output /external/new-evidence --soak --seed 5090 --seconds 28800
```

The manifest is the captured source inventory, not a file to fabricate to fit a
modified checkout. Model/GPU/output paths are operator inputs. The qualifier
verifies inputs and owns a private server; it does not pause other services.
The external controller performed the approved hsctl stop/start and restoration.
Do not execute this against a busy/shared GPU or overwrite the recorded evidence.

## Acceptance results

| Check | Result |
| --- | ---: |
| Measured cycles / additional warmup cycle | 339 / 1 |
| Episodes, including warmup | 2,040 |
| Each of six episode types | 340 |
| Admitted / retired / terminal observations | 7,146 / 7,146 / 7,146 |
| Ordinary completed requests | 6,466 |
| Ordinary episode responses independently checked against baseline and usage | 6,460 |
| Intentional partial-prefill cancellations | 340 |
| Intentional generation deadline expiries | 340 |
| Misclassified deadline injections | 0 |
| Dropped observations | 0 |
| Unexpected provider / notification / rejected / backpressure outcomes | 0 |
| Worker exit | 0 |

Six setup/baseline completions plus 6,460 episode responses account for the 6,466
ordinary completions. Episode and injected-outcome counts include warmup; latency
statistics exclude it. Each cycle mixes short pairs, real long-prompt admission,
lane reuse, pending-prefill cancellation, deliberate reader pauses and deadline
expiry. Each disruption is followed by an exact recovery probe. Ordinary output
hashes, finish reasons and token usage must match the clean baselines. Deadline
streams must abort without `[DONE]`; cancellations must generate no tokens during
pending prompt admission. Request/completion identities, cleanup, accounting,
source and artifact identity are checked before accepting the report.

## Resources and latency

| Measurement | First settled checkpoint | Last settled checkpoint |
| --- | ---: | ---: |
| RSS | 571.160 MiB | 571.184 MiB |
| Device memory | 16,664 MiB | 16,664 MiB |
| Descriptors | 45 | 45 |
| Threads | 8 | 8 |

Settled RSS growth is **0.0234375 MiB (24 KiB)**. All 340 checkpoints report the
same device-memory value. The 49,600 continuous telemetry samples report peaks of
571.184 MiB RSS, 48 descriptors and 8 threads. The device-memory statement here
is a checkpoint range, not a separately recomputed continuous VRAM peak.

Representative client end-to-end response latencies, seconds:

| Workload | Median | p95 | p99 |
| --- | ---: | ---: | ---: |
| Concurrent short pair, first request | 0.0742 | 0.0789 | 0.0810 |
| 16K incoming prompt response | 1.6000 | 1.6099 | 1.6169 |
| Long peer while admitting the 16K prompt | 13.4592 | 13.4769 | 13.4853 |
| Recovery following deadline injection | 0.0520 | 0.0559 | 0.0644 |

Hourly median incoming-long-prompt latency stays around 1.60 s; full per-workload
and hourly summaries remain in the receipt/raw summary. This is disruption and
recovery endurance, not a peak-throughput benchmark, an SLA or a measured maximum
client/capacity envelope.

## Evidence and preserved failures

External controller evidence:
`/Users/mark/artalis.io/data/ifn-cohort-soak-deadlinefix-2026-12-07/`.
Remote raw evidence:
`core:/data/scratch/ifn-cohort-soak-deadlinefix-20261207/overnight/`.
The receipt records hashes of the copied summary, source manifest, preflight,
controller and state, plus server/provider/model identities. Raw responses,
ordered history, lifecycle logs and telemetry remain external, not in Git.

The completed campaign ran its independent raw-wire grade after stopping the
worker and recorded success. An additional grading invocation during publication
could not be completed because controller-to-core SSH timed out during banner
exchange. No second regrade result or new live-health assertion is claimed;
restoration evidence above is the controller's recorded successful check.

The original logger-contention run and the later 37-misclassified-deadline run
remain **failed**. This receipt supersedes their current-candidate disposition,
not their historical results. See [the timeline](../mini-release-checklist.md#endurance-and-revision-reconciliation),
[logger diagnosis](observation-contention-2026-12-06.md) and
[timer ordering](../deadline-timer-ordering.md).

## Release implication

The corrected mixed-cohort endurance gate is closed for these exact inputs.
Final immutable serving-archive identity, installed-artifact checks, supported-load
measurements and candidate-specific upgrade/rollback acceptance remain open.
This run does not qualify different hardware, HTTP widths, speculation, prefix
reuse, tools, a host reboot or GPU/driver failure recovery. Preserve prior model
quality findings separately; no kernels, arithmetic defaults or goldens changed.
