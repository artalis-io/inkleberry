# Fixed-cohort HTTP qualification — 5 December 2026

The opt-in M3 throughput policy executes fixed B=2 cohorts through the public
provider extension. Default latency serving remains singleton. The production
implementation was built cleanly from `2255aa24ac166a0e911aca005cd8fd6f7373f6f4`;
subsequent harness revisions are recorded per campaign in the
[machine-readable evidence](fixed-cohort-http-2026-12-05.json).
No kernel, golden, numerical or Keel changes were made.

## Executed native checks

Hardware: core-1 RTX PRO 6000 Blackwell Max-Q, stock 300 W, driver 620.70.10,
CUDA 13.5.37, sm_120a. Inkling-2-Mini uses pinned external tokenizer and weights.
The receipt records exact model, server, provider, counter and source identities.
Each campaign loads one server/model and reuses it across independent requests.

- Short HTTP/SSE: one warmup plus five measured paired requests, exact solo/cohort
  signatures, independent counter-checked usage, five accepted disconnects with
  unaffected peers and recovery probes, invalid sampling rejection, unique
  terminal observations, empty queues/rings and clean process exit.
- Long copy/extraction: the same lifecycle campaign plus one warmup and five
  measured long pairs. Copy generated 2,561 tokens; extraction generated 1,537.
  Every result passed the frozen strict task scorer and matched its solo content,
  finish reason and usage. Original wire receipts are retained outside Git.
- Long campaign post-warmup samples: 16,664 MiB device memory, 570.66–571.00 MiB
  RSS, 45 descriptors and eight threads. Samples are observations, not peak-memory
  profiling. Paired end-to-end times include prefill, decode and the completion
  barrier; they are not native decode-rate measurements.

The combined `--tools --long-output --long-cases copy extraction` campaign also
passed: six long pairs, six two-turn tool exchanges each paired with an ordinary
text peer, and five disconnect/recovery cycles. Tool calls and tool-result
continuations passed the existing strict validator with independent input counts.
There were 69 terminal observations (including the rejected sampling request),
no dropped observations, and process exit 0. After the long solo baselines,
14 samples showed constant 16,664 MiB VRAM, 592.85–595.54 MiB RSS,
45 descriptors and eight threads. This is a short qualification campaign, not
an endurance or leak-proof claim.

For the five measured long pairs, copy end-to-end latency was 15.715–15.738 s
(median 15.719 s), and extraction 15.707–15.730 s (median 15.713 s).
The shorter member shares the fixed-cohort completion barrier.

## Failures retained

The first long campaign failed its **solo JSON baseline**: the model emitted the
complete expected number array followed by extra text. The strict JSON parser
rejected it before pairing. The cause is not established by this test. No suffix
stripping, validator relaxation, golden update or arithmetic change was used.
Copy and extraction were subsequently selected explicitly and passed.

The short tool campaign completed six two-turn tool exchanges with ordinary-text
peers, including exact usage and continuation checks, but failed its final
steady-state resource-growth gate. It is retained as a failed campaign, rather
than counted as a passing qualification. The subsequent combined campaign warmed
the long workloads before recording its resource baseline and passed the same
unchanged growth limits. This establishes stability for that tested sequence; it
does not by itself diagnose the original allocation growth.

## Host, sanitizers and bounded verification

Executed: full host `make check install-check install-contract-check`, source/SDK
release checks, the existing HTTP suite and six new cohort socket tests. Linux
clang ASan/UBSan and TSan serving targets passed, including the cohort tests.
These CPU tests use explicitly labelled provider doubles.

The new `ServingCohort` model extends existing native/provider retirement models.
TLC checked 1,245 safe states; the deliberately early-release variant failed as
expected, and peer-progress (392 states) and cleanup-recovery (796 states)
witnesses were reached. Existing Lean/TLA+ CI remains enabled. This establishes
bounded protocol properties, not arbitrary C/CUDA correctness or TCP liveness.

## Reproduction and scope

Build with `make -j8 CUDA_ARCH=120a infer-shared .build/inkleberry-serve
.build/context-tokens`. Use `tools/qualify_cohort_http.py --help` with exact source
revision/archive manifest, model, provider, counter, GPU UUID and a new output
directory. Add `--long-output --long-cases copy extraction` for sustained workloads
and `--tools` for mixed tool/text streams. Run only on an idle, authorized GPU;
service changes use the external service manager, not this harness.

Raw logs, manifests and SSE receipts are retained at
`/data/scratch/ifn-m3-serving-20261205` and in the local evidence directory listed
in the JSON receipt. Credential files are removed by cleanup and excluded from
copied evidence. These runs qualify the listed RTX configuration and workloads;
they do not establish continuous batching, batched HTTP speculation, all-task
model quality, cross-device equivalence or an overnight endurance result.

## Service restoration

vLLM was paused and restored through hsctl, not by direct service manipulation.
Start job `hs-job-service-start-e186e113` succeeded. Final readiness evidence is
recorded after warmup; no Inkleberry qualification server remains running.
