# Small P4 admission delay and slow readers

This experiment follows the [mixed queue run](pair-turnover.md). It exercises
the private native B=2 client on core-1 with the same original checkpoint,
accelerated arithmetic, scan protection and layer split. Mini, the public
provider, transport, kernels and numerical profile stay unchanged.

## What can start sooner?

A free sequence slot still needs prompt scratch. Layer 24 copies the prompt
from GPU 0 to GPU 1. Once that layer finishes, the first device's frame bank
can hold the next prompt. The experiment borrows that bank at entry to layer
25, evaluates layer zero of the waiting request, then finishes the outer
prompt. The next admission resumes at layer one and restores the stage cursor
on return. Both long inputs have 8,192 tokens. This test assumes equal frame
lengths, device rows and one serialized owner. It adds no GPU allocation.

The best possible reduction in waiting for work is the time left in layers
25–47. Moving a layer earlier does **not** eliminate its work. Both GPUs
still participate in expert processing, so there is no parallel compute
speedup in this schedule. The regular entry path repeats host embedding
preparation on resume. The decision metric is first output for **both**
requests, measured from retirement of the cancelled request. These are
remaining waits inside the executor, excluding earlier queue time and HTTP.

## Qualification schedule

- Record isolated greedy IDs and full FP32 logit hashes for Code 2 (47 input
  tokens, 12 outputs), Code 6 (8,192 and 60), and Held 2 (8,192 and 12).
- After Code 2 emits token 11 during Code 6 prefill, a separate pthread posts
  its ticket. The owner joins the sender at the next layer boundary, resets
  both device histories and retires the ticket. Timing starts at posting
  and includes the intervening layer. This deterministic injection covers
  one phase of cancellation, with no bound on arbitrary arrival times.
- Reuse the slot for Held 2. Reject a late cancellation with the old ticket.
  During Held 2 prefill, check Code 6 output at every layer boundary.
- Hold two Held 2 outputs in a bounded buffer. Enter drain, check that two
  blocked lanes return BUSY, then advance only Code 6 for three ticks. Check
  FIFO order, resume paired execution, finish the surviving lane alone and
  reject admission to the empty draining cohort. A new trial resets the
  test harness drain flag. This is a cooperative drain with a returning
  reader. A permanently stalled consumer and transport shutdown remain
  separate serving tests.
- Run control, early, control in each slot order without reloading. Check
  each prediction against its isolated oracle. The comparison uses one
  workload with reversed slots, so the two early trials do not characterize
  other workloads or a latency distribution.

## Results on core-1

All six schedules passed. All 498 scheduled token IDs and full logit hashes
matched isolated execution. Posting to retirement took 186.6 ms median
(range 186.2–203.2 ms). Each retiring request emitted exactly 11 tokens.
Each stalled lane retained both buffered tokens while its peer advanced
three times. All 12 surviving requests completed their exact budgets.

| Seconds after retirement | Four controls, median | Two early runs, median |
|---|---:|---:|
| Replacement starts work | 7.299 | 2.457 |
| Code 6 first output | 7.297 | 7.625 |
| Held 2 first output | 16.680 | 16.926 |

**Reject early staging for the default path.** In both slot orders the
early trial delayed both first outputs relative to both adjacent controls.
Against the mean of the neighbouring controls, the average cost was 366 ms
for Code 6 and 250 ms for Held 2. Retain the output readiness mask for
independent backpressure. The next experiment should remove shared work,
for example by grouping both prompts' expert accesses within a layer,
and measure both first outputs again. This requires independent prompt
state and a bounded delay for the earlier arrival.

Observed GPU memory reached 93,940 and 95,282 MiB in four-second samples.
The cards passed idle guards and returned to 2 and 26 MiB. No service
state changed. The regenerated summary and the prior turnover summary
matched byte for byte. The parser rejected nine corruptions including a
missing completion marker, wrong slot, incorrect disposition, repeated
or skipped output, missing yield, malformed time and mislabelled arm.

| Artifact | SHA-256 |
|---|---|
| resident/pair | `f77c7718b7c54449d5d87a0c75c991bf9265a283922f54bb05f4dd4af323c842` |
| study/requests | `36398bbd250e2dadca2e7635fa0cabca0babb402dfe60064b43fd75a3acf5cb6` |
| study/results | `4e391e01496f6c6797fe059cf666576e8c00694a7744200061e4cf359f730336` |

## Reproduction and limits

Signed test revision `46d177fd6aa3035051d013d5cf8b1462f664e3cb` includes
the readiness mask from `c26f7725c8a80cef03ba07c549b4850725ac843a`.
Use the [scan environment and pinned resident libraries](pair-scan.md).
Run from the checkout with a fresh output directory.

```bash
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident study flow
python3 -B test/small_persistent/pair_report.py study/results flow
make -j6 check small-admission-check install-contract-check
make audit-check lint
make formal-lanes-check
make formal-refill-check
```

The first attempt stopped during the control because the client retained
the cancelled request's oracle pointer after the native reset. The final
run clears it on successful retirement. Lab files under
`$campaign/p4-flow` include `failed1/results`, `study/inputs.sha256`,
`study/results`, `study/summary` and sampled `resources.log`.

Host checks, installation contracts, audit, lint, ShellCheck and Ruff passed.
The CPU cohort tests passed on Linux with GCC and Clang ASan/UBSan.
A separate lab mock (`flow-host.c`) ran the schedule and eight injected
failures across both slot orders under both Linux sanitizers. It exercised
reset, staging, resume and decode error paths with no real device fault.
On macOS the mock passed normally and with UBSan. ASan stalled during
initialization with Apple Clang and timed out with LLVM 18.
The existing LaneRetirement and LaneRefill TLC and Lean checks passed
in fresh directories. They cover the abstract protocols. The new schedule,
CUDA buffer reuse and timing require separate empirical checks.
Hosted CI, provider integration and an HTTP soak remain outside this run.
