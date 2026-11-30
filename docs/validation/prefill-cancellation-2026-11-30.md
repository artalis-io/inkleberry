# Proven prefill cancellation — 30 November 2026

Passed on the idle core-1 RTX PRO 6000 Blackwell Max-Q, sm_120a, CUDA 13.5.37,
driver 620.70.10. [Machine-readable evidence](prefill-cancellation-2026-11-30.json)
records exact artifact/model hashes, source identity, receipt checksums and cases.
The provider was built at `5d0e5a8be169cde560c73b246b6e5a8aa07fc1d3`; the final
qualifier source is `d3361e2eac21125a06bcdadf96914bf5fc42d94a`. Intervening changes
fix only a native-client boolean include and guard-output separation.

One loaded model and one 65,536-token session exercised three cancellations each
in AR, fixed-draft (4) and adaptive (7, prompt lookup enabled) modes. All requests
used zero temperature and empty cache scopes. Their actual 32,788-token prompts
were really prefetched. Each interruption was requested after progress reported
2,048 completed tokens. Every final result retained **4,096 < 32,788** completed
prompt tokens, with zero generated tokens and zero prefix reuse. Therefore these
are proven partial-prefill cancellations, not guesses from RUNNING or a delay.

| Profile | Cancellation / recovery | Median cancel-to-return |
| --- | --- | --- |
| AR | 3/3 | 177.65 ms |
| Fixed draft | 3/3 | 192.32 ms |
| Adaptive | 3/3 | 192.61 ms |

Each cancellation was accepted and returned CANCELLED. Every following recovery
probe matched its same-profile clean baseline token-for-token. The independent
grader checks the entire ordered matrix and rejects nonpartial progress, emitted
tokens, missing cases and changed recovery outputs. These timings qualify this
hardware/workload only; cancellation remains cooperative at existing synchronized
boundaries and does not preempt an individual CUDA kernel.

The worker exited zero. The GPU returned to 2 MiB allocation; the other device
remained idle at 26 MiB. No unrelated process or serving installation was changed.
The raw receipts remain under `/Users/mark/artalis.io/data/ifn-prefill-20261130`
and `/data/scratch/ifn-prefill-20261130`.

The first native run also passed all C-client assertions, but its wrapper correctly
failed because a guard diagnostic was mixed into JSONL. The final run used the
existing `INKLEBERRY_TEST_GUARD_STDERR` mechanism and passed end-to-end. That earlier
attempt is preserved separately and is not counted as passing qualification.

Executed CPU checks cover synchronized chunk success/failure, retained partial
public progress, capability discovery, pre-entry cancellation, recovery and an
independent adversarial history grader. Host/installed consumers, architecture
audits, ASan/UBSan, Linux Clang TSan, fuzz smoke and extracted release checks are
reported separately in the PR. Kernels, sampling, launch geometry and numerical
goldens were not changed. GB10/Ampere and device-loss recovery were not tested.
