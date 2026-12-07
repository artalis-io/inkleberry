# Mixed HTTP bounded-prefill qualification — 6 December 2026

The original short native rehearsal passed. The first eight-hour campaign
**failed early on dropped observation records**; it is not an endurance pass.
A fresh source-pinned run with the merged logger fix is being prepared.

Tested source: `6acfff2c70c1a2d53f134019ee7bd11b66d25362`.
Hardware: one RTX PRO 6000 Blackwell Max-Q on `core-1`, GPU UUID
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, stock 300 W limit, driver
620.70.10. The existing native provider was reused after verifying that all
engine, provider, model and CUDA source inputs were unchanged. The application
was built from the current serving source. Both executable hashes and model
hashes are retained in each campaign's manifest.

The campaign uses throughput/refill with PREFILL_SLICES unset, and verifies that
the application selects bounded prefill. Prefix caching is off. No runtime,
provider, model, kernel or Keel source was changed.

## Executed rehearsal

Seed 5090; one warm-up cycle plus one measured cycle, six episodes each, one
loaded model/worker. Independent grading and clean worker shutdown passed.

| Check | Observed |
| --- | --- |
| Reconciled terminal jobs | 48 |
| Ordinary/recovery streams independently verified | 38 |
| Partial-prefill cancellations | 2; zero generated tokens |
| Generation deadlines | 2; stream aborted and native cleanup completed |
| Measured cycle | Approximately 85 seconds |
| Warm/final idle RSS | 570.61 / 570.63 MiB |
| Warm/final GPU residency | 16,664 / 16,664 MiB |
| Warm/final file descriptors | 45 / 45 |
| Warm/final threads | 8 / 8 |

Every ordinary result matched its clean deterministic baseline and every
injected interruption was followed by a successful recovery probe. These are
short-run observations, not an endurance conclusion or throughput benchmark.

Three rejected setup attempts are preserved externally: invalid queue/deadline
configuration; a counting prompt that completed early; and an incorrect test
expectation of an SSE error frame. The final fixture uses a deterministic long
copy. The existing streaming contract aborts after a generation deadline without
normal finish or `[DONE]`; the test now verifies that contract and the native
terminal observation. Ordinary truncated responses still fail qualification.

## Eight-hour campaign and evidence

The same tested revision and seed were launched with `--soak --seconds 28800`.
Warm-up precedes the requested measured duration. No success is recorded until
final independent grading and shutdown complete.

Controller evidence:
`/Users/mark/artalis.io/data/ifn-cohort-soak-2026-12-06/`.
Remote receipts:
`/data/scratch/ifn-cohort-soak-20261206/{smoke,overnight}/`.

`soak/progress.json`, `history.jsonl`, wire/request/metadata receipts,
`soak/resources.jsonl`, lifecycle logs and final `summary.json` are retained.
The external controller records its phase in `controller-state.json` and restores
the temporarily paused vLLM service through hsctl on completion/failure. It refuses
an overlapping restart if GPU ownership has not cleared. Tokens stay on the
controller and are not written into the source or copied to the GPU host.

CPU verification: eight adversarial receipt tests and six prefill-fairness tests
passed, as did local lint and the full build/install/installed-contract checks.
GitHub CI and the overnight result must be checked separately before promotion.
See [operator instructions](../cohort-soak.md) for the exact command interface.


## First endurance failure and fresh rerun

The first run stopped at approximately 4h24m / 1,121 completed episodes with
`ifn_http_observation_dropped_total` nonzero. Its original evidence is preserved,
and the controller restored vLLM through hsctl. The logger fix and its separate
TLA+/Lean/C verification are merged in main `904fe59d0ff48b5db8193875feac5ba5de0f5cba`.
See the [diagnosis](observation-contention-2026-12-06.md) and
[logger verification](../formal-logger.md).

The draft harness branch now includes that main revision, with identical
production C/CUDA/header/vendor sources. A fresh archive manifest and executable
hashes will bind the rerun's actual harness/build revision. It uses a new evidence
directory, the same seed and unchanged strict zero-drop/error gates. Neither the
old rehearsal nor the formal proofs replace the fresh eight-hour qualification.

## Completed corrected campaign — 7 December 2026

The first rerun completed eight hours but failed on 37 deadline/cancellation
classifications. After PR #112, runtime `bbc84e8b659a8cee31d60fb33ff205cc5737a681`
with qualifier `4eb55bfff716bed7c874f14de6a8af52dd7f5199` passed 28,880.814 measured
seconds and the recorded post-run raw-wire grade: 7,146 admitted/retired, 340
correctly classified deadlines, zero dropped observations, and successful hsctl
restoration. See the [completed receipt](cohort-endurance-2026-12-07.md).
Both previous failures remain preserved; final package/capacity acceptance is separate.
