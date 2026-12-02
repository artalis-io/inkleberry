# Opt-in bounded Pi recovery qualification

## Contract

`correct-once` is a Pi qualification/client policy, separate from the inference
engine. `stop` remains the default. The third identical tool/result with unchanged
workspace may queue one visible corrective user message through the pinned SDK's
steering API. Authentic tool results and previous history remain intact.

The corrective generation must change workspace content before another request
or final completion is accepted. Text-only claims and unchanged reads do not count.
Content changes permit continued assessment, never bypass independent correctness
oracles. No second correction is granted, including after progress. Request,
elapsed-time and repeated-result counters are not reset: the original 16-request,
120-second per-case bounds remain in force. Missing steering feedback, a later
loop and no progress fail closed. Cancellation semantics remain `preserve`.

## Method

Run the unchanged smoke and four-case Pi reliability workflows sequentially under
`stop` and `correct-once`, each with a fresh worker on the approved second RTX PRO
6000 Blackwell Max-Q. Both use the same pinned native binaries/source archive
`9afae3bb9f582faad0e10abac3cb46f934f657c2`, model, AR sampling and 1024-token output
budget. The diagnostic provider is in `none` mode: no precision intervention.
The client source for the fresh comparison is
`7823f6b` (full identity and hashes are in the receipt). Mario packages are 0.73.1,
OpenAI SDK 6.26.0 and Node v26.14.0, using the existing installation without updates.

Disposable sandboxed client workspaces and the existing SSH stdio relay retain
isolation. Workspace paths, timestamps and shell timings vary between runs;
these are full agent-workflow comparisons, not byte-identical input/logit or
statistical quality/performance measurements. Each policy's suite runs once per
implementation revision. No prompt, output budget or task oracle is tuned.

## Preserved initial evidence and discovered detector defect

The first comparison used client source `d3e473a`. `stop` passed smoke and 2/4
reliability tasks. `correct-once` passed smoke and 1/4 by the unmodified grader:

- Repair passed.
- Feature preservation hit HTTP 422 because generation exhausted the fixed output
  budget before completing a valid assistant turn. Recovery was never invoked.
  The server correctly refused to expose incomplete tool calls.
- Recovery made genuine progress: steering broke the loop, the source was changed,
  the injected incorrect edit produced a failed test, and the agent then inspected
  and repaired it. The client nevertheless failed its coverage assertion because
  the existing detector recognized TAP but not Node's spec-reporter `ℹ fail 1`.
- Cancellation/resume failed independently, without using recovery.

A regression now checks actual Node spec failure summaries, zero failures and
non-summary text, alongside existing TAP coverage. The detector was fixed before
starting a fresh full comparison at `7823f6b`. The original reports remain failures;
no old result was silently regraded or retried with altered prompts or budgets.

An initial coordinator stopped before any Pi model request because its output
parent was missing. A later fresh coordinator encountered a read-only SSH
connection failure before any Pi request. Both failures are preserved. The
controller now retries bounded read-only SSH reads on connection failure; model
calls and mutations are not retried. No SSH or host configuration was changed.

## Evidence

Raw model/tool histories, fixture workspaces, client provenance, resource/metrics
samples, independent oracle reports and native cleanup receipts remain external:

- Initial comparison: `/Users/mark/artalis.io/data/ifn-pi-bounded-recovery-20261202`.
- Fresh comparison: `/Users/mark/artalis.io/data/ifn-pi-bounded-recovery-20261202-r1`.
- Native receipts: corresponding `/data/scratch/` directories on `core`.

The [machine-readable receipt](pi-bounded-recovery-2026-12-02.json) records both
comparisons, source/report hashes and limitations. Temporary client and worker
credentials are removed after the runs. No production service, kernel, Keel code,
model file, inference default or frozen task fixture is changed.

## Fresh executed results

| Policy | Smoke | Repair | Feature preservation | Injected-failure recovery | Cancellation/resume | Reliability |
| --- | --- | --- | --- | --- | --- | --- |
| `stop` | Passed | Passed | Passed | Tool loop | Failed | 2/4 |
| `correct-once` | Passed | Passed | Output-limit HTTP 422 | Passed | Failed | 2/4 |

The targeted recovery passes the independent oracle. One corrective message is
present in the actual outgoing history, all preceding messages remain intact,
one incorrect-edit injection occurs, the failed test is observed, and the final
repair passes. It uses 12 requests and 16.74 seconds, within the original bounds.
The recovery phase is `progressed`; all other cases leave recovery unused.

The full suite has not improved its pass count. Feature preservation again reaches
the fixed output limit before recovery is used; cancellation remains a separate
failure. Do not ignore those failures, claim full agent qualification, or promote
the policy to a default based on this result. The preserved initial comparison
also exposes output-budget variability and the previously incomplete reporter
detection. One run per policy/revision is not a reproducibility or quality guarantee.

Both native workers exit cleanly with successful device cleanup. GPU1 returns to
its initial 26 MiB display allocation with no compute process. Private copied
credentials are removed. Tests pass: 14 policy regressions and 32 serving-tools
checks, including supervisor configuration and exact-turn replay regressions.
No native inference rebuild is necessary because no inference code changed.

## Reproduction

Use the [documented supervisor command](../pi-reliability.md#opt-in-bounded-tool-loop-correction)
with new output directories, an existing Pi installation and separately supervised
private native workers. Compare `--recovery-policy stop` with
`--recovery-policy correct-once`; retain `--cancel-policy preserve` and all original
budgets. The external directories contain the exact executed native/client
collectors and source archive. Do not overwrite any recorded workspace or regrade
old coverage assertions into a new pass.
