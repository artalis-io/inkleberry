# Pi multi-turn reliability — 30 November 2026

**Qualification did not pass: 2/4 fixed tasks passed in the final run.** The suite
and its CPU regression tests are working; this is not a claim that Inkling is
ready for unrestricted autonomous coding.

| Fixed task | Final result | Evidence |
| --- | --- | --- |
| Multi-file repair | Passed | Both modules corrected; original tests and independent decimal/quantity/error assertions passed |
| Feature preservation | Passed | Discount feature preserved the API and passed independent rounding and invalid-input assertions |
| Failure recovery | Failed | Three identical `cat src/math.js` calls with unchanged results/files triggered the tool-loop guard; clean-run incorrect-edit recovery was not reached |
| Cancel/reopen/continue | Failed | Native cancellation and saved-session reopening succeeded; resumed generation returned HTTP 503 and did not repair the project |

The [machine-readable receipt](pi-reliability-2026-11-30.json) records per-case
request counts, duration, client/oracle outcomes, source hashes and binary identity.
Full requests, events, file diffs, injected-fault records, npm preflight, metrics,
independent test logs and discovery runs remain outside Git in the
`ifn-pi-reliability-20261130` evidence directory.

## Configuration and reproducibility

Real Pi 0.73.1 and Node 22.22.0 ran inside the controller's disposable macOS
sandbox. One unchanged, previously qualified native server stayed loaded on
`core`'s approved RTX PRO 6000 Blackwell GPU across the task runs and diagnostic
replays. AR, the 8192-token session, 1024-token request cap and provider sampling
defaults were unchanged. No kernels, inference source, weights or goldens changed.

Prompts, seeds and private acceptance tests were not relaxed after failures.
Discovery exposed an npm read-permission problem in the supervisor's sandbox. The
supervisor now permits the selected toolchain's npm package and preflights npm
inside that sandbox before running the reliability suite. Another regression
recognizes real npm/TAP failure output even when an agent's shell pipeline masks
the exit status. Neither fix changes tool results or API payloads.

Fresh Pi workspaces appear as absolute paths in its default system prompt, so
separate runs are not byte-identical model contexts. All bodies are retained for
exact replay. An earlier feature implementation incorrectly treated `null` as a
missing discount; the independent oracle rejected it. That failure remains in
the evidence, and its implementation pattern is covered by a CPU regression.

## Failure-boundary diagnostics

All **25/25** outgoing request prompts from the final run matched the external
checkpoint template token-for-token, using its Jinja rendering and the same public
C tokenizer. The earlier clean-environment run also matched **23/23**. Histories
passed call/result correlation and unchanged-prefix checks. This rules out
observed template-token/history drift for those captured inputs, not every
possible inference, quantization or model defect.

An exact failed request was replayed with two explicit output budgets:

| Output cap | HTTP result | Generated tokens | Observation |
| --- | --- | --- | --- |
| 1024 | 503 | 1024 | No successful terminal; generation reached the cap |
| 2048 | 200 | 1574 | Successful terminal, but answered the earlier discussion rather than the resumed coding task |

Only the request output cap changed in this diagnostic. The measured suite keeps
its original 1024 cap. The HTTP error is therefore not sufficient evidence of
provider corruption, and the larger-budget response still does not satisfy the
task. Root model/numerical causes are not established; no kernel or sampling
change was made to force a passing score.

## Verification and cleanup

Executed CPU checks include seven Node policy/trace tests, six independent-grader
Python tests, five relay/sandbox tests, and host/install contracts. Captured-loop
replay, masked shell failures, test tampering, symlink rejection, incorrect
solutions and valid-solution positive controls are covered. CPU CI is explicitly
labelled as policy/oracle testing, not GPU task qualification.

The isolated native server exited with status 0; its selected GPU returned to
2 MiB idle usage. Temporary relay/client processes were stopped. The other GPU
and existing inference services were untouched.

See [the operator interface](../pi-reliability.md) for reproduction and remaining
limits. Keep the two failed tasks as release blockers for any claim of broad
multi-turn coding reliability.
