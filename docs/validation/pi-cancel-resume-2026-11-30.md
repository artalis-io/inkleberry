# Explicit Pi cancellation abandonment — 30 November 2026

The no-tool cancellation/reopen task passes twice through the real Pi client,
HTTP server and native RTX PRO 6000 provider. The client explicitly abandons the
interrupted turn using Pi's append-only session branches. Kernels, serving code,
weights, sampling, 8192-token context and 1024-token output limit are unchanged.

| Run | Cancel/reopen repair | HTTP requests including cancelled request | Audit/context messages after reopen | Full suite | Other failed case |
| --- | --- | --- | --- | --- | --- |
| run-2 | Passed, independent signed-cube oracle | 5 | 2 / 0 | 3/4 | Discount input validation missed a required RangeError |
| run-3 | Passed, independent signed-cube oracle | 5 | 2 / 0 | 3/4 | Repeated source-read loop |

Both runs observed an active native request, aborted it, verified the native
cancellation counter increased, disposed the Pi session, branched before the
interrupted user/aborted-assistant pair, reopened the saved file and completed the
real repair and test executions. The cancelled entries remain in the audit tree;
the old discussion instruction is absent from the active model context. Neither
run had an ordinary HTTP error in the cancellation case. No generated tool result
was fabricated. Private assertions ran after the agent process tree exited.

The original `preserve` qualification remains **2/4**. These are new client-policy
runs, not replacement scores. The read-loop and broader task-quality problems
remain open. Changes in independent cases are not attributed to this cancellation
policy, which executes only in the cancellation case.

## Reproduction

Use the guarded, separately supervised native service and loopback relay from the
[Pi qualification guide](../pi-qualification.md). No existing inference service
was stopped. Exact tested client command (use a new output path per run):

```sh
python3 tools/qualify_pi.py --suite reliability --cancel-policy abandon-no-tools \
  --node /Users/mark/.nvm/versions/node/v22.22.0/bin/node \
  --client-root /opt/homebrew/lib \
  --base-url http://127.0.0.1:18755/v1 \
  --key-file /Users/mark/artalis.io/data/ifn-pi-cancel-resume-20261130/api-key \
  --output /Users/mark/artalis.io/data/ifn-pi-cancel-resume-20261130/run-2
```

Run-3 repeats that command with only the output path changed. The already installed
Pi 0.73.1 dependency packages were checked by the runner. An initial attempt using
an incomplete external client installation failed before making any inference
requests; its failed report is retained as `run`, not counted as a model test.

Evidence stays outside Git under the command's data directory and
`/data/scratch/ifn-pi-cancel-resume-20261130` on core. The native server exited 0;
selected GPU `GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05` returned to 2 MiB, while
the other GPU remained at 26 MiB. The owned relay was stopped.
[Machine-readable receipt](pi-cancel-resume-2026-11-30.json) records input/code/
artifact hashes and per-case results. No credentials or raw model artifacts enter Git.

## Scope and checks

This is opt-in Pi integration policy, not a change to upstream Pi's `abort()` or to
the inference ABI. Tool-bearing, completed and errored turns cannot be abandoned
by this helper. Actual side effects must be reconciled explicitly. See the
[integration contract](../pi-reliability.md#explicit-abandonment-of-an-interrupted-turn).

Executed checks: dependency-free cancellation policy tests; actual pinned Pi
session-file persistence/reopen test; existing Pi history/budget and relay tests;
host/install contracts, source release checks, source audits and lint. The first
release-check attempt hit the existing reset-during-stream test's immediate 503
recovery assertion; a repeat passed. No serving implementation was changed to
mask it. The relay shutdown race discovered in PR #27's CI was fixed by joining
its reader before interpreter shutdown.
