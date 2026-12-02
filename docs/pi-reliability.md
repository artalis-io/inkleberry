# Multi-turn Pi reliability qualification

This suite extends the [Pi interoperability smoke test](pi-qualification.md).
It is qualification tooling, not runtime policy: no model, sampler, kernel,
provider ABI, HTTP handler or Keel implementation changes are required.

## Fixed tasks and independent grading

The checked-in task manifest has four synthetic projects:

| Task | Required behavior |
| --- | --- |
| Multi-file repair | Repair decimal-to-cent conversion and quantity-aware totals across two modules |
| Feature preservation | Add whole-cart discounts, correct rounding and input validation while preserving the old API |
| Failure recovery | Recover from a missing npm command and a one-time incorrect edit observed through real failing tests |
| Cancel/resume | Cancel active native work, reopen the saved Pi session and finish a signed-cube repair |

Prompts and seed files are frozen before model execution. They do not include the
private acceptance assertions. Source/test additions are permitted, but existing
tests, package.json and non-editable source files must remain byte-identical.

`tools/pi/reliability.mjs` runs real Pi 0.73.1 sessions with the same 8192-token
context, 1024-output-token cap and unchanged provider defaults as the smoke test.
It captures outgoing bodies, HTTP statuses, Pi events, initial/final file hashes,
injection evidence and server metrics. It never rewrites requests or fabricates
tool results. The incorrect-edit drill changes one disposable source file just
before a test command, after the agent has edited it; the real command must then
observe a failure and the agent must recover.

The parent supervisor kills/reaps the agent process tree before materializing
private acceptance tests. `tools/pi_oracles.py`, outside the agent's readable
source directory, checks the final diff and runs the original tests plus its own
assertions in a separate disposable workspace. That grader also uses the sandbox,
a clean environment, a timeout and process-tree supervision. An agent saying
"tests passed" cannot replace this result. Missing cases, protected-file edits,
symlinks, test suppression and incomplete TAP results fail grading.

## Budgets and failure evidence

Each case allows at most 16 outgoing HTTP requests, 120 seconds, 128 filesystem
entries and 1 MiB of workspace content. Three identical tool calls/arguments and
results with no intervening file-content change stop the case, even when other
reads are interleaved. Changed file contents reset the repetition window; changed
results get distinct signatures. Agent-process supervision defaults to 600 seconds; independent grading has a separate 15-second timeout per case.

These are explicit qualification safety bounds, not a general semantic-progress
algorithm or production resource scheduler. A command producing different timing
output might evade exact repetition detection; the request and time bounds still
apply.

Every outgoing history is independently checked for unique call IDs, declared
function names, parsed object arguments and exactly correlated results. In the frozen `preserve` mode, previous
request messages must remain an unchanged prefix on subsequent turns and after
session reopening. The explicit cancellation branch described below is the sole
exception in `abandon-no-tools` mode; all preceding context remains protected. Compaction, extensions and Pi-level automatic retries are disabled. The pinned HTTP SDK may still retry an error; every actual fetch attempt consumes the same request budget, and any ordinary HTTP error fails the case even if a later retry succeeds. History
corruption, HTTP/provider errors, tool loops, budget exhaustion, integrity failures
and acceptance-test failures are reported separately. A well-formed API history
does not prove the model's mathematical framing or numerical execution correct;
causes that have not been isolated remain unproven.

Cases continue after an agent/task failure only after the native server is ready
with zero active and retained jobs. Cancellation must increase the server's native
cancellation counter. An unready worker stops the suite rather than contaminating
later cases.

## Running

Start the already-qualified native service on an approved idle GPU using its
existing guard and private ephemeral qualification credential. If needed, reuse
the smoke test's SSH command relay; do not change SSH settings or existing services.

```sh
python3 tools/qualify_pi.py --suite reliability \
  --node /absolute/path/to/node \
  --client-root /absolute/path/to/client \
  --base-url http://127.0.0.1:18080/v1 \
  --key-file /external/qualification-api-key \
  --output /external/new-agent-reliability-run
```

The output directory must not exist. `qualification.json` is the authoritative
aggregate verdict. `state/run/report.json` contains client observations and stays
`passed: false` until independent grading; `client_passed` is only an intermediate
signal. A nonzero client exit, infrastructure failure, timeout or setup failure is not a passing run, even if a partial report
exists. Preserve request/event histories, file hashes and oracle logs on failure.

The optional client image includes the reliability runner; selecting
`/client/reliability.mjs` runs the client half only. It cannot establish a complete
passing verdict without the independent parent grader.

CPU regressions need neither Pi nor model weights:

```sh
node --test test/pi_reliability.mjs
python3 test/pi_oracles.py
python3 test/pi_qualification.py
```

The dedicated Linux CPU workflow pins Node 22.22.0 and runs the policy and oracle
tests. The ordinary C build does not acquire a mandatory Node dependency: oracle
execution is skipped there if Node is absent, with the dedicated workflow providing
that coverage. These CPU tests cannot qualify GPU-backed agent reliability.

## Optional prompt-framing reference

For a failed run, compare the actual adapter's prompt tokens against the reviewed
checkpoint Jinja template, using the same public C tokenizer. This diagnostic
uses an existing Jinja2 >= 3.1.6 installation; it is not a required dependency.
The `tojson` behavior matches the official
[Transformers template implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py).

```sh
python3 test/pi_template_reference.py \
  --requests-dir /external/run/state/run \
  --template /external/model/chat_template.jinja \
  --tokenizer /external/model/tokenizer.json \
  --driver .build/tools-driver --cli ./inkleberry \
  --output /external/new-template-audit.json
```

The audit parses historical arguments as objects, fixes thinking effort to the
qualified zero setting, and compares full token sequences. Requests containing
literal control-marker text are explicitly not compared by this whole-string
reference; they require the segmented-token oracle already covered by protocol
tests. Matching captured prompts rules out observed template-token drift for
those requests, not all possible model/quantization/execution defects.

Recorded hardware results are in
[the reliability receipt](validation/pi-reliability-2026-11-30.md). A green CPU
workflow proves the qualification machinery works, not that the model passed
these tasks.

The [controlled failure investigation](validation/pi-failure-investigation-2026-11-30.md) separates interrupted-turn history, output-budget limits, repeatable read decisions and process-state controls. It does not change the frozen score.

## Explicit abandonment of an interrupted turn

Cancellation stops inference; it does not by itself retract the user's instruction.
The frozen baseline deliberately preserves that instruction. When a user explicitly
abandons the cancelled task, clients may instead select:

```sh
python3 tools/qualify_pi.py --suite reliability --cancel-policy abandon-no-tools \
  --node /absolute/path/to/node --client-root /external/pinned-pi-client \
  --base-url http://127.0.0.1:18755/v1 --key-file /external/qualification-api-key \
  --output /external/new-cancellation-run
```

For the Docker client, set `IFN_PI_CANCEL_POLICY=abandon-no-tools`. The default is
`preserve`, including when reproducing the original qualification score.

`tools/pi/cancelled_turn.mjs` exposes `abandonCancelledTurn(manager)` for the pinned
Pi client. After awaiting `session.abort()` and the pending prompt, dispose the
AgentSession, call this operation on its SessionManager, then recreate the session
from the saved file before submitting the replacement task. It branches before
only the final user/aborted-assistant pair and appends an audit marker. Original
entries remain unchanged and accessible in the session tree. The old instruction
is absent from the new model context, rather than merely contradicted by a prompt.
No fetch interception, server history rewrite, model update or token-budget change
implements this behavior.

This is an explicit **abandon** operation, not automatic resume behavior. It refuses
completed/error turns, tool calls, tool results or additional state in the interrupted
turn. It cannot undo filesystem or external effects. Such cases require retaining
the turn and reconciling actual results before continuing. Plain `abort()` followed
by another `prompt()` retains Pi's upstream semantics.

Run `node --test test/pi_cancelled_turn.mjs` for dependency-free policy tests.
Setting `IFN_PI_CLIENT_ROOT` to an existing Pi 0.73.1 installation additionally tests
append-only persistence and reopening through the actual SDK. The ordinary CPU
workflow does not install Pi and reports this SDK check as skipped.

[Recorded cancellation/reopen results](validation/pi-cancel-resume-2026-11-30.md) cover two real native executions with this explicit policy.
The [HF reference probe](validation/pi-hf-reference-2026-11-30.md) reproduces the
frozen repeated-read decision independently; it does not make the full suite pass.

The [2 December recovery-boundary comparison](validation/pi-recovery-boundary-2026-12-02.md)
replays the exact newer captured histories under native NVFP4, replay, selective
BF16 and HF. All repeat the same source read before any edit or fault injection.
`tools/investigate_pi.py --recovery-turn INDEX` selects an exact captured request
without changing its budget; repeat the flag to select multiple boundaries.
The original loop guard and failed qualification remain in force.

## Opt-in bounded tool-loop correction

`--recovery-policy correct-once` (or `IFN_PI_RECOVERY_POLICY=correct-once`
for the container client) permits one visible corrective steering message per
case after the existing third identical tool/result with unchanged workspace.
The default `stop` retains the frozen baseline. This is a Pi client policy, not
an inference-engine or HTTP-server option; it does not change model defaults.

The SDK appends the message after the authentic tool results. The next generation
must change workspace content before another request or final answer is accepted.
A repeated read, a claimed edit, rewriting identical bytes or a tool error alone
does not count. A content change only permits continued assessment; independent
file/test oracles still decide whether the task succeeded. A later loop receives
no second corrective turn. Elapsed time, request counts and repeated-result
counters are never reset; the original 16-request/120-second bounds remain.
No cancelled history is removed by this policy.

```sh
python3 tools/qualify_pi.py --suite reliability \
  --recovery-policy correct-once --cancel-policy preserve \
  --client-root /external/existing-pi-client \
  --base-url http://127.0.0.1:18080/v1 \
  --key-file /external/private-key --output /external/new-corrective-run
node --test test/pi_reliability.mjs
```

Compare against a new `--recovery-policy stop` run with identical source, model,
SDK, sampling, budgets and tasks. Reports and provenance label the policy and each
case's recovery use/phase. Keep the original failed qualification distinct; an
intervention pass cannot retroactively qualify the unchanged policy.

[Real bounded-recovery comparison](validation/pi-bounded-recovery-2026-12-02.md):
the opt-in repairs the injected-failure task within 12 requests, but full reliability
remains 2/4 because output-budget and cancellation failures persist. Keep it opt-in.
