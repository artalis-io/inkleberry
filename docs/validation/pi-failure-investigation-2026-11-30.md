# Failed Pi cases — controlled investigation

PR #26 was merged as `524a6e066d6bf4483d81c5fb62afaff1fcda0a45` after all
checks passed. Its original 2/4 agent-task qualification remains unchanged.
This follow-up investigates the two failures; it does not change the benchmark,
kernels, sampler, weights, goldens, HTTP implementation or production deployment.

## Findings

### Cancel/reopen: retained instructions and an insufficient output cap

The saved Pi conversation retains the interrupted user request:

> Do not call tools yet. Write a very detailed discussion of numerical testing…

Reopening the session does not mark that instruction as cancelled in the outgoing
Chat Completions history. The later coding request is present too. On the exact
final failing request:

| Controlled input | Result |
| --- | --- |
| Original history, 1024 output tokens | HTTP 503 at exactly 1024 generated tokens; no successful terminal |
| Same history, 2048 output tokens | 1774 tokens: long discussion followed by a request to read the source files |
| Remove only the interrupted discussion request, 2048 tokens | 99 tokens: proposes writing `cube(x) = x * x * x` and running `npm test` |
| Retain history and append an explicit cancellation instruction | 68 tokens: requests a source read, without the long discussion |

The short fix proposal repeated unchanged after the original history had been
replayed and in another fresh process. This is evidence about the effect of
conversation contents, rather than a stale in-process cancellation flag. The
HTTP error comes from the unfinished generated turn at the cap; it is not, by
itself, evidence of a memory allocation failure.

These are next-response probes. None of the proposed tool commands was executed,
and no full resumed coding workflow is claimed to pass. An additional exact-text
control in the resume history was not followed, so a new instruction is not a
general recovery guarantee.

### Recovery: a reproducible repeated-read decision

The captured failing turn again requested `cat src/math.js` in 51 generated
tokens. It did so before any cancellation in a freshly loaded process, after an
unrelated arithmetic request, and after a second clean model load. The arithmetic
request correctly returned `42`.

Appending an explicit request to stop reading and edit the function still
produced the same read command (48 tokens). A separate appended exact-text
control did return `PI_CONTROL_827`, so this recovery history does not exhibit a
general failure to receive new user text.

A bounded counterfactual then supplied up to three more copies of the *already
observed unchanged read result*. All three subsequent replies requested the same
read again. This is labelled simulated observation replay, not execution of tool
commands. It supports keeping the loop guard; merely allowing a few more
identical reads did not produce progress in this control.

The loop is a task-quality failure on the measured execution profile. Its root
checkpoint-versus-numerical cause is not established. A trusted equivalent-model
reference or logit comparison is still needed before blaming model weights or
changing numerical code.

## State and framing controls

- Repeated inputs produced matching decoded text/function calls and generated
  token counts across warm and fresh model processes. This is not a claim of
  bit-identical logits or all hidden/raw tokens.
- All 19 tool-bearing diagnostic prompts matched the reviewed checkpoint
  template token-for-token. The one ordinary-text arithmetic probe uses the
  existing text path and was not part of that tool-template comparison.
- No state carryover was detected by these controls. They do not prove all
  possible state or numerical defects absent.
- Both captured histories and all input ablations remain external with request
  hashes, raw response bytes and normalized reply hashes.

## Recommended follow-ups

1. Distinguish output-token exhaustion from generic server/resource failures in
   HTTP error reporting. Preserve the rejection of incomplete tool calls. Make
   the failure actionable and avoid deterministic HTTP-503 retries at the same
   insufficient cap.
2. Design an explicit interrupted-turn representation in the Pi/client layer.
   Preserve the original session record for audit, while making cancellation
   visible in the next serialized conversation. Do not silently rewrite histories
   inside the inference provider or network implementation. Qualify any policy
   against the original tasks before claiming recovery.
3. Keep the read-loop guard. Compare the exact captured loop turn against a
   trusted equivalent configuration before numerical changes; do not hide the
   failure by adjusting sampling or relaxing acceptance tests.

None of those runtime or client-policy changes is implemented by this report.

## Reproduce

Use a separately started, idle-GPU-guarded native qualification server and the
existing private loopback/SSH relay. The client executes no model-generated tools.

```sh
python3 tools/investigate_pi.py \
  --corpus /external/reliability-run/state/run \
  --base-url http://127.0.0.1:18080/v1 \
  --key-file /external/qualification-api-key \
  --output /external/new-investigation
```

`--tail-controls` selects the explicit-instruction controls.
`--cold-controls` selects three probes to run after a clean model restart.
`--follow-read-controls` performs at most four model replies, supplying at most
three counterfactual unchanged-read observations. Modes are mutually exclusive.
Output directories must be new. Responses are captured before metrics/parsing,
so a later diagnostic failure does not discard the received bytes.

The [machine-readable receipt](pi-failure-investigation-2026-11-30.json) records
input/output hashes, individual probes and comparison results. CPU parsing and
ablation regressions run with `python3 test/pi_investigation.py` and through the
existing serving-tools check. Full coding-task qualification is separate.
