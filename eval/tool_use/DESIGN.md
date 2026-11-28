# Tool-use qualification boundary

## Decision

Use the **existing public raw-token inference ABI**. No engine API, capability,
chat-message record, stream filter, kernel or numerical default changes.
The typed chat ABI does not support tool declarations/results; its text stream
correctly rejects generated tool sections. Raw token input/output already lets
an external adapter implement the checkpoint's protocol without weakening that
contract. This qualifies that adapter over the public ABI, not native typed-chat
tool support or OpenAI server conformance.

Everything new belongs to `eval/tool_use/`: its own C consumer, Python standard-
library protocol/orchestrator, cases, CPU tests, optional GPU runner and reports.
It is independent of `eval/client.c`, the frozen quality cohort/profile/scorers,
and reference diagnostics. Normal engine builds/packages do not include it.
Only public installed SDK headers/libraries and the existing GPU guard are reused.

## Ownership and flow

1. The host owns a conversation and an explicit cache scope. It renders trusted
   protocol tags separately from untrusted text. The installed host tokenizer
   encodes tags with special-token recognition and data with recognition disabled.
2. A persistent C worker loads one model/session and accepts bounded token arrays.
   `IFN_INPUT_TOKENS` + `IFN_OUTPUT_RAW_TOKENS` preserve tool control tokens. The
   worker copies callback spans immediately and returns raw IDs plus API status,
   finish reason and cache accounting. It knows nothing about tools/calculators.
3. The external parser accepts only complete EOS-terminated turns. It uses token
   IDs, not substring matching, to distinguish framing from marker-like user data.
   Unsupported sections, truncation, invalid UTF-8, mixed final text/tool calls,
   duplicate JSON keys, wrong names and malformed arguments fail closed.
4. The host validates **every** call in a turn before executing any. Only the
   allowlisted, side-effect-free integer calculator exists. Expressions use a
   bounded AST evaluator for integer addition/subtraction/multiplication; never
   Python `eval`, shell execution, imports, network or arbitrary function lookup.
5. The host assigns request-local call IDs and associates ordered results with
   calls. The model protocol names tools rather than supplying authoritative
   host IDs. Results are immutable data, appended only to that conversation.
6. Another ABI request consumes original history, exact generated assistant IDs
   and explicit tool-result messages. At most four calls/turn and four model
   turns are allowed. A final answer is scored separately from valid tool use.

The wire grammar follows Thinking Machines' pinned checkpoint template:
`message_system + tool_declare + content_xml + canonical tool JSON + end_message`;
calls are `message_model + name + content_invoke_tool_json + {name,args} +
end_message`, followed by `content_model_end_sampling`. Results use `message_tool
+ name + content_text + result JSON + end_message`. Effort zero is requested.
Raw-token input cannot force the typed-chat no-thinking prefix without also
preventing tool-call selection: the first live probe emitted a reasoning frame.
The adapter therefore explicitly accepts one leading `content_thinking` frame
as bounded non-executable data, retained in exact raw history. Reasoning alone
is not a completed turn. Tool-text/multimodal sections remain unsupported.

## Cancellation and isolation

No tool executes from a streaming callback or a partial turn. The native worker
supports pre-run request cancellation and callback cancellation after a bounded
number of tokens. The host checks its cancellation flag before each tool and
before follow-up generation; interrupted turns are never published to history.
After cancellation, the next request must succeed in the same loaded worker.
Unexpected native errors fail qualification, rather than silently restarting.

Each conversation owns history/results/call IDs. Cache scopes come from the
trusted test host; switching A/B must report no reuse. Tests interleave distinct
sentinels, inject marker-like result data and verify recovery after cancellation.
This exercises scoped inference; scopes are not application authentication.

## Evidence and tests

CPU tests exercise exact framing, malformed/duplicate JSON, undeclared tools,
bounded arithmetic, validation before execution, ordered multiple calls,
cancellation before dispatch, isolated histories and hostile marker-like data.
Installed-public-header native consumer tests use a mock provider and explicit
tokenizer fixture; mock evidence is never counted as model quality.

An explicit, guarded RTX run uses production NVFP4+MTP/FP8 graphs, greedy seed42,
2048 output tokens and 32K context. It records SDK/model/client/source hashes,
all raw turns, tool decisions and exact results externally. Fixed cases are
regressions, not held-out quality scores. Cancellation/invalid-input cases are
reported separately from model success. GB10 and external tool side effects are
out of scope. Missing access or a busy GPU leaves live qualification pending.

This design is checked in before implementation. A future production server can
reuse the ownership contract, but promoting this small evaluation adapter into
a serving SDK requires a separate review.
