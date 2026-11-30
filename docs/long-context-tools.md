# Long-context tools and real-agent qualification

This is qualification tooling, not a change to model arithmetic, production input
limits, tool execution policy or the network backend. Keep the ordinary text
context qualification separate from tool/agent claims.

## Native OpenAI-compatible tool matrix

`tools/qualify_long_tools.py` owns one native server (AR by default) and uses the existing idle
GPU guard, source attestation and process-group supervisor. It constructs real
8K, 16K and 32K prompts from deterministic opaque record identifiers, calibrated
through the **public Inkling tool adapter and tokenizer**. `context-tokens` gains
an optional `--tools` mode for complete JSON/template counts; ordinary chat counting
is unchanged. Native usage must agree on every call.

Each size runs collected and streaming conversations with two full lookup/result/
answer cycles, retaining all previous messages. Tool names, exact arguments,
identities, result correlation, finish reasons, usage and answers are checked
before the qualifier executes its harmless local lookup. Invalid or incomplete
calls never execute. Every ordinary request must succeed; any failed case fails
the campaign. There is no retry, history truncation or budget change to improve
scores. Full synthetic requests/responses and metadata remain outside Git.

```sh
make serving-native .build/context-tokens
# Set the existing verified tokenizer/weights hash environment variables.
python3 tools/qualify_long_tools.py \
  --server .build/inkleberry-serve --provider /external/sdk/lib/libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model /external/inkling-2-mini \
  --source-revision "$(git rev-parse HEAD)" --gpu '<approved idle GPU UUID>' \
  --output /external/new-long-tools-receipt
```

Session capacity is explicitly 65,536, output budget 1024, temperature zero,
prefix reuse disabled. Existing tool input limits remain 64 KiB JSON / 64 messages;
calibration that cannot fit fails clearly. Allocating a session never establishes
quality at its maximum size. Dense identifiers are a particular workload, not
broad natural-language/reasoning quality evidence.

## Real Pi 0.73.1 sessions

The optional `long-context` suite reuses `tools/qualify_pi.py`'s existing macOS
sandbox, pinned client installation, credential handling and bounded supervisor.
It neither installs dependencies nor changes the existing smoke/reliability cases.

```sh
python3 tools/qualify_pi.py --suite long-context \
  --base-url http://127.0.0.1:18755/v1 --key-file /external/private-qualification-key \
  --client-root /external/pinned-pi --node /external/node/bin/node \
  --counter .build/context-tokens --tokenizer /external/tokenizer.json \
  --output /external/new-long-agent-receipt
```

The endpoint must be an explicitly owned, isolated qualification server with tools
enabled and the same external tokenizer, not an existing production endpoint.
For an SSH host prohibiting forwarding, reuse `tools/pi/ssh_relay.py`; it preserves
JSON/SSE and request IDs without adapting model output.

Two immutable synthetic files contain dense identifiers and two known record
values. The actual SDK read tool (via its documented custom filesystem operations)
may read only that case's file. No shell/write/edit tools or extensions are enabled.
The agent must read it once, return the first value, persist and reopen the session,
then return both values as JSON from the retained history without rereading. The
8K+/16K+ floors apply to measured post-read prompt counts, not fixture byte sizes.
Retries and compaction are disabled; request/time/repetition budgets are bounded.

The independent Python grader requires the full original tool result, unchanged
reopened and outgoing histories, exact answers, successful/correlated tool calls,
three ordinary HTTP requests, unique request IDs, valid finishes and provider usage
matching the public template counter. Client success assertions cannot replace
these checks. Counter/tokenizer fingerprints are recorded and rechecked.

API-key bytes and headers are never captured. Captured prompts, files, session
histories and completions are synthetic test material in the external receipt.
The workload is read-only; sandbox filesystem/network restrictions are inherited.
This demonstrates specific pinned-client read/reopen workflows only. It does not
establish arbitrary coding reliability, production authorization, prompt-injection
resistance, every long-context task or exact native cancellation phase over HTTP.

## Regression coverage and reporting

CPU tests reject wrong/extra/duplicate tool arguments, malformed/incomplete streams,
changed IDs, wrong token counts, rewritten/reopened history, missing or repeated
reads, truncated tool results, hidden retries and fabricated success claims.
JavaScript fixture generation is checked against an independent Python definition.
Existing protocol, sandbox, host/install, sanitizer and release suites remain in
place. Report executed native/SDK checks separately from CPU oracle checks; retain
failed receipts rather than adjusting kernels, numerical goldens or frozen tasks.

## Existing speculative profiles

Both `qualify_long_tools.py` and `qualify_mixed_http.py` accept
`--profile ar|fixed|adaptive`, defaulting to `ar`. Workloads, context sizes,
request budgets and acceptance checks are unchanged. Each campaign owns a new
server with one explicit profile; it never changes a live worker's profile.

For `fixed` or `adaptive`, supply the approved `INKLEBERRY_MTP_SHA256` as well as
the existing tokenizer/base-weight hashes. The qualifier includes `mtp.safetensors`
in its before/after artifact identity and rejects an absent/mismatched expected
MTP checksum before launching. The existing native CLI remains the authority for
profile tuning: fixed four-token drafts, or adaptive seven-token drafts with
lookup and threshold 0.8. No new tuning knobs or model arithmetic are introduced.

Run the same real Pi suite against an owned server configured with the matching
profile. Compare semantic correctness and each profile's own recovery baseline;
do not force speculative outputs to match AR raw tokens or refresh goldens.
End-to-end tool latency is not isolated decode throughput, and draft acceptance
rates are not exposed by the current public HTTP metrics. Do not invent acceptance
measurements from output tokens alone.

Executed device/profile results: [RTX and GB10 speculative serving qualification](validation/speculative-serving-2026-11-30.md).
