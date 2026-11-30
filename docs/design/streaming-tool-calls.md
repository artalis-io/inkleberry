# Streaming tool calls — serving contract

Inkling's checkpoint template supports `tool_declare`, named model invocation
sections, tool-result messages and multiple calls. The current provider's text
chat intentionally rejects these sections. The public raw-token ABI already
supports the needed execution; kernels, sampling and provider ABI stay unchanged.

Use a separate Inkling serving adapter with the public tokenizer and raw-token
ABI. HTTP owns OpenAI field validation/serialization; the adapter owns segmented
prompt construction and model control-token decoding. A bounded worker prepare
callback tokenizes admitted tool requests on the existing GPU worker, never the
network loop. The lifecycle copies raw-token events without interpreting them.
Keel and concrete network concepts remain confined to the existing transport.
Ordinary text requests retain their current path and numerical defaults.

Initial protocol: function declarations, `tool_choice: auto|none`, assistant
`tool_calls`, correlated `role: tool` results, collected responses and SSE deltas.
Required/named choices, `strict:true`, parallel call controls and arbitrary
JSON-schema enforcement are rejected explicitly. The server never executes tools.
Call arguments must be JSON objects; duplicate keys, unknown names, mismatched
headers, unresolved/duplicate IDs and truncated calls cannot produce successful
`finish_reason: tool_calls`. IDs and indexes are stable within a response; IDs are checked against the supplied
history so a restart or replica change cannot create an ambiguous correlation.

All native sections are parsed by token identity, not searches in decoded text.
Untrusted declarations, names, arguments, results and user text are encoded with
special-token parsing disabled; only adapter-owned markers become controls.
Schema JSON remains descriptive metadata, not an argument-validation guarantee.
Bound declarations, history, calls, nesting, output bytes and token capacity.
Validate complete calls before publishing them; split their validated arguments
into bounded SSE fragments. This trades early partial-call latency for explicit
failure semantics. A stream error has no success terminal or `[DONE]`.

Request graphs and preallocated token storage survive worker/native retirement.
Output parser state is request-private. A blocked transport never replays a
partially accepted frame. Cancellation, disconnects and shutdown use existing
generation IDs and cancellation ownership; queued cancellations skip preparation.
No tools or template markers may leak into ordinary content as a fallback.

Tests: checkpoint-template/control-token parity; fragmented Unicode/JSON; multiple
calls and result round trips; invalid/truncated sections; unknown/duplicate IDs;
allocation failures; cancellation before/during prepare and generation; blocked
writes/disconnects and slot reuse. Existing text, sanitizer, installed-consumer,
release and alternative-transport suites remain mandatory. Native tool generation
and a subsequent result turn must be demonstrated on an approved idle GPU before
advertising model-backed tool support.


## Operator interface and limits

Opt in using `INKLEBERRY_SERVE_TOOLS=1` in the service EnvironmentFile. It defaults
to 0 to preserve existing deployments. Keep the external model directory immutable:
the provider verifies its artifact manifest, and the host codec opens the same
`tokenizer.json`. The adapter verifies all required control IDs on the worker.
Ordinary requests without `tools` keep the existing text path and sampling defaults.

Tool requests: at most 64 KiB JSON, 32 unique function declarations, 64 messages,
64 historical calls and eight new calls. Arguments are JSON objects, at most 8 KiB
serialized per new call. Each text/reasoning section is at most 32 KiB; total text
and reasoning are separately capped at 32 KiB. The immutable owned envelope must
also fit the configured serving budget. The native host reserves a 4 MiB
envelope budget when tool mode is enabled (the text-only default remains 2 MiB). Nesting is limited to 32 and objects to
128 keys. Stops are rejected for tool turns, rather than truncating arguments.

Streaming validates each complete call before emitting its arguments in fragments
of at most 512 UTF-8 bytes. It does not expose partial native argument bytes before
validation. Text/reasoning sections in tool mode are similarly buffered to their
section boundary; ordinary text streaming remains incremental. Native raw-token
usage includes framing. First-provider-output metrics can precede the first
visible HTTP delta; they are not a wire TTFT measurement.

Use `make serving-tools-check serving-http-check`, sanitizer variants, and installed
consumer checks. `install-serving-tools` installs the optional model adapter archive
and headers separately; inference and transport archives never link it implicitly.
The native binary's composition root opts into this adapter only when configured.

References: the checkpoint's external `chat_template.jinja` and the official
[OpenAI function-calling streaming contract](https://developers.openai.com/api/docs/guides/function-calling).

Text content may also be a nonempty array of at most 128 `{ "type": "text", "text": "…" }` parts. Each part uses the checkpoint's separate message framing; untrusted text never becomes control tokens. Other part types/fields are rejected. The optional [Pi qualification](../pi-qualification.md) exercises this through a real client.
