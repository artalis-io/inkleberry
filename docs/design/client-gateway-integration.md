# Client, gateway and speculative-serving integration

The v0.2.0 runtime is the baseline. Keep four delivery tracks separate:

| Track | Ownership | Acceptance |
| --- | --- | --- |
| Client examples | `examples/http/` | Public HTTP/SSE only; bounded retries before output, explicit cancellation, no execution of incomplete tool turns; executable CPU socket tests in `test/`. |
| Agent and gateway qualification | Existing `tools/pi/`, `tools/qualify_pi.py`; gateway compatibility controller under `tools/` | Reuse the pinned real agent and existing sandbox/graders. Gateway source is read-only and identified by checksum; no production routing or host changes. GPU qualification is explicit and uses hsctl for an approved pause/restore. |
| Operator configurations | `docs/serving-operations.md`, `deploy/` examples | Explicit latency versus throughput policies and measured capacities; do not silently change numerical profiles or defaults. |
| Batched speculation promotion | Private executor → optional provider contract → lifecycle → HTTP | Promote qualified native machinery through owned interfaces; never call a test prototype from HTTP. Preserve singleton kernels/goldens and request-selected arithmetic. Separately qualify cancellation, retirement, pending prefill, graphs, memory and real clients before enabling the policy. |

## Token-counting contract

The deployed Herding Sparks gateway calls `POST /tokenize` on the backend's
loopback listener before admitting a chat request. It sends `model`, `messages`,
optional `tools` and rendering flags; it requires HTTP 200 and a nonnegative
integer `count`. It does not forward the public client's Authorization header.
Its backend readiness probe uses `GET /health`. `/tokenize` itself is not a public
gateway passthrough route. The checked-out canonical HS repository is older than
the deployed gateway; qualify against the actual deployed source, without editing it.

Add a count-only endpoint, a readiness-compatible `/health` alias, and actual
configured context metadata. Counting and generation must share the same strict
HTTP message validation and canonical public chat/tool encoders. Do not count
concatenated strings or estimate from characters. Count the complete prompt,
including template markers and generation prefix; never silently truncate at the
worker context reservation. Unsupported custom templates, non-default continuation
and unsupported rendering options fail explicitly rather than returning a partial
count. Raw prompt counts, if offered, have distinct documented semantics.

The generic HTTP coordinator receives an injected count callback and a separate
count tool codec. It owns JSON/schema, response and authentication policy only.
The application composes a verified immutable CPU tokenizer, separate loop-owned
scratch and worker-owned tool scratch. Immutable tables may be shared; mutable
scratch may not. Reuse the existing verified tokenizer loader and public chat
encoder; no duplicate model template or second converter. Counting performs no
GPU work, creates no inference job and does not touch KV/prefix caches. Work and
memory remain bounded by the existing input/adapter limits; endpoint execution is
synchronous on the serialized loop, not a hard-real-time promise.

Direct serving retains its existing auth policy. A separately selected gateway-
managed loopback mode is an explicit trust-boundary choice, pending operator
confirmation. It must not bypass authentication in ordinary direct mode, and
must never enable a public listener or alter the HS gateway's allowlist.

## Required regressions

- Exact count versus real generation `usage.prompt_tokens`: multiple messages,
  roles/names, Unicode, literal special-token-looking text, tool schemas and
  matched tool-result history.
- Strict malformed/duplicate/unknown fields, alias mismatch, incompatible flags,
  absent codec, OOM, oversize input, no truncation and no generation admission.
- Counts during active inference do not borrow its scratch or change its result;
  use TSan plus a real model run.
- Real HS `count_prompt` consumes the response; gateway prompt-limit refusal is
  authoritative. Keep anonymous local gateway mode distinct from protected direct mode.
- SSE fragmentation, errors after 200, missing terminal records, cancellation,
  429/503 backoff and incomplete tool calls in the example/client tests.
- Extend existing source/model mapping review for changed HTTP ownership context;
  retain lifecycle proofs and negative variants. Do not broaden CUDA proofs.

Batched speculation is a separate executor/provider change: v0.2.0's production
batch executor/provider currently reject speculation. Native prototype evidence
does not remove that boundary. Expose a new explicit request profile/capability
only after the existing qualified proposal/verification implementation is promoted
with per-lane draft ownership, checked temporal planning, safe retirement and
installed-consumer tests. HTTP selects policy; it never implements acceptance,
model geometry, draft kernels or quantization policy.
