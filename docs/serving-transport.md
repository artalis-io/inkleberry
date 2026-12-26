# Replaceable HTTP transport

The serving stack has three independent layers:

1. `src/serving/core.c`: admission, leases of the execution slot, cancellation,
   copied output and native-handle lifetime. Only the public provider ABI.
2. HTTP protocol/coordinator: request validation, Chat Completions and Messages, JSON/SSE,
   HTTP errors and bounded response assembly. Consumes the lifecycle API and the
   `ifn_transport_api_v1` table, never a concrete event loop or network object.
3. `src/serving/transports/keel`: network implementation. All Keel includes,
   async ops, body readers, response pointers, watcher/timer/wakeup resources and
   stream-status translation live here. The composition root selects the table.

The generic public boundary in `include/serving/ifn_transport.h` contains only
opaque instance/request IDs, byte spans, scalar limits and callbacks. It is an
experimental versioned C v-table, independent of the inference ABI. Another
network backend implements the same table and passes the same conformance tests;
no provider or scheduler change is required. Socket descriptors, async-operation
handles, connection pointers, thread pools and allocator types never escape.

## Ownership and progress

Request method/path/header/body spans last only through the request callback.
The adapter captures headers before reading a potentially fragmented body, bounds
input and suspends before handing the request up. The protocol copies owned inputs
before returning. Response IDs include a generation, and are invalidated before
`closed` is delivered. Cancel/disconnect callbacks may reenter the coordinator;
they mark detachment, never free a running worker's data.

All methods/callbacks belong to the loop except bounded thread-safe `wake`.
`wake` queues a hint, never calls application code synchronously. Notification
coalescing is independent of authoritative core rings/results. Timer ticks keep
finite request/output deadlines alive even when no output is produced.

`write` returns ACCEPTED for an entire copied buffer, or BLOCKED with no bytes
accepted and a future writable hint. LIMIT is permanent. ERROR can include wire
progress: abort and never replay. A blocked frame is retained exactly once by the
protocol until accepted or aborted. Pending output means bytes not handed to the
kernel, not peer delivery. Finishing drains owned bytes before retiring the async
operation. A reserved core terminal is independent of network buffering.

The initial adapter binds loopback only and uses HTTP/1.1 readiness backends. No
TLS/authentication deployment or HTTP/2 support is implied. Sequential keep-alive
is supported; Keel 3.6.9 deliberately does not support HTTP/1.1 pipelining and
closes safely after the first response when pipelined input is detected. External listening
requires a separately reviewed authentication/deployment policy.

## Keel pin

Keel **3.6.9**, tag `v3.6.9`, commit
`f3dc96c5f37b6d4151e4b79368e0dd5ee95adf9b`, MIT.
The unmodified vendored build subset includes upstream tests because upstream
Make validates its curated test inventory while parsing even a library-only build.
Build through upstream Make; do not copy its source/build graph into this project.
The dependency can be updated without changing the generic transport contract or
inference build. Atomic stream admission and writable callbacks are public 3.6.9
APIs; do not rely on later local-main additions such as HTTP/2 close hooks.

## Build and run

```sh
make serving-http serving-native
make serving-http-check
make serving-http-sanitize serving-http-thread-sanitize SAN_CC=clang
make serving-http-install-check
```

`install-serving-http` installs three independent project archives (lifecycle,
protocol and Keel adapter), public project headers, the isolated Keel dependency
archive and dependency licenses. Consumers need no Keel/yyjson headers. The normal
inference library, dynamic provider and amalgamation remain network-independent.
`make check` also compiles the optional POSIX composition example.

Build the native provider with the existing CUDA machinery, then supply external
artifacts and **independently verified** expected hashes:

```sh
make -j4 CUDA_ARCH=120a install-infer-backend PREFIX="$PWD/.build/sdk"
export INKLEBERRY_TOKENIZER_SHA256='<verified tokenizer.json SHA256>'
export INKLEBERRY_WEIGHTS_SHA256='<verified model safetensors SHA256>'
export INKLEBERRY_API_KEY='<operator-provided credential>'
.build/inkleberry-serve /absolute/model/directory \
  "$PWD/.build/sdk/lib/libinkleberry_backend.so.1" 8080 ar
```

The example verifies hashes before readiness and dynamically negotiates the
public provider ABI. CUDA target selection follows the existing build docs;
`120a` is the Blackwell example, not a portable GPU default. No assets are bundled.
The optional final argument `fixed` or `adaptive` explicitly selects the existing
NVFP4 MTP profiles and additionally requires `INKLEBERRY_MTP_SHA256`. The default
`ar` retains provider defaults. Request parameters do not select GPU, files,
backend extensions or speculative policy.

The example owns a single pthread worker independently of the transport. Model,
session, generation and final teardown stay on that worker. SIGINT/SIGTERM are
handled by a signal-wait thread, never an async-signal-unsafe library call.
The first signal closes admission (new requests get 503 `Server draining`;
`/health/ready` answers 503 `{"status":"draining"}`) while admitted running and
queued requests keep running and are answered. At the drain limit
(`shutdown_ns`, 30 s in the service) or on a second signal the coordinator shuts
the core down, which cancels what remains; the cancelled work then has
min(`shutdown_ns`, 5 s) to retire. A poisoned session closes admission, fails its
remaining work with 503 and, once every response is retired, exits nonzero for
external process supervision; an unresponsive lifecycle also exits nonzero at the
limit. It never unloads code or force-frees handles underneath a live native
worker.

```sh
curl -fsS http://127.0.0.1:8080/health/ready
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $INKLEBERRY_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"stream":true}'
```

Health is unauthenticated. Models and chat use the configured authorization
callback. With no key configured, only anonymous loopback access is allowed;
unexpected credentials are rejected. Deployments must separately provide TLS,
credential rotation and per-user verified principal mapping before external use.
The built-in single credential is not multi-tenant authentication. Prefix reuse
is off by default. The opt-in [prefix policy](http-prefix-cache.md) derives scopes
from verified principals; client/default cache scopes remain forbidden.

For [Messages](anthropic-messages.md) and [images](serving-vision.md), use the
corresponding profile limits. The OpenAI-compatible text subset accepts string messages with system, developer,
user and assistant roles, optional names, temperature, top-p, uint64 seed, string
stops, one candidate, and matching `max_tokens`/`max_completion_tokens`. Unknown,
duplicate or unsupported options fail with 400; non-JSON bodies fail with 415.
Native request validation precedes success headers. Reasoning is separately named
and requires explicit provider-default opt-in. Streaming transport/provider errors abort without a
normal finish or `[DONE]`; clients must treat truncated streams as failures.
Output-budget handling is described below.

Defaults in the example: 64 connections, 16 retained jobs, 8 queued, 2 retained
per principal, 1 MiB input/answer budgets, 30 s queue wait, 120 s total request
budget, 5 s output stall and a 30 s drain limit. Reservations include draining
responses. Slow clients cannot expand native output storage without bound; CPU
prefill without pending output is not an output stall. Tune these explicit
capacities at the composition root for a deployment, not inside inference.

For a concise operating procedure and the exact configuration boundaries, see
[serving operations](serving-operations.md). Equal-duration transport/serving
timeouts use [conservative cutoff ordering](deadline-timer-ordering.md); deadline
cancellation remains cooperative.

## Validation and limits

- `test/serving_http.py`: 43 real-socket tests against a CPU public-ABI double,
  including fragmented UTF-8 bodies, SSE ordering, native validation, deadlines,
  authentication, allocation faults, seeded malformed protocol inputs, FIN/RST,
  queue limits, keepalive and shutdown.
- `test/serving_transport_fake.c`: links without Keel. Verifies replacement,
  atomic BLOCKED retry, partial-error no replay, stalled output/drain and failed
  header-start handling. Writable hints alone cannot reset a stall timer.
- `test/serving_http_oom.c`: all startup allocations fail in turn, with memory and
  descriptor counts returning to baseline.
- Installed C/C++ consumers and dependency/boundary mutation guards keep the
  public interface independent and reject modified/unpinned dependency sources.
- `test/serving_native.py`: opt-in real-model collected/SSE parity, optional direct
  public-ABI AR comparison, two clients, disconnect/reuse and graceful shutdown.
  An installed official OpenAI client is exercised when available; the test
  supplies an ephemeral in-memory credential. Run inside the existing idle-GPU guard, with assets/hashes external:

```sh
INKLEBERRY_TEST_GPU_UUID='<approved idle UUID>' \
INKLEBERRY_TEST_TIMEOUT_SECONDS=600 \
python3 tools/run_cuda_smoke.py "$PWD/.build/sdk/lib" \
  python3 test/serving_native.py --server .build/inkleberry-serve \
  --provider .build/sdk/lib/libinkleberry_backend.so.1 --model /absolute/model \
  --profile ar --report /external/evidence/serving-ar.json
```

These are experimental serving components. HTTP/2, TLS termination, Windows
serving, Responses APIs, broad harness compatibility, long-context serving,
GPU throughput and production availability are not established by CPU tests.
Actual qualification results and unexecuted checks are recorded separately in
`docs/validation/serving-transport-2026-11-29.md`.

Authenticated `/metrics` and the persistent HTTP qualification runner are described
in [serving metrics and qualification](serving-qualification.md).


Optional function-tool support is described in [the tool contract](design/streaming-tool-calls.md). It uses a separate model adapter and raw-token ABI; the original text path remains unchanged.

## Output limits and incomplete tool turns

A clean native output-limit result is not a transient backend failure. Valid text
returns HTTP 200 with `finish_reason: "length"`, for collected and streamed output,
including requests using the tool-aware adapter. An open text/thinking section is
closed at the byte boundary; an incomplete trailing UTF-8 scalar is omitted.
Reasoning visibility still follows the configured opt-in. No token budget, sampling
parameter, kernel or inference result is changed.

A limit reached in a tool invocation, a new message header, or a tool-bearing turn
without a normal end marker must not authorize execution. Before response headers,
return HTTP 422 with error `code: "incomplete_generation"`, `param: "max_tokens"`
and advice to increase the budget. There is no `Retry-After`. A request repeated
unchanged is not a recovery action. If streaming has already started, emit the same
error object in a `data:` SSE frame, then close without a successful finish reason
or `[DONE]`. Consumers must discard calls from any failed/incomplete turn, even
when a prior complete call was streamed. The server never executes tools.

Malformed protocol, provider failures and capacity failures retain their existing
error handling; reaching a limit does not excuse malformed bytes already rejected.
`ifn_http_output_limits_total` counts successfully classified budget exhaustion;
`ifn_http_incomplete_generations_total` counts its rejected turns, including errors
after streaming headers. `ifn_http_errors_total{status="422"}` counts actual HTTP
422 responses, not streams whose headers were already HTTP 200.

The optional SDK regression uses an existing installation, without downloading:

```sh
make .build/serving-http-host
node test/output_limit_sdk.mjs .build/serving-http-host /external/openai-6.26.0
```

It verifies default SDK retries do not replay 422 responses or SSE errors, valid
text returns `length`, ordinary 503 failures still retry, and a subsequent request
succeeds. Socket/protocol regressions run in ordinary `make check` without Node,
SDK packages, models or CUDA.

## Request correlation and lifecycle records

Chat responses, including pre-admission errors, carry a server-generated
`X-Request-ID`. The CLI emits payload-free JSONL lifecycle records on stderr using
a bounded, replaceable diagnostics sink. Set `INKLEBERRY_SERVE_BUILD_ID` to the
release/commit label used by your artifact manifest; the default is the binary's
version. Model identity uses the startup-verified weights checksum. Labels are
validated by `--check-config`; incoming request IDs are not trusted or echoed.

See [the observation contract](design/request-observability.md) for ownership,
measurement definitions, best-effort delivery and pressure behavior. The provider,
scheduler and transport do not perform log I/O. Embedders can install a different
`ifn_http_config.observe` sink or omit it. Monitor
`ifn_http_observation_dropped_total`; it has no per-request metric labels.

## Context budgets

See [context admission and qualification](serving-context.md) for session capacity,
recoverable context errors and real-prefill qualification. Defaults remain unchanged.
