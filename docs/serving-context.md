# Context admission and long-context qualification

The provider owns tokenization and the configured session limit. `request_create`
reserves `max_output_tokens`, then encodes the **complete** prompt (chat framing,
assistant prefix and UTF-8 content included) into the remaining space. Equality
is accepted. Oversized input or an output reservation leaving no prompt space
returns `IFN_INFER_CONTEXT_LIMIT` (15), with validation-stage diagnostics and no
prepared request or native generation. No truncation or output-budget reduction
occurs. This additive status does not change ABI table or record layouts.

The serving core recognizes that typed status as a recoverable input rejection.
HTTP returns 400, `code: "context_length_exceeded"`, with instructions to reduce
messages or output budget. Streaming requests also receive JSON 400 before SSE
headers. This response has no Retry-After; retrying unchanged is inappropriate.
Other resource limits, allocation failures and malformed inputs remain distinct.
The fixed-cardinality `ifn_http_context_limits_total` counter and payload-free
request lifecycle records expose the rejection. The next request can use the
same loaded session. Keel does not count tokens or own model policy.

Tool requests are encoded by their model adapter on the worker, and their final
raw tokens are checked by the same provider reservation. The adapter's separate
bounded input/token storage can reject earlier; such a storage limit is not
mislabelled as a model context limit. Tokenization is never moved onto the HTTP
loop. Rejection can consume bounded queue capacity and host tokenization work;
it happens before GPU execution, not necessarily before queue admission.

## Configuration

`INKLEBERRY_SERVE_CONTEXT_TOKENS` selects session capacity in both service and
legacy positional CLI modes. Default: 8192, unchanged. The accepted configuration
range is 64..1048576; provider preparation and available memory remain authoritative.
A value accepted by configuration validation is not a claim of qualified quality
or performance at that size. Explicit request output reservations may still be
needed for small sessions. Use matched server/provider artifacts.

## Reproducible native qualification

```sh
make serving-native .build/context-tokens
# Build the paired provider with the existing native build machinery.
# Set the verified INKLEBERRY_TOKENIZER_SHA256 / INKLEBERRY_WEIGHTS_SHA256.
python3 tools/qualify_context.py \
  --server .build/inkleberry-serve \
  --provider /external/sdk/lib/libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model /external/inkling-2-mini \
  --source-revision "$(git rev-parse HEAD)" \
  --gpu '<approved idle GPU UUID>' --output /external/new-context-receipt
```

The existing idle-device guard and process-group supervisor contain the owned
server. No existing endpoint is used. The model loads once, with AR decoding,
zero temperature and prefix reuse disabled. Defaults: 512, 2048, 8192, 16384 and
32768 prompt tokens (within eight tokens), a 65536-token session, five repetitions
at each of three needle positions, alternating collected and streaming responses.
A public-host-API client counts each exact final template independently; HTTP usage
must agree. Real content is prefetched through ordinary native inference.

The runner checks exact retrieval, ordinary EOS, complete streams, usage, request
IDs, an exact-fit reservation, one-token-overflow and extreme-budget rejection,
interruption and subsequent recovery. A warm-up is recorded separately. Synthetic
prompts, exact commands, source/artifact/model hashes, per-request durations and
sampled memory/utilization/power remain in the external receipt. Samples every
0.5 seconds are observations, not guaranteed allocation peaks. Collected response
latency is not TTFT; visible streaming latency is measured on the client. HTTP
metrics provide decode-duration deltas, not an independent prefill benchmark.
Cancellation after worker activation does not establish its exact native phase;
the receipt explicitly reports that phase as unobserved.

Any wrong answer, ordinary request error, incomplete stream, usage mismatch,
telemetry error or failed recovery makes qualification fail. Successful cache
allocation alone never establishes context support. CPU oracle tests prove the
acceptance machinery and budget boundaries, not long-context model quality.

Executed hardware results, caveats and exact commands are recorded in the
[30 November qualification](validation/serving-context-2026-11-30.md).
