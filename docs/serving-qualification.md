# Serving metrics and persistent HTTP qualification

The serving stack exposes authenticated `GET /metrics` in Prometheus text format
0.0.4. It uses the same server-configured authorization policy as models/chat;
liveness/readiness stay unauthenticated. The Keel adapter is unchanged. Counters
and histograms live in the loop-owned lifecycle/protocol layers, never inference
mathematics. Scraping neither submits jobs nor resets model/cache/session state.

```sh
curl --fail http://127.0.0.1:8080/metrics \
  -H "Authorization: Bearer $INKLEBERRY_API_KEY"
```

No prompt, completion, credentials, principal, request ID, URL parameter or model
alias appears in metrics. Labels are fixed outcome names, HTTP status codes and
histogram bounds. No metrics dependency, allocation per event or unbounded label
registry is introduced. The injected transport v-table remains the only network
interface above the concrete adapter.

## Semantics

| Metric | Meaning |
| --- | --- |
| `ifn_serving_ready` | Prepared/bound, healthy and accepting lifecycle work. |
| `ifn_serving_active_jobs`, `queued_jobs`, `retained_jobs` | Current native execution slot, waiting jobs, and retained lifecycle ownership including draining/canceled jobs. Prefill/create/cleanup belong to the active slot. |
| `ifn_http_retained_responses` | Protocol response buffers still awaiting reclamation; can lag core retirement by one loop turn. |
| `ifn_serving_queue_capacity`, `retained_capacity` | Explicit configured bounds; queue saturation is distinct from worker failure. |
| `ifn_serving_jobs_admitted_total`, `jobs_retired_total` | Accepted envelopes versus final native/transport retirement. They converge at quiescence. |
| `ifn_serving_jobs_total{outcome=...}` | Exactly one final reason per retired job: ok, cancelled, deadline, backpressure, shutdown, provider, notification or rejected. Sum equals retired. |
| `ifn_serving_input_tokens_total`, `generated_tokens_total` | Valid public-provider usage, including partial canceled work; not proof of client delivery. Invalid provider result metadata is excluded. |
| `ifn_serving_decode_tokens_total`, `decode_seconds_total` | Matched tokens/time only when valid public run/prefill timing exists and run is greater than prefill. Ratio of rates gives effective post-prefill throughput, including callback/drain overhead—not isolated kernel speed. Missing timings contribute neither numerator nor denominator. |
| `ifn_serving_queue_wait_seconds` | Histogram of admission until worker start, or queued cancellation/deadline. |
| `ifn_serving_first_output_seconds` | Histogram of admission until first valid visible content/reasoning event copied into the lifecycle ring. Includes queue/create/prefill, excludes body parsing and wire/client delivery. Empty responses have no sample. |
| `ifn_serving_run_seconds` | Histogram of time inside `request_run`, including prefill, callbacks and cancellation/reset work. No sample if native run was never entered. |
| `ifn_http_chat_requests_total` | Chat handler attempts, including rejected authorization/input. |
| `ifn_http_chat_responses_completed_total`, `aborted_total` | Transport completion/abort for admitted chat responses; an HTTP error can complete normally. These are separate from native outcomes and peer receipts. |
| `ifn_http_errors_total{status=...}` | Protocol error response attempts for the fixed supported status set, including metrics/model authorization failures. Lower-level transport/parser failures before the handler are outside this counter. |

Core usage/outcome/timing totals are added **once at retirement**, after native
cleanup. Disconnect cannot discard their accounting; repeated polling/scraping
cannot double-count. Counters and nanosecond sums saturate at `UINT64_MAX` rather
than wrap. They reset with the process. Histogram cumulative bounds are 1 ms,
10 ms, 100 ms, 1 s, 5 s, 30 s, 120 s and +Inf. Metrics snapshots belong to the
serialized loop; they do not lock or call the provider.

## Qualification runner

`tools/qualify_http.py` owns an isolated test server process, never an existing
endpoint. It loads the model once and keeps the same PID/session throughout.
It reuses the existing process-tree supervisor, source verification and idle-GPU
guard; it never stops another service or resets native state to hide failures.

Each seeded shuffled block exercises collected and streamed requests, two clients,
native input rejection, wrong credentials, disconnect before reading headers,
disconnect during SSE, and queued cancellation with a principal-limit 429 check.
ALPHA/BETA probes share a prompt prefix but require distinct complete answers.
Baseline and post-disruption probes must match exact response hashes, finish
reasons and token usage. Ordinary failures are fatal; errors are not retried until
something passes. Injected disruptions must retire within a bounded wait before
an ordinary recovery probe is submitted. No worker/session restart is accepted.

This baseline qualification explicitly disables prefix reuse. This tests request isolation and recovery, not
cache-hit or authenticated cache-scope correctness. A before-headers disconnect
does not prove which CUDA phase was interrupted; deterministic CPU barriers cover
native-entry cancellation separately. Do not infer long-context quality here.

```sh
make -j4 serving-native
# Existing provider build machinery, with the correct native GPU target:
make -j4 CUDA_ARCH=120a install-infer-backend PREFIX="$PWD/.build/sdk"
# Supply the independently verified model SHA256 environment values documented
# in serving-transport.md. Output must be a new directory outside source/Git.
python3 tools/qualify_http.py \
  --server .build/inkleberry-serve \
  --provider .build/sdk/lib/libinkleberry_backend.so.1 \
  --model /external/inkling-2-mini --profile ar \
  --source-revision "$(git rev-parse HEAD)" \
  --gpu '<explicitly approved idle GPU UUID>' \
  --steps 1000 --seed 5090 --output /external/evidence/http-5090
```

Native runs require Linux and a clean exact source revision, or an explicit
`--source-manifest` archive attestation using the existing source verifier.
Executable/provider/model checksums, model profile and source files are retained;
provider/model inputs are checked for change before success. The API key is
random, in-memory and never written to evidence. Fixed/adaptive profiles use the
existing explicit native example options and require the MTP hash.

Short CPU conformance (also part of `make serving-http-check`):

```sh
python3 tools/qualify_http.py --fixture --server .build/serving-http-host \
  --steps 24 --seed 31 --output /external/evidence/http-cpu-31
```

The CPU provider is a public-ABI double; it cannot qualify GPU quality/performance.
The runner's own tests reject explicit ordinary errors and wrong answers and
validate the final accounting. ASan/UBSan and TSan targets include the short run.

## Evidence and resource acceptance

A new output directory contains `manifest.json`, exact `command.json`, ordered `history.jsonl`,
`server.stderr.log` and `summary.json`, including failure disposition. Keep the
seed and history on failures. Submit sequence and server response IDs allow
correlation without recording credentials/prompts/completions. Concurrency order
can vary; replaying a seed reproduces the workload recipe, not OS thread timing.

After a complete warm-up block, checkpoints record RSS, Linux descriptors/threads,
CPU time and GPU memory/utilization/power/temperature where available. Default
steady-state growth gates are 256 MiB RSS, 64 MiB VRAM, at most four transient
additional descriptors and no thread growth. These are explicit qualification
tolerances, not production resource limits or a proof of absence of all leaks.
Every checkpoint must remain ready/quiescent in both core and protocol with admitted=retired and reconciled
outcomes. Compare recovery latency/first-visible-SSE distributions for the same
probe; no peak-throughput claim is made from the mixed disruption workload.

Use `--steps`, `--checkpoint-every`, `--timeout-seconds` and growth thresholds for
longer reserved-device runs. The default is a bounded short run, not overnight.
A timeout/nonzero worker or incomplete stream fails qualification. The supervisor
kills only its own process group after cleanup; it never recreates the worker and
continues. Public exposure, TLS, broad harness compatibility and cache reuse need
separate qualification.

Executed Blackwell campaigns and CPU regression evidence are recorded in
[the dated validation report](validation/persistent-http-2026-11-29.md). Dedicated-memory GPUs require numeric device-memory telemetry. On GB10 only,
unavailable VRAM is recorded as `null` with `gpu_memory_kind: unified`; process
RSS and Linux `MemTotal`/`MemAvailable` are recorded separately. At least 8 GiB
of system-memory headroom must remain. These system counters cannot attribute
GPU allocations or establish a per-device VRAM-growth bound. Other devices with
unavailable memory still fail closed; the idle-compute guard is unchanged.

Opt-in cache counters, configuration and separate native qualification are
documented in [HTTP prefix reuse](http-prefix-cache.md).
