# Serving transport qualification — 29 November 2026

Scope: the experimental POSIX HTTP/SSE stack, its replaceable transport boundary,
and a short real-provider Blackwell smoke. This is not a production availability,
model-quality, long-context or throughput qualification. Inference, CUDA kernels,
numerical defaults and goldens are unchanged. The lifecycle core is unchanged;
its CPU provider fixture was extracted into a shared test-only header.

## Dependency and architecture evidence

Keel's latest release was verified as **v3.6.0**, pinned to
`bedc7c63b9cb8f41ef56271981c33661e6aff804`. Its unmodified vendored build subset
is built through upstream Make. yyjson 0.13.0 is independently pinned. The
per-file manifest and mutation tests reject changed or extra dependency sources.
Upstream license notices, including llhttp, are retained and installed.

The scheduler and HTTP protocol contain no Keel types, headers or calls.
The alternative transport executable links the HTTP/coordinator and lifecycle
archives without Keel. Installed consumers compile using project public headers
only. Boundary mutation tests reject concrete-network or private-engine coupling.

## Executed CPU checks

Controller: macOS 26.6.2 ARM64, Apple compiler and Clang 22.1.8 sanitizers.
Linux: core-1 AMD64, GCC 13.3 and Clang 18.1.3 sanitizers.

- 20 real-socket cases, including 66 seeded malformed bodies, native validation
  before success headers, JSON/SSE semantics, generation reuse, FIN/RST, admission,
  body fragmentation, credential policy, per-request OOM and graceful shutdown.
- Six deterministic alternative-transport cases: ordinary completion, atomic
  BLOCKED retry, partial-write error without replay, blocked output stall,
  pending-drain stall and partial header-start failure without a second response.
- All 20 startup allocation boundaries fail in turn: no owned-memory or descriptor
  leaks in the tested paths.
- ASan/UBSan and TSan focused transport suites on both hosts; full host ASan/UBSan
  and TSan suites on the controller.
- Clang static analysis of both new library modules: no diagnostics.
- Host/provider regressions, installed C/C++ consumers, lint/audit checks,
  reference-free builds and extracted release/install-contract checks.
- Modular and amalgamated libFuzzer smoke targets, 10 seconds per target on the
  controller. This is smoke coverage, not exhaustive fuzz qualification.

Principal commands:

```sh
make -j4 check install-check install-contract-check serving-native
make serving-http-sanitize serving-http-thread-sanitize SAN_CC=clang
make lint audit-check reference-free-check release-check
make sanitize SAN_CC=clang SAN_CXX=clang++
make thread-sanitize SAN_CC=clang SAN_CXX=clang++
make fuzz-smoke amalgamation-fuzz-smoke FUZZ_RUNS=-1 FUZZ_SECONDS=10
```

Controller sanitizer/formatter paths selected the installed Clang 22 and
clang-format 18; Linux focused sanitizers used `SAN_CC=clang-18`.
Keel and llhttp themselves were instrumented through upstream's documented
`KEEL_EXTRA_CFLAGS` hook. The dependency's intentional HTTP/1.1 pipelining refusal
is tested as one complete response followed by connection close, not advertised
as pipeline support.

## Executed native checks

Idle-device guard selected only GPU
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05` on core-1: RTX PRO 6000 Blackwell
Max-Q, driver 620.70.10, native `sm_120a` provider. No existing inference service
was stopped or changed. The GPU returned to its initial idle state afterward.

External Inkling-2-Mini revision
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`; tokenizer, weights and MTP SHA256
values were independently read and supplied to the public artifact-manifest
extension. Model assets were not copied into Git or the serving package.

The native example dynamically loads the installed public provider ABI and owns
one native worker independently of Keel. The table records one successful final run per profile:

| Profile | Collected/SSE content, finish and usage parity | Two clients | Disconnect/reuse | Official OpenAI client | Clean shutdown |
| --- | --- | --- | --- | --- | --- |
| Default AR | Passed; also matched direct public-ABI example output | Passed | Passed | Collected and streamed | Passed |
| Fixed, draft 4 | Passed | Passed | Passed | Collected and streamed | Passed |
| Adaptive, draft 7 / lookup | Passed | Passed | Passed | Collected and streamed | Passed |

The arithmetic probe returned `12` for `7 + 5`. This is a transport smoke, not
held-out model-quality evidence. Disconnect/reuse proves a subsequent request
works; deterministic CPU tests separately establish native cancellation entry.
The official `openai==2.8.1` client ran in an isolated venv with an ephemeral test
credential. Native runs took about 49–50 seconds each **including artifact
verification/startup**; these durations are not inference performance measurements.

```sh
make -j4 CUDA_ARCH=120a install-infer-backend PREFIX="$PWD/.build/sdk"
make serving-native
# Supply external expected hashes; use the approved idle-device guard.
INKLEBERRY_TEST_GPU_UUID='<approved UUID>' INKLEBERRY_TEST_TIMEOUT_SECONDS=600 \
python3 tools/run_cuda_smoke.py "$PWD/.build/sdk/lib" \
  .build/openai-client/bin/python test/serving_native.py \
  --server .build/inkleberry-serve \
  --provider .build/sdk/lib/libinkleberry_backend.so.1 \
  --model /external/inkling-2-mini --profile ar --report /external/serving-ar.json
```

Fixed/adaptive runs used `--profile fixed` and `--profile adaptive` and the verified
MTP hash. AR additionally used `--direct .build/serving-direct`, compiled from
`examples/generate.c` against the installed public SDK. Exact source inputs,
artifact and executable hashes and profile reports are in the accompanying JSON.
Bulk logs and the venv dependency inventory remain outside Git in the operator's
`data/inkleberry-serving-transport-2026-11-29/` evidence directory.

## Not established

Windows HTTP serving, HTTP/2/completion backends, TLS/public deployment, arbitrary
harnesses/tools/Responses APIs, long-context serving, GPU throughput/latency and
GB10/Ampere HTTP execution remain unqualified. Prefix reuse is deliberately off
until a separately reviewed authenticated cache-scope policy exists. One model,
one prepared GPU session and one active generation per process remain the native
limits; concurrent HTTP clients do not imply parallel GPU execution.
