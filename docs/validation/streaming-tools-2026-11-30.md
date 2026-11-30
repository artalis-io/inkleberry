# Streaming function tools — validation

The optional adapter consumes the existing public raw-token ABI. No provider ABI,
kernel, sampling default or golden token sequence changed. Keel stays at 3.6.0.
The network adapter, HTTP coordinator, model framing and lifecycle remain separate.

## CPU and packaging checks

- 31 socket tests: ordinary text plus collected/streamed tool calls, correlated
  results, multiple calls, fragmented arguments, unsupported requests, native
  malformed/truncated output, disconnect/reuse, allocation faults and response
  escaping budgets. The same cases run against an installed consumer.
- Eight protocol cases: independent checkpoint-template oracle, a synthetic BPE
  merge spanning adjacent JSON pieces, literal-control injection resistance,
  Unicode at argument-fragment boundaries, every truncated prefix of a call,
  duplicate/unknown IDs and keys, allocation cleanup and reasoning visibility.
- Two native-qualification-client cases cover actual HTTP requests and strict
  numeric answer acceptance (no substring/negation false positives).
- Lifecycle cancellation during worker preparation proves native request creation
  is skipped and owned input remains valid until retirement.
- Existing alternative-transport cases and 20 startup-allocation boundaries pass.
- Full host/installed/custom-install checks, ASan/UBSan, TSan, source/embedding/
  runtime extraction checks, reference-free checks, formatting and architecture
  audits pass. Fuzzer smoke: 1,000 runs per existing modular/amalgamated target.

Focused sanitizer targets now use a separate host-codec archive per build folder;
they cannot overwrite the normal or other sanitizer's host archive.

## Native qualification

Executed on `ssh core` (`rtx-85b4`), Linux AMD64, GCC 13.3, CUDA 13.5.37,
RTX PRO 6000 Blackwell Max-Q, approved GPU
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, `sm_120a`, AR profile.

The source-archive checksum and separately captured source manifest pin server
revision `9450220ffed4092745dd9c0979203985bfc913a5`. Native release artifacts were
built through the existing `make serving-package` graph and validated after
extraction. The test client uses a separate process group and temporary private
credentials. Only that test process is stopped; no installed service is touched.
Machine-readable evidence records both server and client identities.

Build, from the isolated extracted source:

```sh
make -j4 CUDA_ROOT=/usr/local/cuda-13.5 CUDA_ARCH=120a \
  serving-package serving-tools-check serving-http-check \
  SERVING_SOURCE_REVISION=9450220ffed4092745dd9c0979203985bfc913a5 \
  SERVING_SOURCE_MANIFEST=/data/scratch/ifn-tools-20261130-9450220-input/ifn-tools-20261130-manifest.json
```

Qualification uses the existing `tools/run_cuda_smoke.py /usr/local/cuda/lib64`
idle-device guard and `tools/qualify_tools.py --bundle ... --model ...` with the
verified external tokenizer/weight hashes. No model or credential is in Git or
in the application archive.

Six real requests exercise a collected calculator call/result, a streamed call/
result, ordinary text after tool use and `tool_choice: none`. The controlled
expression is `19*23+7*11`; the caller supplies `514` only after validating the
returned function and arguments. The server never executes the function. Both
result turns and both text probes must answer correctly and terminate normally.

The successful strict run took **50.91 seconds**, including **48.64 seconds** of
cold startup/artifact verification. Metrics reconcile six admitted/retired jobs,
662 input tokens and 434 generated tokens. Both tool-result answers are exactly
`514`; ordinary text and `none` answer `4`. The test server exits with status 0.
Postflight shows no compute process, GPU memory restored to 2/26 MiB and unchanged
pre-existing listening ports.

The initial runner failed before its first HTTP request because its helper name
shadowed the HTTP module; the runner was corrected and a CPU regression added.
The server shut down cleanly in that failed attempt. Subsequent native runs pass.

See [machine-readable evidence](streaming-tools-2026-11-30.json) for exact hashes,
answers, timings, request metrics and postflight. Bulk logs stay outside Git in
`data/inkleberry-tools-2026-11-30/` on the controller.

## Boundaries

This is controlled Blackwell AR protocol qualification, not a new throughput,
quality-benchmark, long-context, GB10, Ampere or speculative-profile qualification.
Forced tool choices, strict JSON Schema, parallel-call controls, multimodal inputs
and server-side tool execution remain explicitly unsupported. Arguments are
validated before SSE fragments are emitted; partial native argument bytes are
not exposed. See [the operator contract](../design/streaming-tool-calls.md).
