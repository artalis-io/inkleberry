# Output-limit reporting qualification — 30 November 2026

The former Pi request that exhausted 1,024 tokens and returned 503 now returns
HTTP 200 with `finish_reason: "length"`, in both streaming and collected modes.
The same native provider and model were used; no kernel, golden, sampling, context
or token-budget change fixes this behavior.

| Native probe | Result |
| --- | --- |
| Frozen discussion history, 1,024 tokens, streaming | 200, one `length` terminal and `[DONE]` |
| Same history, collected | 200, `length` |
| Frozen recovery history, cut at 45 tokens inside invocation, collected | 422, `incomplete_generation`, `max_tokens`, no Retry-After |
| Same truncated call, streaming requested, before headers | Same 422 |
| Full recovery turn after both rejected calls | 200, complete `tool_calls` response |
| Ordinary arithmetic after errors | 200, `stop`, answer `4` |

Native metrics: 4 output limits, 2 incomplete generations, 2 actual HTTP 422s,
zero 503s, and zero active/retained jobs afterward. The supervised server exited
0 and the selected GPU returned to 2 MiB. The other GPU remained at 26 MiB.
No unrelated service was stopped. Generated calls were inspected, not executed.

## SDK and CPU checks

The installed OpenAI Node SDK 6.26.0 ran against the real HTTP/Keel server with the
CPU provider double, with default retries enabled. Collected and pre-header SSE
422s each made exactly one request. An error after a complete call had already
streamed also made one request and raised an SDK error, without successful finish
or `[DONE]`. Ordinary 503s still made three attempts. A subsequent complete call
succeeded. Valid truncated text was readable in both modes with `length`.

```sh
node test/output_limit_sdk.mjs .build/serving-http-host /external/openai-6.26.0
```

The ordinary socket suite covers all these HTTP paths, metrics, recovery and
existing malformed-output behavior. Protocol regressions exercise every truncated
call prefix, final text deltas, reasoning visibility, incomplete UTF-8 scalars and
invalid UTF-8. These need no SDK, GPU or new dependencies.

## Provenance and reproduction

Candidate serving source: `e62a6ae`. An isolated native Linux build used:

```sh
make -j8 .build/inkleberry-serve
```

The candidate executable was placed in an isolated `bundle/bin`; the unchanged
qualified provider was copied to `bundle/lib/libinkleberry_backend.so.1`. The
existing `tools/run_cuda_smoke.py` idle-GPU guard launched a bounded supervisor
with explicit `INKLEBERRY_TEST_GPU_UUID`, tool adapter opt-in and the same external
model/hash configuration as prior Pi qualification. Requests used the loopback
qualification relay; both owned processes were stopped after the probes.

The [receipt](output-limit-2026-11-30.json) records source archive, executable,
provider, model, requests, responses, collector and metrics hashes. Detailed
captures and the executed collector remain in
`/Users/mark/artalis.io/data/ifn-output-limit-20261130`; native logs/builds remain
under `/data/scratch/ifn-output-limit-20261130` on core. No credential is checked in.
An initial build invocation used the nonexistent target `inkleberry-serve`; the
correct `.build/inkleberry-serve` target then built successfully.

The native GPU checks did not force an error after SSE output had already begun;
that boundary was exercised with real sockets and the real SDK using the CPU
provider double. This is serving-protocol qualification, not a new quality or
performance benchmark. The underlying Pi model task failures remain separate.

## Local verification

`make -j4 check install-check install-contract-check`, lint/source audits, and
`make sanitize SAN_CC=/opt/homebrew/opt/llvm/bin/clang SAN_CXX=/opt/homebrew/opt/llvm/bin/clang++`
passed. Modular and amalgamated fuzz-smoke targets also passed with that LLVM 22
compiler. An initial Apple-toolchain sanitizer process was stopped after sampling
showed it spinning in ASan/dyld initialization before application main; its log and
sample are retained separately. No project code was changed to work around it.

The final normal rebuild/install contracts, `reference-free-check`, extracted
source/C/C++ embedding/runtime `release-check`, final lint/source audits and the
real SDK consumer rerun all passed. CI results are tracked separately on PR #29.
