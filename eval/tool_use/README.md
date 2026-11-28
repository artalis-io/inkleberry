# Tool-use regressions

A separate member of the evaluation stack. This directory owns its design,
protocol, calculator, native consumer, fixed regression cases and tests. It does
not import the held-out assessment or reference diagnostics. It changes no engine
code, public ABI, numerical policy, frozen quality score or reserve data.

Read [the boundary design](DESIGN.md). Typed-chat tool support remains unsupported;
this adapter uses the **existing public raw-token ABI** and installed host
tokenizer. It is not an OpenAI server or a production tool-execution framework.

The C worker only tokenizes, generates, cancels and returns raw tokens/status.
Python validates entire turns before calling the allowlisted integer calculator,
then appends request-local results for a follow-up generation. There is no Python
`eval`, shell, network, file-access tool or arbitrary function dispatch. Tool
expressions are bounded ASTs supporting integer `+`, `-`, `*` and parentheses.
Only prompts/tokens reach the worker; expected answers remain in the evaluator.

## Commands

```sh
# Independent CPU/mock tests; no SDK, model, GPU, Docker or third-party packages.
make -C eval/tool_use check
# Equivalent entry point from the shared evaluation stack:
make -C eval tool-use-check

# Installed native SDK consumer, not a duplicate engine build.
make -C eval/tool_use PREFIX=/absolute/path/to/ifn-sdk

# Explicit Linux RTX run; automatically invokes the existing UUID/idle guard.
python3 eval/tool_use/run.py \
  --worker "$PWD/eval/tool_use/build/worker" \
  --sdk /absolute/path/to/ifn-sdk \
  --model /absolute/path/to/inkling-checkpoint \
  --gpu GPU-APPROVED-UUID \
  --engine-revision FULL_40_CHARACTER_ENGINE_BUILD_REVISION \
  --output /external/new-tool-use-run
```

The SDK contains `include/ifn*.h`, `lib/libinkleberry.a` and
`lib/libinkleberry_backend.so.1`. Use the engine's existing source build/install
commands to obtain it. Native runtime requires its usual CUDA libraries; no
system installation, service stop or driver change is performed by this suite.
An explicit consumer build always recompiles this small worker, honoring current
SDK headers/libraries and compiler/linker flags even on coarse-timestamp filesystems.
Source revision is operator-attested; actual worker/provider/model bytes are
separately hashed. Evidence directories must be new and outside the repository.

Exit 0 means all fixed model cases and safety gates passed. Exit 2 means completed
execution with failed model cases. Unexpected native errors, truncation, scoped
cache reuse violations, failed recovery or incomplete execution exit nonzero and
cannot qualify. Raw turns, tool decisions, output and hashes remain external.
The runner owns and reaps its worker on cancellation/error; it does not restart
the worker to conceal a failing request.

The native worker remains in the outer supervisor's process group, so forced
runner timeouts also terminate the worker. Both pipe writes and reads are bounded
by a command deadline. Cases must contain the complete, unique six-case inventory
with required multi-call and scope coverage; they are validated/frozen before
model loading and saved as `frozen-cases.json`. Source, case, model and executable
hashes are verified again before publishing success. Editing inputs during a run
invalidates it. Numeric wire fields are range-checked before conversion/narrowing.

## Contract exercised

- Strict declared names, exact JSON argument schema, duplicate-key rejection.
- Exact calculator execution and use of results in final answers.
- Multiple calls in one turn and dependent calls across turns.
- Pre-run and decode cancellation, followed by deterministic same-worker probes.
- Interleaved host scopes, prohibited cross-scope reuse and request-local IDs.
- CPU failures for malformed/incomplete/unsupported frames and marker-like data.

Profile: production `nvfp4-mtp`, `fp8-graph`, 32K context, 2048 output tokens,
greedy seed42, top-p0.95, adaptive seven-token speculation, lookup enabled,
threshold0.8. Tool protocol requests effort zero. Unlike typed-chat input, raw
input cannot force a content-only assistant prefix while preserving tool
selection. One leading reasoning frame is explicitly accepted as bounded,
non-executable data and retained in exact raw history. Unknown sections remain
unsupported. Model failure and protocol safety are reported separately.

## Recorded RTX evidence

The initial probe stopped safely because it emitted a documented reasoning frame
that the first parser intentionally did not support. No tool executed. After
explicitly adding that section and its regression test, all **6/6** model cases
passed in one loaded worker: multiplication, signed expressions, two independent
calls, dependent calls, and two isolated request identities.

Pre-run and decode cancellation both recovered in that worker. The successful
run made 24 ABI generation requests: 22 completed normally, two were intentionally
cancelled. Seven follow-ups exercised same-scope cache hits; scope changes reused
zero tokens. Probe output remained identical after cancellation and tool work.
These are small fixed regressions, not held-out accuracy or full serving/security
qualification. No external side-effecting tool, concurrent serving scheduler,
OpenAI endpoint or GB10 execution was tested.

The independent workflow `eval-tool-use.yml` runs CPU/mock tests only. Normal
engine builds and release packages exclude all evaluation code.

[Machine-readable final evidence](records/rtx-2026-11-28.json) records the
committed suite revision, artifact/model hashes, case outcomes and safety checks.
The final committed suite repeated the successful 6/6 run: 24 generation requests,
eight tool executions, nine identical recovery probes, seven same-scope cache
hits and 17 scope changes with zero reused tokens. All six initial prompts matched
the official checkpoint template token-for-token in an independent offline CPU
check. That check is not a dependency of the suite. Fifteen separate CPU/mock
tests pass; the existing 22 evaluation tests still pass independently.

Full source archives, commands, both successful runs, the original failed probe
and raw receipts are preserved outside Git at
`/Users/mark/artalis.io/data/inkleberry-tool-use-2026-11-28/` and
`/data/scratch/inkleberry-tool-use-2026-11-28/` on core. Model/provider/worker/suite
hashes were verified after the final run, and both GPUs returned to their idle
preflight memory usage. Existing services and both Sparks were untouched.
