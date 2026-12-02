# Selective-precision code and real-client qualification

This experiment tests whether the first Q/R/G/S BF16 result generalizes beyond
the two previously examined prompts. It does not change production precision,
CUDA kernels, goldens, serving code, Keel or the public inference ABI.

## Boundary

`test/projection_provider.c` is a separately built **diagnostic provider**. It
wraps native session creation/destruction and links existing test-only numerical
taps. The normal provider and all production source groups remain unchanged.
The ordinary HTTP application loads this provider using its existing public ABI;
no private engine types or diagnostic options enter the serving layer.

The diagnostic image refuses preparation unless its explicit test mode is set.
`none` is the unmodified NVFP4 control, `nvfp4-replay` is the arithmetic-path
control, and `bf16` replaces only first-visit Q/R/G/S outputs. Original BF16 input
bytes must match the previously verified checkpoint concatenation SHA-256.
Model descriptors and K/V dispatch remain intact. Graphs, FP8 KV, greedy AR and
MTP-off are preserved. Short requests get a BLAS handle before graph recording.
The separate 30,191,616-byte operand allocation is diagnostic overhead, not part
of the production memory planner. It is explicitly owned until successful native
session destruction, including failed preparation. BUSY close retains ownership.
This provider is never installed or packaged as a production backend.

## Frozen new code cohort

Six newly authored C functions: lower bound, unsigned GCD, strict uint32 parsing,
stable in-place removal, left rotation, and checked final signed sum. Each has a
natural short prompt and a real approximately 8K-token prompt. Inputs, Python
oracles, trusted C references, seed and hashes are frozen **before generation**.
The same frozen corpus is used by all three variants, with two repetitions using
collected JSON and SSE: 24 requests per variant, 72 total.

These functions are held out from previous qualification prompts, not necessarily
model training. After the first run, this corpus becomes regression evidence.
The existing twelve-task corpus and Pi fixtures are regression data and must not
be relabeled as a new held-out result.

Expected test inputs/results never enter model prompts. Scorers check duplicates,
empty arrays, signed/unsigned boundaries, overflow, in-place order, bounds canaries,
unchanged inputs and invalid parsing. Independent trusted C implementations must
pass every frozen scorer before model execution. Generated C executes only in an
existing digest-pinned CPU container: no network/GPU, read-only root/input mounts,
dropped capabilities, unprivileged user, bounded CPU/memory/PIDs/output and an
in-container kill deadline. There is no host execution fallback.

No ordinary HTTP/provider errors, unfinished streams, changed tokenization,
missing lifecycle cleanup, changed artifact identities or greedy JSON/SSE
content/usage differences are accepted as completed collection. Model-quality
failures are retained separately; incomplete or unexecuted cases never pass.

## Real Pi workflows

Use the existing pinned Pi 0.73.1 SDK and its actual tools through
`tools/qualify_pi.py`, against each isolated diagnostic HTTP worker. Run unchanged
`smoke` and `reliability` suites with the original `preserve` cancellation policy.
Independent test/oracle results matter, not the agent's claim that it succeeded.
Pi's existing fixtures exercise file reading, searching, edits, test execution,
session reopen, feature preservation and cancellation/resume. Client versions,
request/event logs, policies and failures remain recorded. Use the same Node/Pi
installation for all variants; install or upgrade nothing globally.

The existing macOS supervisor contains the client with `sandbox-exec`. Connect
through an owned SSH loopback forward to the owned remote test service. Never
point it at an existing inference service or real repository. The native runner
publishes a private `awaiting-pi` progress record containing the ephemeral port
and credential **path**, never its value. A controller transfers that one-shot
credential privately, runs both sandboxed suites, and writes `pi-complete.json`
with their evidence and dispositions. The native runner waits at most 1800 seconds,
then verifies idle state and shuts down. Credentials and forwards are removed.
No code-quality success can turn a failed Pi workflow into a pass.

## Commands

```sh
BACKEND=epoll make -j2 CUDA_ARCH=120a serving-native .build/context-tokens \
  .build/libinkleberry-projection.so.1
make selective-qualification-check
python3 tools/selective_cases.py --counter .build/context-tokens \
  --model /external/inkling-model --output /external/new-cases
INKLEBERRY_TEST_GPU_UUID=GPU-APPROVED-UUID INKLEBERRY_TEST_TIMEOUT_SECONDS=3600 \
python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 python3 \
  tools/qualify_selective_http.py --server .build/inkleberry-serve \
  --provider .build/libinkleberry-projection.so.1 --counter .build/context-tokens \
  --keel-archive .build/libkeel.a --model /external/inkling-model \
  --cases /external/new-cases \
  --operands /external/projection-reference/matrix/state-2/projection-1.source.bin \
  --code-image sha256:EXISTING_IMAGE_DIGEST --mode bf16 \
  --gpu GPU-APPROVED-UUID --source-revision FULL_COMMIT_SHA \
  --pi-wait-seconds 1800 --output /external/new-bf16-run
```

Run `none`, `nvfp4-replay` and `bf16` sequentially on the approved idle GPU, using
new output directories and identical corpus/toolchain/client parameters. Archives
also require `--source-manifest`. While a runner awaits Pi, use the existing
[Pi supervisor commands](pi-qualification.md) with its private loopback endpoint,
then signal completion through the external receipt. All bulk inputs, outputs,
private credentials and disposable client workspaces remain outside Git.

Use the approved second RTX while the first finishes endurance; record overlap.
This is correctness evidence, not isolated performance. Keep the same-device
confirmation queued after endurance. Do not change defaults based only on the
original two cases or silently retry/relax failing new cases.

## Executed comparison

The [2 December code and real Pi comparison](validation/selective-heldout-pi-2026-12-02.md)
recorded 10/12, 10/12 and 11/12 code cells for native, replay and selective BF16.
All three passed Pi smoke and 2/4 reliability cases. Defaults remain unchanged.
