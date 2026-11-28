# Evaluation boundary

This is optional assessment tooling, not part of inference.

- The native adapter uses installed public `ifn_infer*.h` / `ifn_core.h` only.
  Do not include private engine headers, compile engine sources here, or add
  task-specific behavior to the engine to improve a score.
- Corpus, scorers, sandbox, reports and configuration live here. Normal engine
  build/source-package targets deliberately exclude this directory.
- Keep real assessment/reserve files, seeds, receipts and bulk outputs outside
  the checkout and build contexts. Only prompts enter the adapter job stream;
  expected answers never enter the native client or generated-code container.
- Freeze profile, corpus hashes, scorer code and sandbox image before execution.
  Once examined, assessment instances become regression data. Never claim an
  improvement on those same instances as a new held-out result.
- Reserve execution requires an explicit operator action, not an automatic retry.
- No Torch, reference-backend, kernel or CUDA SDK dependency in this adapter.
  Reuse only process supervision and the UUID/idle guard from tools/.
- Generated code runs only in disposable, resource-bounded CPU containers. No
  host fallback, network, GPU, privileged mode or Docker socket inside them.
- `make -C eval check` is CPU/mock evidence only. Real model quality requires
  explicit guarded execution, and failed/incomplete requests never count as passes.
