# Frozen phase-v1 HF behavioral reference

`tools/compare_phase_reference.py` is an optional Linux diagnostic, separate from
runtime and normal build dependencies. Reuse an existing isolated PyTorch
environment and the clean Transformers revision
`b62646bbda836d467060b7e3d64028202079b77d`. Never install into or modify a managed
inference environment. Imports and bytecode caches remain isolated/read-only.

```sh
make .build/context-tokens
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
PYTHONPATH=/external/pinned-transformers/src \
/existing/reference-env/bin/python tools/compare_phase_reference.py \
  --model /external/inkling-2-mini --counter .build/context-tokens \
  --native-root /external/completed-phase-v1-rtx \
  --reference-source /external/pinned-transformers \
  --source-revision '<exact clean Inkleberry revision>' \
  --gpu '<approved idle RTX GPU UUID>' --output /external/new-reference-run
```

The native directory must contain the complete AR/fixed/adaptive receipts from the
frozen nine-case phase-v1 experiment. Exact prompt text, token counts, native input
ID hashes, source and model identity are checked. The public C counter's `--ids`
mode exports its actual chat IDs; HF's official history template with effort
`none`, followed by the same explicit no-thinking assistant text prefix, must
produce identical IDs. Inputs are fed directly, avoiding a second generation
API's implicit template or sampling policy.

The reference officially expands the same original quantized checkpoint to BF16
with BF16 KV and eager attention/experts. The unrelated ModelOpt envelope is
removed only from the in-memory config; checkpoint files are never rewritten.
Remote code, optional downloaded kernels and network loading are disabled. This
is not arithmetic/quantization equivalence to native NVFP4/FP8 or a performance
comparison. Missing/unexpected/mismatched model keys fail collection.

One model stays loaded. Each case gets two fresh-cache greedy repetitions, with
1536 output tokens maximum and natural EOS. The reviewed 2048-token prefill chunk
schedule is reused. Code/prose cases run before exact-copy controls. All input,
output, loading, first-step logits, top-ten values, source hashes and failures are
retained outside Git. Existing native receipts are reused, not relabeled as new
runs. Matching behavior can support a model tendency, but cannot prove universal
numerical equivalence or exclude native defects elsewhere.

Both engines use the frozen semantic checks. Generated C executes only after the
strict 48 constant-return-function grammar passes, then independent C11 compilation
and a numeric harness must succeed. Invalid source is never executed. Prose still
requires manual review for coherence, refusal preambles and instruction-following.
`completed` indicates execution/instrumentation success; automatic quality and
repeat determinism are separate fields and may fail. Diagnostic timings are not
serving-speed measurements. The CUDA guard owns the process tree and a two-hour
upper bound. No service is stopped by this tool.
