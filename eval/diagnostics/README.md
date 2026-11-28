# Arithmetic diagnosis

This optional experiment follows the first frozen assessment. Its 19 failed
arithmetic cases are **diagnostic regression data**, with the one passing case
retained as a positive control. Results never replace the original 81/100 score,
and this experiment never reads or runs the reserve tasks.

`arithmetic_reference.py` selects those exact cases, independently recomputes
their integer oracles, and verifies that the official tokenizer/template plus
the explicit no-thinking assistant prefix produce identical IDs to the installed
native public chat encoder. It also checks input lengths against original receipts.
`prompt_tokens.c` uses installed public host headers and `libinkleberry.a` only.
Neither file is part of the engine or normal build/source packages.

The independent implementation is pinned Transformers
`b62646bbda836d467060b7e3d64028202079b77d`, loaded offline from a clean checkout.
Only the `reference` mode imports Torch/model code. It reuses the previously
audited official checkpoint conversion, retains source BF16 linears, and
dequantizes source packed experts to BF16. The unsupported ModelOpt quantizer
envelope is removed in memory; checkpoint bytes and reference source are unchanged.
Incomplete checkpoint loading or non-finite logits fails the run.

All paths use greedy generation, no thinking, the same exact prompt IDs and a
2,048-token output budget. Reference generation uses explicit argmax with the
checkpoint EOS ID 200006 and eager attention/experts, no hub kernels, TF32 or
reduced-precision BF16 reductions. Native runs compile the **unchanged** evaluation
client with separate diagnostic-only headers:

| Path | Weights | KV/execution | Speculation |
| --- | --- | --- | --- |
| Original receipts | NVFP4+MTP | FP8 graphs | Frozen production settings |
| Production AR control | NVFP4 AR | FP8 graphs | Disabled |
| Native higher precision | Source-weight `exact-ar` | BF16 eager | Disabled |
| Independent reference | Official BF16 conversion | BF16 eager | Disabled |

“Exact” is the native profile name, not a claim of universally BF16 computation.
Native experts retain their packed source formats/arithmetic. The independent
reference dequantizes them. Higher precision also changes KV and graph execution;
it does not isolate each numerical operation or prove the engine bug-free.

## Running

Use a separate external output directory and the same installed SDK as the
original assessment. Do not install Torch into the engine or a service environment.
Set `PYTHONPATH` to the pinned Transformers `src`, `HF_HUB_OFFLINE=1`, and
`PYTHONDONTWRITEBYTECODE=1`. Pass the following arguments to each mode:

```sh
REFERENCE_PYTHON=/external/existing-torch-runtime/bin/python
DIAGNOSTIC=/checkout/eval/diagnostics/arithmetic_reference.py

"$REFERENCE_PYTHON" "$DIAGNOSTIC" prepare \
  --corpus /external/frozen-cohort \
  --assessment /external/original-assessment \
  --model /external/model \
  --reference-source /external/pinned-transformers \
  --sdk /external/installed-sdk \
  --output /external/new-arithmetic-diagnosis
```

Save all commands/environment and execute the same arguments with mode
`reference`, wrapped by `tools/run_cuda_smoke.py` and an explicitly approved idle
`INKLEBERRY_TEST_GPU_UUID`. Then run `source-bf16-ar/client` and
`production-ar/client` sequentially through that guard, supplying model directory
and `prompts.jobs`. Save stdout to each profile's `receipts.jsonl`, stderr separately.
Finally invoke mode `report` with the same arguments. Keep all raw artifacts
external and preserve original hashes. These are correctness diagnostics, not
throughput benchmarks or new held-out scores. GB10 is outside this experiment.

## RTX result — 28 November 2026

| Path | All arithmetic | Previously failed cases recovered |
| --- | ---: | ---: |
| Original production receipts | 1/20 | 0/19 |
| Independent Transformers reference | 1/20 | 0/19 |
| Native source-weight/BF16 eager AR | 1/20 | 0/19 |
| Native production-precision AR | 1/20 | 0/19 |

All four pass the same positive control. Individual incorrect answers differ;
identical task accuracy does not imply identical output distributions. The
arithmetic weakness reproduces in an independent supported implementation with
the original checkpoint. Neither disabling native speculation nor increasing
native precision recovers these failures. This supplies no reason to modify
kernels/defaults, and does not prove complete numerical equivalence or absence
of every engine defect. Thinking remains disabled throughout.

All 60 new diagnostic GPU requests completed. Model/provider hashes still match
the original assessment; reference source remains clean; original score and
reserve remain unchanged. Both RTX GPUs returned to their idle preflight memory
usage. The reference peaked at 52,933,700,608 Torch-allocated bytes. GB10 was not run.

[Machine-readable evidence](../records/arithmetic-diagnostic-2026-11-28.json)
records provenance, receipt hashes and post-run checks. Full raw evidence and
executed source remain external at
`/Users/mark/artalis.io/data/inkleberry-arithmetic-diagnostic-2026-11-28` and
`/data/scratch/inkleberry-arithmetic-diagnostic-2026-11-28` on core.
The first executed collector serialized empty loading-info sets as the literal
string `set()`; its in-memory loading gate and explicit post-run check confirmed
emptiness. That original artifact is preserved. Maintained tooling now writes
those sets as empty JSON arrays, with a regression test; this is a reporting fix,
not a model/scorer change or a rerun.
