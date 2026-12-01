# RTX frozen long-output failures: HF reference — 1 December 2026

The findings are mixed: the independent HF reference reproduces the short-code refusal, the malformed 32K code and the unwanted short-prose refusal preamble. At 8K, however, HF produces working C and sufficiently detailed prose where all three native RTX profiles fail the frozen criteria. Do not classify all failures as model-only or assume that a precision difference proves a native bug. No kernels, runtime defaults or numerical goldens were changed.

## Results

Nine frozen phase-v1 cases, two fresh-cache reference repetitions each: **18 HF generations**. Existing RTX AR/fixed/adaptive receipts from the [native phase experiment](sustained-phases-2026-12-01.md) supply six native repetitions per case, not new runs. Inputs, tokenizer and model hashes are checked; every HF/native input token sequence matches. All reference repetitions are deterministic.

| Frozen case | Native AR | Native fixed | Native adaptive | HF BF16 | HF tokens / run |
|---|---|---|---|---|---:|
| C / short | Fail | Fail | Fail | Fail | 148 |
| C / 8K | Fail | Fail | Fail | Pass | 625 |
| C / 32K | Fail | Fail | Fail | Fail | 769 |
| Prose / short | Fail | Fail | Fail | Fail | 721 |
| Prose / 8K | Fail | Fail | Fail | Pass | 757 |
| Prose / 32K | Pass | Pass | Pass | Pass | 692 |
| Copy / short | Pass | Pass | Pass | Pass | 897 |
| Copy / 8K | Pass | Pass | Pass | Pass | 897 |
| Copy / 32K | Pass | Pass | Pass | Pass | 897 |

After automatic checks and manual prose review, HF qualifies **6/9** cases; each native profile qualifies **4/9**. The full matrix remains unqualified. The short-prose mechanical checks pass, but its unwanted preamble fails manual instruction-following review in both engines.

## What the failures establish

- **Short C:** both HF repetitions refuse/abbreviate the requested 48 functions. Native also refuses; wording and token counts differ. This is a shared failure category, not token-identical generation.
- **8K C:** both HF outputs contain all 48 functions, compile as C11, and pass all 48 numeric return checks. Native outputs have invalid labels such as `f00:`. This is a reproducible reference/native discrepancy.
- **32K C:** HF produces the same invalid labels as native. Its complete 769-token output hash matches AR, fixed and adaptive. This particular malformed answer is reproduced exactly, rather than merely resembling a native failure.
- **Short prose:** both engines add an unjustified privacy/refusal preamble. The remainder is coherent, but that does not satisfy the no-commentary instruction.
- **8K prose:** HF meets the frozen word, paragraph, repetition and completion checks; manual inspection finds a coherent description with no preamble. Native answers are coherent but below the unchanged minimum word count.
- **32K prose:** both pass this narrow semantic check, with different generated text. No token-equivalence claim is made.

## Controls and method

All three exact-copy controls pass: each complete 897-token output hash matches all three native profiles, and all 64 frozen lines are reproduced without commentary. They are task controls, not evidence of general reasoning quality. Complete token-hash comparisons for each native profile and both reference runs are recorded in the [JSON evidence](phase-hf-reference-2026-12-01.json).

The C qualification counter now has `--ids` for qualification. The official HF history template at reasoning effort `none`, plus the same explicit `<|message_model|><|content_text|>` continuation, produces exactly those IDs for every case. They are fed directly to the reference, so implicit generation-template defaults cannot account for this experiment’s discrepancies.

Transformers b62646bbda836d467060b7e3d64028202079b77d (`5.25.0.dev0`), PyTorch `2.13.0+cu130`, original checkpoint bytes and the official conversion mapping. BF16 model representation/KV, eager attention/experts, greedy argmax, no speculation, 1536-token maximum, natural EOS, reviewed 2048-token chunked prefill. The unrelated ModelOpt envelope is removed only from the in-memory config. Checkpoint loading has no missing, unexpected or mismatched keys; all source/model/counter identities are verified before/after. No dependencies are installed or upgraded, no remote code/downloaded kernels are enabled, and loading stays offline.

**Not arithmetic-matched:** native uses NVFP4 execution, FP8 KV and graphs. The BF16 reference also differs in activation arithmetic and execution path. Therefore HF success at 8K narrows the investigation but cannot by itself prove a defect in native quantization, KV handling, graphs or any individual kernel. This is not a speed comparison; retained times are diagnostic only. The official [HF model documentation](https://huggingface.co/docs/transformers/model_doc/inkling2_loop) describes the checkpoint’s dequantizing reference path.

Generated C is compiled/executed only after passing the restricted constant-return-function grammar. Invalid code/refusals are rejected before execution. An independent C11 compiler and numeric harness validate accepted output. No arbitrary model-generated commands execute. EOS, UTF-8, repetition, length and completeness retain the frozen validators; no failing prompt or threshold was rewritten to obtain a pass. Manual prose judgments remain separate from mechanical checks.

## Reproduction and retained evidence

Use the [reference collector guide](../phase-hf-reference.md). Collected Inkleberry tool/source revision: `78c4a6f56717e7bbdf6ae9c9b4a850fc340d03a8`. Final tooling additionally records/checks the native/reference GPU UUID; the actual run’s launch command, native manifests and final device snapshot independently verify the same approved RTX UUID.

Full inputs, outputs, top-ten values at every reference step, first-step FP32 logits, compiler artifacts, source archives and manifests remain outside Git at `/data/scratch/ifn-phase-hf-reference-20261201` on core and `data/ifn-phase-hf-reference-20261201` on the controller. The committed summary contains hashes and aggregate judgments, not model payloads or bulk captures. The reference report completed all input/source verification; final process/device release is checked independently.

RTX only. The selected GPU was idle before collection; no inference service was stopped, no global environment or driver was changed, and no Spark was accessed for this experiment. Peak reference PyTorch allocation was 73.07 GiB. Resource/timing differences from native must be read with the precision caveat above.

Host/install/ABI, counter integration, restricted-code compiler/execution regressions, lint, sanitizers and modular/amalgamated fuzz smoke pass. CI status is reported in the PR. No new native numerical golden or cross-device qualification is claimed.

## Next bounded investigation

Keep the kernels and defaults unchanged. Run the exact 8K cases through native precision controls: NVFP4 with BF16 KV, then source-expanded weights with BF16 KV, preserving input IDs and greedy settings. If a discrepancy remains, compare aligned first-divergent-token logits and top-token margins. This separates KV/precision sensitivity from an implementation defect before considering any numerical change.
