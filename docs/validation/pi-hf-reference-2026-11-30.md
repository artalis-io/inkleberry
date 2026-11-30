# Failed Pi read decision: HF Transformers comparison

On 30 November 2026, the independent HF Transformers reference reproduced the
same next-turn read decision as Inkleberry for the frozen failing recovery history.
Two fresh-cache reference repetitions produced the same 51 generated token IDs,
ending normally, and both requested:

```json
{"name":"bash","args":{"command":"cat src/math.js"}}
```

The reference's thinking text was “The verify script doesn't exist; use npm test.
Fix multiply.” Inkleberry's recorded HTTP replays also generated 51 tokens and
requested that same command on warm and fresh processes. Native raw token IDs
were not captured by those HTTP replays, so this does not assert cross-engine
bit-identical output tokens or logits.

This supports a model tendency at this particular repeated-read boundary rather
than an Inkleberry-only failure. It does not prove universal numerical equivalence,
exclude other backend defects, or establish a passing complete agent task. No
reference-generated command was executed. Keep the existing read-loop guard.

## Method

- Source: existing clean Transformers checkout pinned to
  `b62646bbda836d467060b7e3d64028202079b77d`.
- Existing isolated Python dependency environment, PyTorch `2.13.0+cu130`;
  no packages installed or modified. All checkpoint loading was offline/local-only,
  with remote code and optional downloaded kernels disabled.
- Same original checkpoint bytes, expanded to BF16 using the official converter;
  BF16 KV, eager attention and experts. The original ModelOpt envelope was removed
  from the in-memory loading configuration to avoid activating an unrelated
  requantizer. No checkpoint files were changed. All missing/unexpected/mismatched
  checkpoint key lists were empty.
- **Not quantization-matched** to Inkleberry's native NVFP4 arithmetic and FP8 KV.
  BF16 is an independent reference here, not an equivalent performance comparison.
- Exact 2,386 prompt token IDs produced by the C serving adapter for
  `recovery-captured-2048.request.json`; that input was already included in PR #27's
  checkpoint-template token audit. Feeding IDs directly avoids tokenizer/template
  drift between engines.
- Greedy argmax, no speculation, maximum 256 output tokens. Both completed at 51,
  so this bound did not truncate the observed turn. Each repetition starts with a
  fresh cache on one loaded model. The approved idle RTX PRO 6000 GPU guard was used.

First repetition took 24.63 seconds; second 8.12 seconds. Peak PyTorch allocation
was about 55.1 GB. These are diagnostic timings, not a serving-speed benchmark.
The reference process exited 0 and GPU allocation returned to 2 MiB. No service,
kernel, golden, sampler or production resource was modified.

The executed collector, input IDs, full first-step logits and top-ten values per
step are retained in `/data/scratch/ifn-pi-hf-reference-20261130` on core; metadata,
collector and JSON captures are also under the same basename in the external
local data directory. The [receipt](pi-hf-reference-2026-11-30.json) records source,
input, collector and result hashes, full generated IDs and the precision limitation.

The official [HF model documentation](https://huggingface.co/docs/transformers/model_doc/inkling2_loop)
describes support for this architecture. A native-versus-reference logit comparison
would be a separate experiment; these measurements compare the observed decision.
