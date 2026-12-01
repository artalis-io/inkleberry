# Observed prefill and sustained decode

`test/phase_benchmark.c` is a measurement-only native consumer. It uses the existing
private synchronized prompt-progress observer; runtime, kernels, sampling defaults
and numerical goldens are unchanged. This does not extend the serving/provider ABI.

Prefill begins at the initial zero-progress observation and ends at full prompt
progress. The final prompt/logits pass is included, as are any setup operations
already queued on the stream. This is a synchronized native phase, not isolated
kernel time. Post-prefill time runs from that boundary through generation/drain
and stream finalization. Decode rate is `(generated_tokens - 1) / decode_seconds`:
the initial token is predicted by the prompt pass. First-token delivery remains
inside post-prefill time. Setup + prefill + post-prefill must equal total time.
Cache restoration, missing/backwards observations and inconsistent boundaries fail.

The frozen `phase-v1` matrix has copy, C generation and prose at natural short,
8K and 32K real prompt lengths. Short copy includes its payload and therefore is
not constrained to 512 input tokens. Prompts are calibrated with the existing
public tokenizer counter; country/customer data and synthetic KV allocation are
not used. Each case has one warmup and five measured repetitions on one loaded
model, with request cache reuse disabled.

Copy requires 64 exact lines. Code requires all 48 specified C11 constant-return
functions; a full grammar/sequence check admits no extra executable code. Prose
has independent length, paragraph, completion and repetition checks; it still
requires manual coherence review. All tasks must reach EOS, have no UTF-8
replacements and generate at least 512 tokens. Outputs target roughly 512–1,024
tokens. A common 1,536-token budget avoids clipping a longer correct response;
actual output counts are always reported, including counts beyond the preferred
window. Short, malformed or truncated outputs cannot qualify as sustained runs.
Copy is explicitly lookup-friendly and must not be presented as general prose
throughput. No EOS suppression or sampling changes are used to force length.

```sh
# Use CUDA_ARCH=121a on GB10; build entirely in an isolated checkout.
make -j2 CUDA_ARCH=120a .build/phase-benchmark .build/context-tokens
python3 tools/benchmark_phases.py \
  --binary .build/phase-benchmark --counter .build/context-tokens \
  --model /external/inkling-2-mini --profile ar \
  --gpu '<reserved GPU UUID>' --source-revision '<exact clean revision>' \
  --output /external/new-phase-ar
```

Supply the independently approved tokenizer/base and, for speculation, MTP hashes
using the existing `INKLEBERRY_*_SHA256` variables. Fixed uses four drafts; adaptive
uses seven drafts, prompt lookup and threshold 0.8. All use FP8 KV, graphs,
65,536-token capacity, temperature zero, top-p 0.95 and seed zero. Repeat profiles
with fresh output directories. `--source-manifest` supports attested archives;
`--cuda-runtime` overrides the existing toolkit library directory when needed.

The runner owns its process tree through the existing CUDA guard/supervisor and
never stops a service itself. Native/model/counter/source identities and generated
prompt files are verified. Raw content, token hashes, phase timestamps, sample
telemetry and failed quality results remain in external receipts. The CLI fails
on invalid observations or quality failure and preserves those receipts. Warmups
are excluded from rates; summaries include median/min/max and sample coefficient
of variation. Resource sampling can miss peaks; GB10 VRAM remains unavailable,
with system headroom reported independently.

Each case has its own qualification flag. Failed cases expose no qualified
`decode_tps`; their raw observed rate remains under `diagnostic_decode_tps` for
investigation. Do not rank profiles using different subsets of passing cases. A
research controller may retain complete, instrument-valid failed runs for matched
comparison, but must keep their failures visible and must not call the matrix
qualified. This does not bypass the runner’s nonzero quality-failure exit.

Resource sampling treats a missing terminal `/proc` RSS field as an omitted final
sample only after all 54 native rows and a verified zero process exit within five
seconds. Other telemetry failures fail measurement; missing values are never zero.
