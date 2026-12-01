# RTX frozen-state output-head cross replay — 2026-12-01

The output head alone does not explain the material first-token discrepancy in
our 8K C-generation case. On identical frozen normalized states, all three head
representations choose `f` for NVFP4 upstream states and `int` for exact-profile
upstream states. This localizes that choice upstream of the output projection; it
does not identify a defective kernel, quantizer or layer, and does not qualify
unmeasured prompts or other devices.

## Controlled result

The margin below is `logit(int) - logit(f)` after the existing output softcap.
Positive means `int` wins; negative means `f` wins. These are the top two tokens
in every row. The corresponding HF reference margin is +1.081291.

| Frozen upstream / KV | NVFP4 head | FP8 head | BF16 head | All heads select |
| --- | ---: | ---: | ---: | --- |
| NVFP4 / FP8 | −2.240856 | −2.111204 | −2.108837 | `f` |
| NVFP4 / BF16 | −0.585421 | −0.482563 | −0.472076 | `f` |
| exact / BF16 | +4.143934 | +4.324369 | +4.319361 | `int` |
| exact / FP8 | +2.235371 | +2.399040 | +2.390055 | `int` |

Head precision changes margins, but does not flip the decision even reciprocally:
the NVFP4 head still selects `int` on exact-profile states, and the BF16 head still
selects `f` on NVFP4 states. Changing KV precision affects the upstream state and
margin; it also does not resolve the NVFP4 choice. Do not equate exact-profile
states with HF: native `exact` retains mixed NVFP4/MXFP8 experts. HF uses its
original checkpoint expanded to BF16 and different arithmetic.

## Execution and integrity

- Measurement source: `fef8952` (full SHA in the JSON receipt), based on merged
  PR #40 (`7be9872`). Runtime, kernels, defaults and goldens are unchanged.
- `core-1`, RTX PRO 6000 Blackwell Max-Q GPU0, native sm_120a; CUDA 13.5.37,
  GCC 13.3.0, driver 620.70.10. No settings or services changed; no Spark accessed.
- Same audited checkpoint and tokenizer, verified before and after. Exact hashes,
  executable identity, source manifest association, prompt and artifact hashes
  are in the [machine-readable receipt](rtx-head-cross-replay-2026-12-01.json).
- Same 8,197 input token IDs as the earlier 8K C comparison. Graphs on, MTP off,
  greedy, context capacity 65,536, one output token per capture request. Captured
  final batch width is five and actual device batch position is 8,192.
- Four upstream states × two fresh-cache requests = **8 one-token generations**.
  Every pair has identical selected token, position, complete normalized batch and
  full own-head logits. First tokens agree with prior full-generation results.
- Both NVFP4 captures reproduce the prior PR #40 normalized batches and full
  logits byte-for-byte, despite the independent capture/replay allocation.
- Three heads × four states × two projections = **24 projections**. Each pair is
  byte-identical across the entire vocabulary, not merely its selected token.
- All four own-head projections reproduce captured full logits byte-for-byte.
  Frozen input hashes remain unchanged through replay.
- Seven guarded native subprocesses completed with exit zero. The controller
  completed successfully. GPU0 returned to 2 MiB; GPU1 stayed at 26 MiB and no
  compute processes remained. No throughput benchmark or hybrid generation ran.

Raw captures, logs, source archive/manifest and controller are retained outside
Git at `/data/scratch/ifn-rtx-head-cross-replay-20261201` on core-1. The controller,
source, logs and summary receipts are also retained locally under
`/Users/mark/artalis.io/data/ifn-rtx-head-cross-replay-20261201`.
See the [reproduction guide](../head-cross-replay.md). Unit-temperature softmax
TV/KL values in the receipt describe vectors, not sampling or quality thresholds.

## Interpretation and next diagnostic

The first material code divergence originates in the upstream normalized state,
not solely its head representation. The next narrow investigation is an aligned
layer-boundary comparison within this prompt, using the existing execution paths
and fixed teacher-forced inputs. Locate where NVFP4 and exact-profile states
separate before proposing any numerical change. This result is one prompt and
one output boundary; it cannot establish that the head is irrelevant elsewhere.
