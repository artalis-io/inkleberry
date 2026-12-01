# RTX sparse aligned layer traces — 2026-12-01

The first observed weight-profile difference is the first Q/R/G/S projection at
visit 0, with identical embeddings and identical projection inputs. Actual
expert sets first change at visit 1. KV-only comparisons remain identical until
visit 5's attention output projection at the sampled positions. This narrows the
next operator-level diagnostic; it does not demonstrate a kernel or packing bug.

## Findings

Both weight comparisons use NVFP4 on the left and native `exact` on the right;
KV comparisons use FP8 on the left and BF16 on the right. Relative L2 uses the
right vector as reference and is a descriptive distance, not an error tolerance.

| Controlled comparison | First observed difference | Relative L2 there | First changed expert set | Changed sets / sampled selections | Final selected-row norm relative L2 |
| --- | --- | ---: | --- | ---: | ---: |
| weights, FP8 KV fixed | position 0, visit 0, Q/R/G/S | 4.9313% | position 0, visit 1 | 210 / 288 | 41.8695% |
| weights, BF16 KV fixed | position 0, visit 0, Q/R/G/S | 4.9313% | position 0, visit 1 | 222 / 288 | 44.9260% |
| KV, NVFP4 fixed | position 0, visit 5, attention output projection | 1.8491% | position 0, visit 5 | 149 / 288 | 23.0043% |
| KV, exact fixed | position 0, visit 5, attention output projection | 1.7381% | position 2047, visit 6 | 143 / 288 | 26.6138% |

All six sampled embeddings are byte-identical across profiles. At visit 0, all
six sampled attention-input vectors also match across weight profiles. The first
projection's position-0 difference has RMS 0.0854173, maximum absolute difference
0.466372 and cosine 0.998783. This initial difference precedes routing changes,
controllers and repeated loop visits. It is not a consequence of divergent
output tokens: the entire input prompt is identical, and only one output token
is generated.

The first changed expert set in both weight comparisons shares seven of eight
experts: NVFP4 includes expert 19, while exact includes expert 74. Reordered sets
are counted separately from changed sets. Later sampled selections can differ
more substantially; these counts describe accumulated profile differences, not
faults or demonstrated task-quality losses. Both exact/KV profiles still matched
the complete 625-token HF code sequence in the prior precision controls, despite
these internal KV-related differences. Router-weight metrics compare slot
order; expert ID set overlap is reported independently.

As in [head replay](rtx-head-cross-replay-2026-12-01.md), NVFP4 profiles select `f`
and exact profiles select `int`. `exact` retains mixed NVFP4/MXFP8 experts; these
are not all-BF16/HF-equivalent models. Weight precision and execution paths both
change between profiles. The current experiment cannot attribute their difference
to one of those factors.

## Execution and controls

- Measurement source: `e9f0ced` (full SHA and artifact hashes in the
  [JSON receipt](rtx-layer-traces-2026-12-01.json)). It adds only diagnostic/build
  tooling atop #41. No runtime, kernel, default or golden file changed.
- `core-1`, approved RTX PRO 6000 Blackwell Max-Q GPU0, native sm_120a build with
  `/usr/local/cuda/bin/nvcc` 13.5.37; installed GCC 13.3.0 and driver 620.70.10.
  No services, settings or Sparks were touched.
- Same audited original checkpoint, tokenizer and exact 8,197 prompt IDs as the
  prior head experiment, verified before and after. Context capacity 65,536,
  MTP off, greedy, eager execution for synchronous observation.
- Four profiles × three fresh-cache runs = **12 one-token generations**: one
  unobserved, then two observed. Every final normalized batch, position and
  selected token matches its unobserved control and prior graph-enabled capture.
  This controls observer and graph/eager effects at the measured boundary.
- Captured positions: 0, 2047, 4095, 6143, 8191 and 8196. Each observed run contains
  **2,076 tensor records**; all eight trace indexes and payloads reconcile.
  Both repetitions per profile are byte-identical across every captured tensor.
- Expert IDs come from live routing buffers through the existing router-weight
  hook, not an inferred top-k. All have eight distinct IDs in range.
- Four native subprocesses exited zero. The campaign completed in 42.63 seconds
  including loading, hashing and analysis; this is not an inference benchmark.
  GPU0 returned to 2 MiB, GPU1 remained at 26 MiB, and no compute processes remained.

Raw source archive/manifest, traces, complete comparison rows, logs and controller
are retained outside Git at `/data/scratch/ifn-rtx-layer-trace-20261201` on core-1.
Source, controller, complete report and logs are also retained locally at
`/Users/mark/artalis.io/data/ifn-rtx-layer-trace-20261201`. The checked-in receipt
contains summaries and representative final-token visits; it does not duplicate
bulk raw tensors. See the [reproduction guide](../layer-traces.md).

## Next diagnostic and limits

Replay the first Q/R/G/S projection with identical captured inputs and separately
account for prepared weight representations and arithmetic. Use a trustworthy
reference over the actual prepared operands before changing any kernel or golden.
That can separate expected quantization displacement from an implementation
mismatch; the present trace alone cannot do so.

Only six positions are sampled. Prefill has no standalone MoE-output hook, and
this campaign does not add one. Results do not qualify other prompts, devices,
long continuations, task quality or a numerical tolerance.
