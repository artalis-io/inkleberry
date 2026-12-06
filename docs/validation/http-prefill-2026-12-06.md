# Bounded HTTP prefill — RTX qualification, 6 December 2026

The existing HTTP worker can opt into provider ID7 with
`INKLEBERRY_SERVE_PREFILL_SLICES=1`. Throughput policy and refill are required.
Each synchronized boundary offers ready decode, then at most one round-robin
pending prompt slice. The caller loop retains FIFO admission. No kernels, model,
quantization, provider arithmetic or Keel implementation changed.

## Controlled result

Same binaries, model and idle RTX PRO 6000 GPU; ID6 control → ID7 candidate → ID6
control. Five measured repetitions per prompt length, one excluded warm-up, and
interleaved solo controls. Prompt lengths are measured by the real public tokenizer.

The table is the median of each trial's **maximum visible SSE content-frame gap**
during admission, in milliseconds. It is not exact per-token inter-token latency.

| Incoming prompt tokens | Control before | Bounded slices | Control after |
| ---: | ---: | ---: | ---: |
| 128 | 45.37 | 34.28 | 44.49 |
| 2,048 | 201.47 | 190.38 | 201.90 |
| 8,192 | 766.86 | 200.52 | 767.30 |
| 16,384 | 1,553.18 | 211.93 | 1,553.49 |

At 16K the interruption is approximately **7.33× shorter**, against both controls.
Newcomer TTFT trades off against peer fairness:

| Incoming prompt tokens | Control before TTFT | Bounded TTFT | Control after TTFT |
| ---: | ---: | ---: | ---: |
| 128 | 43.08 | 51.15 | 43.11 |
| 2,048 | 199.03 | 207.52 | 199.51 |
| 8,192 | 764.31 | 786.17 | 765.99 |
| 16,384 | 1,550.58 | 1,590.19 | 1,551.17 |

This is a fairness improvement within opt-in throughput/refill, not a blanket
latency/throughput promotion. Small newcomer TTFT rises about 8 ms; 16K rises about
40 ms. Slices now default on when refill is enabled, with explicit `=0` override;
the default latency/singleton mode stays unchanged. Timing runs selected both
modes explicitly, so the subsequent default-selection change does not alter the
measured execution paths.
The solo MMA anchor median duration was 11.9091 / 11.9092 / 11.9076 seconds;
its median steady visible frame interval was 4.5370 / 4.5364 / 4.5370 ms.
The released legacy singleton/speculative profile was not separately benchmarked;
its implementation and default selection remain unchanged.

## Correctness, cancellation and resources

All three timing campaigns passed complete task-output, exact usage, clean-shutdown
and warmed-resource gates. Offline comparison matched **60/60 canonical streams**
across all three campaigns: assembled content, finish reason and exact usage,
excluding dynamic request identity. Each campaign retired 90 jobs, accounted for
91 terminal observations (including one expected rejected request), and exercised
five active disconnects with intact peer output. The candidate recorded 342 ID7
slice calls across both physical slots, proving the selected mode executed.

A separate real HTTP run disconnected five 16,384-token requests after exactly
one completed slice each. The public <=2048-token operation bound proves prompt
work was still incomplete at injection. All five terminal records have zero
output tokens; peer output/usage matched its standalone baseline. That run also
passed the existing pair/refill/disconnect checks, retiring 41 jobs with 42
terminal observations. The same measured server/provider binaries were reused;
all runtime sources were checked identical before this harness-only extension.

Warm idle residency after every prompt geometry was exercised:

| Run | Host RSS range, MiB | Device residency, MiB | Descriptors | Threads |
| --- | ---: | ---: | ---: | ---: |
| Control before | 569.89–570.02 | 16,664 | 45 | 8 |
| Bounded slices | 570.35–570.48 | 16,664 | 45 | 8 |
| Control after | 570.39–570.52 | 16,664 | 45 | 8 |

These are warmed idle observations, not peak memory or an endurance leak bound.
The existing +256 MiB RSS / +64 MiB VRAM gates were retained after every trial.

## Executed implementation checks

- Six resolved server policy/refill/slice combinations cover defaults and explicit
  overrides; configuration suites pass Linux ASan/UBSan and TSan (10 tests each).
- Host `check`, installed C/C++ and install contracts; real socket suites in both
  synchronous and sliced modes, including disconnects and independent responses.
- Barrier-controlled pending cancellation, shutdown, admission/close failures,
  stale HTTP-slot reuse and malformed/missing ID7 negotiation. The provider double
  asserts decode opportunity between slices and alternating pending lanes.
- Linux lifecycle/HTTP ASan/UBSan and TSan, final explicit 0/1 environment tests
  under both sanitizers, modular/amalgamated fuzz smoke (3,000 runs per target).
- clang-format 18 lint, source/reference-free audits and extracted release archives.
- `ServingPrefill.tla`: 66,444 bounded states; skipped-decode and wrong-lane mutants
  are detected, with a two-pending-prompt witness. Existing ServingRefill handoff
  proofs were rerun in their original scope. This is a TLC policy refinement, not
  a proof of wall-clock fairness, GPU arithmetic or arbitrary C execution.

Two failed setup attempts are preserved and excluded: explicit `=0` initially
hit a positive-number option parser (fixed with regression tests); a later
invocation omitted required artifact hashes (invocation corrected).

## Reproduction and provenance

Timing runtime source: `d09ff4607e71d3304361d253c23725279f9eb061`.
The additional pending-cancellation harness is at
`52aea70` with identical runtime source/binary hashes. Model, source-manifest,
server/provider/counter hashes and distributions are in the
[machine-readable report](http-prefill-2026-12-06.json).

Hardware: GPU0 RTX PRO 6000 Blackwell Max-Q on `core`, sm_120a, CUDA 13.5.37,
driver 620.70.10, stock 300 W. NVFP4 weights, FP8 KV, greedy grouped-mma-v1 AR,
physical B2, reserved context 32,768. No other GPU workload ran during measurement.

Exact timing command shape at the recorded revision:

```sh
export INKLEBERRY_TOKENIZER_SHA256=7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
export INKLEBERRY_WEIGHTS_SHA256=65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1
python3 tools/qualify_cohort_http.py \
  --server .build/inkleberry-serve --provider libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model "$MODEL" --gpu "$GPU" \
  --source-revision "$REVISION" --source-manifest "$SOURCE_MANIFEST" \
  --output "$NEW_OUTPUT" --refill --prefill-fairness --repetitions 5
# Candidate: same command plus --prefill-slices; then repeat the control.
```

The later dedicated cancellation run used `--refill --prefill-slices --repetitions 5`
without `--prefill-fairness`. The guard verifies an approved idle GPU. API keys are
created privately by the harness and removed afterward; none are checked in.
Raw captures/logs remain under the external directory recorded in the JSON.
vLLM was paused and resumed only with hsctl. Restoration was verified with HTTP
200, active service and zero restarts; receipts are retained externally and
summarized in the JSON report. No GB10/Ampere or extended HTTP endurance rerun was performed.
