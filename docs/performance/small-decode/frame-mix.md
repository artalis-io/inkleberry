# Small decode · vectorize the residual mixture

18 December 2026 on core-1, two RTX PRO 6000 Blackwell Max-Q GPUs.
The [submission trace](width-critical-path.md#where-do-both-gpus-wait-for-the-next-submission)
at 4b6f832 showed 2.377 ms per ordinary held token and 1.367 ms
per speculative held token in the gaps around attention. These are
optimistic budgets for the whole region. A CPU-only baseline
measured 1.918 ms per ordinary frame sweep including both preparation
phases. Even eliminating the entire sweep at 39.05 tok/s would give
about 42.21 tok/s if all of it were exposed.

## Execution

The CPU was combining 4,608 output channels one scalar at a time.
The new experimental host processes 64 channels at once in four
AVX-512 vectors. Each channel still sees the same sequence of depth
weights and separate FP32 multiplies and adds, with contraction off.
The ordered dot products, normalization, checkpoint, CUDA kernels,
expert policies and greedy verifier are unchanged. The local array
holds at most nine FP32 mixture weights. No new heap, device or pinned
memory is required. This is a private core-1 measurement build.

Use the [campaign root](../inkling2-small-results.md#reproduction)
as RAW and the repository checkout as REPO. In a separate scratch
copy of dec18QuadHost for each arm, run

```bash
export ORIGIN='$ORIGIN'
python3 -B "$REPO/docs/performance/small-decode/row-dots.py" --quad-host "$arm" \
  < "$REPO/test/inkling2_small_text.c" > test/inkling2_small_text.c
bash host.sh
sha256sum test/inkling2_small_text.c layerhost.so
```

| arm | Generated source SHA-256 prefix | Host SHA-256 prefix |
|---|---|---|
| control | 121ad25eca5d | 8f1d2281cc34 |
| mix | f69e3acb39b2 | f36d9c6b61bd |

dec18FrameHost/run.sh verified the control rebuild byte-for-byte.
The generator also reproduced both archived source hashes in full.
Its previous two pinned inputs still produce byte-identical sources.

## CPU isolation

dec18FrameMix/run.sh uses the dec18Gain frame sweep, CPU 16 and
12 alternating pairs. Each sample takes the median of 32 sweeps
after eight warm-ups. A sweep covers 48 attention and 48 MLP
preparations. Control, trial and ASan/UBSan trial produced identical
output and history SHA-256 prefix 0f7427f89744. Negative cases passed.

| CPU ms per sweep | Control median | Trial median |
|---|---:|---:|
| Attention input | 1.067 | 0.679 |
| MLP input | 0.851 | 0.550 |
| Combined | 1.918 | 1.229 |

The combined saving ranged from 0.687 to 0.706 ms with 12/12 wins.
At 39.05 tok/s transferring the 0.689 ms median saving in full would
give 40.13 tok/s. Compare matched controls below for the actual gain.

## Full generation

Raw dec18FrameHeld under RAW. Each run.sh uses
`bash tools/benchmark_small_campaign.sh extended` with the guarded
dec18QuadBoth CUDA build a1a96541e042, the original checkpoint at
885d78bfca61, NVFP4x4 prefill and FP32 history. Each process runs
seven 8,192-token inputs with 512 generated tokens, resetting sequence
state without prefix reuse. Exclude the first request. Warm decode
pools 3,066 committed transitions. Warm prefill pools 49,152 inputs.
Latency percentiles cover steps, including rejections. Auto means
the 15/16 suffix verification policy on **one request**. Each step
can commit several tokens. Upload totals cover both GPUs and all six
warm decodes. Energy covers both GPU boards during warm decode.

Read `python3 -B summary.py` from the respective run directory.
Before and after are controls. Live uses the vector mixture.

| Panel | Mode | Build | Decode tok/s | Warm min–max | Prefill tok/s | p50 / p95 / p99 ms | Upload GiB | J/token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Held | plain | before | 39.278 | 37.63–41.71 | 1074.9 | 24.61 / 32.32 / 37.54 | 407.58 | 9.569 |
| Held | plain | live | 40.251 | 38.59–42.49 | 1071.5 | 24.02 / 31.61 / 36.97 | 407.56 | 10.027 |
| Held | plain | after | 39.339 | 37.70–41.48 | 1071.5 | 24.56 / 32.16 / 37.31 | 407.60 | 10.186 |
| Held | auto | before | 59.507 | 55.89–63.66 | 1071.4 | 41.69 / 65.10 / 75.50 | 445.52 | 6.994 |
| Held | auto | live | 60.751 | 57.15–65.10 | 1070.8 | 40.82 / 63.87 / 73.40 | 445.42 | 6.915 |
| Held | auto | after | 59.467 | 55.84–63.63 | 1059.4 | 42.13 / 65.44 / 74.42 | 445.47 | 6.971 |

The held templates improved 2.40% in ordinary decode and 2.12% with
speculation relative to the midpoint of the two pooled control rates.
All six measured requests in each mode beat both controls. p99 fell
in both modes. The fastest speculative prompt reached 65.10 tok/s.
The full panel still needs 1.08 ms less per committed token to reach
65 tok/s. Ordinary decode needs another 2.62 ms to reach 45 tok/s.

All 42 generations matched the respective pinned rotation for token IDs,
prompt and final logit digests, tensor-core pick counts and applicable
draft decisions. No reported swap or warm decode process storage reads.
Peak observed GPU occupancy in memory was 92,156 / 92,724 MiB. Samples
can miss peaks. This is one controlled rotation, without a service soak.

## Repository workloads

Repeat the same procedure with SUITE=corpus in dec18FrameCode.
The warm inputs rotate through repository excerpts. All 42 generations
matched the corresponding control tokens, both logit digests, tensor-core
pick counts and applicable verifier decisions. No reported swap or
warm decode process storage reads. Sampled peaks 92,162 / 92,726 MiB.

| Panel | Mode | Build | Decode tok/s | Warm min–max | Prefill tok/s | p50 / p95 / p99 ms | Upload GiB | J/token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Code | plain | before | 29.004 | 27.54–31.59 | 912.7 | 32.35 / 51.34 / 63.61 | 1364.74 | 11.873 |
| Code | plain | live | 29.537 | 27.93–32.36 | 909.2 | 31.71 / 50.69 / 64.59 | 1364.74 | 11.819 |
| Code | plain | after | 28.936 | 27.43–31.69 | 915.0 | 32.40 / 51.24 / 65.00 | 1364.74 | 11.955 |
| Code | auto | before | 31.912 | 28.39–35.84 | 911.3 | 40.81 / 75.74 / 107.75 | 1508.16 | 10.858 |
| Code | auto | live | 32.401 | 28.84–36.39 | 911.9 | 39.94 / 75.91 / 106.83 | 1508.20 | 10.759 |
| Code | auto | after | 31.933 | 28.43–35.89 | 911.5 | 40.64 / 76.42 / 108.41 | 1508.15 | 10.841 |

All six scalar and six speculative requests beat their respective
controls. Relative gains were 1.96% and 1.50%. The scalar p99 sits
between the controls and scalar prefill fell 0.51% relative to the
midpoint. Speculative p99 decreased and prefill was within 0.1%.
Retain the opt-in mix for further testing. Neither this rotation
nor the held run establishes prefill equivalence across lengths.
The independent 21,800-token prefill record used a different build.

## Interaction with QKV fusion

In dec18FrameBoth/run.sh keep the vector host f36d9c6b61bd fixed.
Repeat the held rotation changing only CUDA a1a96541e042 to
[shared QKV](shared-qkv.md) eeaa4f9cbcc7 in the middle process.

| Panel | Mode | Build | Decode tok/s | Warm min–max | Prefill tok/s | p50 / p95 / p99 ms | Upload GiB | J/token |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Both | plain | before | 39.985 | 38.40–42.25 | 1068.2 | 24.20 / 31.80 / 37.42 | 407.63 | 10.091 |
| Both | plain | live | 40.526 | 38.88–42.56 | 1066.0 | 23.81 / 31.17 / 36.65 | 407.63 | 10.055 |
| Both | plain | after | 40.172 | 38.52–42.60 | 1072.2 | 24.05 / 31.49 / 36.94 | 407.63 | 10.105 |
| Both | auto | before | 60.584 | 57.02–64.95 | 1070.9 | 41.38 / 64.67 / 74.09 | 445.44 | 6.931 |
| Both | auto | live | 60.771 | 57.18–64.98 | 1058.4 | 40.85 / 64.57 / 74.66 | 445.53 | 6.890 |
| Both | auto | after | 60.372 | 56.70–64.65 | 1058.4 | 41.38 / 64.64 / 74.14 | 445.47 | 6.948 |

Relative to the bracketing midpoint the incremental gains were 1.12%
ordinary and 0.48% speculative. Ordinary p99 improved but speculative
p99 increased against both controls. In each mode five of six
individual rates exceeded both controls. All 42 generation checks
passed, with no reported swap or warm decode process storage reads.
Peak observed GPU memory was 92,162 / 92,726 MiB. Both GPUs returned
to idle at 2 / 26 MiB, metrics active, inference service still inactive.

Keep the vector host with the original CUDA build as the comparison
profile for now. Fusion remains optional. The interaction test used
only the template panel and speculative prefill was near the lower
control. At the combined rates the remaining savings needed to reach
45 and 65 tok/s are 2.45 and 1.07 ms per useful token respectively.
