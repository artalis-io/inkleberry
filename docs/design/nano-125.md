# Nano-125 ordinary decode audit

30 December 2026. **Prioritize the two independent pre-mixer reads.**
On the frozen schedule, overlapping those reads perfectly would save
446 µs/step. The separate routed and mixer branches have a larger but
less certain opportunity. Neither saving has been measured in a new decoder.

**Physical DRAM bytes remain unavailable.** The guarded lab probe returned
`ERR_NVGPUCTRPERM`. The timing, matrix census and counter capture range below
are verified independently of that permission. No driver or service changes.

## Fixed comparison

Use [the signed d8b375c packed-output diagnostic](nano-port.md#packed-gdp-output-results-on-sm120a)
and its pinned checkpoint. Single RTX PRO 6000 Blackwell Max-Q, 300 W,
SM120a, driver 620.70.10, CUDA 13.5.37, GCC 13.3.0. Batch one, original
ten routed experts, FP32 GDP state, BF16 rounding and original MX formats.
No graph replay, draft model, extra lossy compression or reduced expert count.
Preserve the [independent numerical gate](nano-precision.md).
The vector fifth prediction 1682 still differs from ordered 3980 and mixed 1050.

Unprofiled median 102.8669 tok/s gives 9.72130 ms/token. Reaching
125 requires saving 1.72130 ms. The diagnostic field request has 35 input
tokens and 31 outputs including EOS. Exclude cold load, prefill and first
output from each of six warm requests. The instrumented run measured
102.545 tok/s. Its 180 inter-selection intervals average 9.752224 ms.
Use the latter for the budget and for all overlap calculations below.
The two samples have different instrumentation and summary statistics.

## Complete non-overlapping device timeline

For the private Nsight Systems export, run
`python3 -B test/nano_decode_budget.py warm` at ca137a1 or later.
The directory contains profile.sqlite and ordinary.jsonl. The existing
timeline reader validates the field digest and schedule for every step.
It partitions the interval between consecutive selected-ID copy completions
into device work and gaps split at the associated host API entry and return.
The 1.995525 ms sum of kernel launch API durations overlaps this work
and cannot be added to it. A gap after API return does not prove its cause.
The aggregate result.json SHA256 is
`f0069f14e3c0335cc2c2a44c80c11c5a3fd01ace0ddfaa179089a5fa0e1c8bed`.
Passing that JSON instead of the directory reproduces the table only.

| Activity | Calls/step | Mean ms/step |
| --- | ---: | ---: |
| GDP inputs | 32 | 1.797332 |
| GDP outputs | 32 | 0.199744 |
| GDP convolution and update | 64 | 0.549280 |
| Residual reads and RMS | 101 | 1.650617 |
| Residual writes and broadcast | 73 | 0.368979 |
| Other RMS and normalization | 44 | 0.369247 |
| Vocabulary | 32 | 0.826013 |
| MXFP8 projections | 104 | 1.267802 |
| FP8 activation and rounding | 144 | 0.169716 |
| MXFP4 expert projections | 56 | 0.780543 |
| Top-k and expert combination | 56 | 0.289257 |
| Other BF16 projections | 100 | 0.451367 |
| Sparse attention and index | 40 | 0.402948 |
| Square activations | 60 | 0.080022 |
| Finite checks | 41 | 0.070546 |
| Greedy selection | 2 | 0.004642 |
| Copies and fills | 140 | 0.100717 |
| Gap before API | 0 | 0.005680 |
| Gap during API | 0 | 0.013099 |
| Gap after API | 0 | 0.354672 |
| **Total before rounding** | **1121** | **9.752224** |

There are 981 kernels, 130 transfers and ten fills. The earlier 1326
count predates 104 fused MXFP8 stores and 101 combined residual reads.
The 130 transfers include 128 D2D copies (1,593,344 bytes) and two 4-byte
D2H reads. Together the gaps cost 373.45 µs. Eliminating all of them at
fixed kernel durations would yield only 106.6 tok/s. Defer graph replay.

## Matrix traffic and conditional ceilings

A fresh CPU scan of the pinned four shards counted groups of 256 BF16
words. Any exponent outside [108,124) requires a raw group. Count four
index bytes plus 384 bytes per group and 128 extra per exception.
Exclude spare capacity. Count each activated matrix once per step,
including one byte per group of 32 for MX scales. The original BF16
and F32 checkpoint containers for scaled projections are converted
before decoding. See `scaled_step.h`, `route_step.h`, `gdp_weights.h`
and `forward.h` under src/engine/nemochonk.

| Matrix family | Logical bytes/step |
| --- | ---: |
| GDP input, 7,114,752 groups, 181,596 raw | 2,783,768,064 |
| GDP output, 589,824 groups, 19,923 raw | 231,401,856 |
| Vocabulary, 3,145,728 groups, 103,301 raw | 1,233,764,992 |
| Dense and shared MXFP8 | 1,038,090,240 |
| Attention including scaled index query | 233,570,304 |
| MXFP4 W1 and W2, 28 blocks × 10 experts | 935,854,080 |
| Gate and both latent BF16 projections | 352,321,536 |
| Indexer BF16 key and weights | 6,488,064 |
| **Total** | **6,815,259,136** |

The earlier GDP input estimate of 2,794,078,208 bytes is superseded
for logical payload accounting. The measured exception count gives
2,783,768,064. The kernel reads about 1,549 logical GB/s at 1.797332 ms.
Cache hits, duplicate transactions, metadata, temporary activations,
KV and state transfers can change physical traffic in either direction.
For example one read and write of the 32 FP32 GDP history/state pairs
alone represents 63,307,776 additional logical bytes. API copy counts
and nominal matrix bandwidth cannot substitute for DRAM counters.

Use decimal GB and the nominal 1,792 GB/s assumption. For measured
read plus write bytes D per step, bandwidth-only rate = 1,792e9 ×
efficiency / D. The 80% traffic budgets at 125, 150, 185 and 225 tok/s
are 11.469, 9.557, 7.749 and 6.372 GB/step respectively.

* Streaming only the listed matrices once would take 3.803158 ms at
  peak (262.94 tok/s) or 4.753948 ms at 80% (210.35 tok/s).
  Neither is an achieved rate or a measured physical roofline.
* The six projection groups consume 5.322801 ms. Keeping the remaining
  4.429423 ms serial and unchanged, even replacing projection time by
  the ideal streaming time gives **121.47 tok/s at peak** and **108.89
  at 80%**. This conditional model assumes no cache reuse across steps.
  It explains why projection-only improvements are a poor path to 125.
* Achieving 125 under that 80% model requires at least 1.18337 ms of
  other work removed or overlapped. Recompute with measured bytes before
  drawing conclusions about representational limits at 150 or above.

## Ranked experiments

The bounds use fixed kernel durations, zero added overhead and no
resource contention. They are opportunities, not additive forecasts.

1. **Pair pre-mixer reads in one two-block grid.** In
   `src/engine/nemochonk/forward.c`, the attention input and the
   shortcut in 28 blocks read the same unchanged rows. The feed input
   alone requires the post-mixer rows. Bind the existing input and
   shortcut destinations, each with its own immutable gain and logits.
   Reuse ordered RMS per block through the checked residual adapter.
   Keep the same stream. A successful schedule would remove 28 launches.
   Summing the shorter read per pair yields 446.48 µs mean across 180
   steps (442.02–454.05). Target 300 µs. Check both outputs before
   routing and verify no stale shortcut survives cancellation or reset.
2. **Overlap routed work with the mixer.** After those reads,
   `ifn_nano_device_shortcut` can consume pre-mixer input independently
   of recurrent or sparse attention. For each pair, bound the saving
   by the shorter kernel span between the attention and shortcut reads
   and between the shortcut and feed reads, excluding all three reads.
   The sum averages 1.64735 ms/step excluding transfers and waits.
   Recovering 20–30% would save 329–494 µs. Inspect hazards in shared
   scratch, invalid flags, history, callbacks and cancellation. Require
   an explicit completion join before consuming routed output or reusing
   storage, including every error exit. Reuse existing backend stream and
   event ownership. Review any missing interface separately. A concurrent
   trial needs interval-union accounting since the current analyzer
   deliberately rejects overlapping streams.
3. **Redesign exact ordered RMS.** The combined mixture and RMS costs
   1.65062 ms. A 20–30% cut represents 330–495 µs before pairing.
   Measure exponent-boundary replays on captured inputs and evaluate
   shorter replay spans with verified parity translations. Preserve the
   serial FP32 sum, sigmoid order, BF16 boundaries and exceptional cases.
   Rebaseline after pairing. Do not equate parallel approximate sums to
   the existing arithmetic.
4. **Combine residual writes and following reads.** All 72 writes
   together cost 367.62 µs. Saving 300 µs would require eliminating
   82% of that cost absent other effects. Preserve stream writes needed
   by subsequent branches, finite checks, all round points and the
   tracing path. This is lower priority given its tight ceiling.

Require signed builds, surrounding controls, exact three-trace comparison
across 36 positions, field digest, transfer and allocation accounting,
executor failure tests, 4096/8064 retrieval through EOS and fresh
profiling. Hold ordinary decode, checkpoint and numerical contract fixed.
Reject gains that damage prefill, lifecycle guarantees or output quality.

## Comparison with spark.cu

Static comparison at [8f84f48](https://github.com/andginja/spark.cu/tree/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src).
These are dispatch options in upstream source. No matched upstream timings
or new source reuse are claimed. See [provenance](nano-port.md#m0-provenance-and-controls).

| Upstream source | Difference from the measured Nano path | Disposition |
| --- | --- | --- |
| model.cu 8928–8946, 8984–9025 and kernels_misc.cuh 1887–1958 | Combined write, read and dual read. Nano combines only mixture and RMS. | Adapt the dependency schedule independently. Retain the checked arithmetic. |
| model.cu 9219–9232 and 9286–9304 | Optional event fork/join at small T with taps off. Routes can overlap DSA or GDP and shared feed. Nano serializes on one stream. | Test paired reads first, then measure real contention. No server or scheduler reuse. |
| kernels_misc.cuh 1694–1810 | Example fused path uses FMA, shuffle reduction and reciprocal square root. | Not equivalent to serial ordered RMS. Reject as an exact substitute. |
| model.cu 6456–6512, 6610–6660, 6696–6706 | Fused projections, alternative carry precision and gated output fusion. Nano joins inputs and retains FP32 state and packed BF16 outputs. | Separate exact fusion from conversion or state compression. |
| model.cu 7994–8040, 8218–8291 | Router and latent fusion, alternative W1 and sparse W2. Nano uses grouped four-row MXFP4 and ten experts. | Consider shared activation access only. Defer approximate pruning, weight conversions and reduced routing. |
| model.cu 10673–10680, 11121–11177 | Last-row LM head and greedy path. Nano tiles packed vocabulary then reduces IDs. | The selector costs under 5 µs. Do not equate EAGLE throughput to this baseline. |

## Packing admission invariant

The layer-70 failure is a sizing defect in the experimental diagnostic.
The pinned maximum fix is still a static reservation. It does **not**
implement per-matrix dynamic sizing. For future packed storage, count
exceptions from validated immutable checkpoint spans before allocating
device storage. Use the same group boundaries as the packer. Validate
each count against the number of groups and use checked arithmetic for
index bytes, payload words, alignment and cumulative offsets. Reject
unrepresentable offsets before upload. Preserve GPU capacity checks,
post-pack verification and explicit failure. Never silently change format.

The independent rescan found maxima of 6,694 raw groups for GDP inputs
(layer 50) and 4,244 for GDP outputs (layer 70). The vocabulary has
103,301 raw groups. At current capacities of 8,192, 4,352 and 106,496,
respectively, exact lengths could reclaim 25,994,752 bytes before
alignment. That is a memory opportunity only. Variable offsets would
replace fixed embedded arrays in `ifn_nano_gdp_matrices` and
`ifn_nano_device_work`. Review that separately with the existing planner
before changing admission. Test zero, all raw, layer 70, exact capacity,
one word short, offset overflow and a count mismatch on upload. Keep
unrelated models unchanged.

## Physical counter handoff

The isolated 2026.4 Nsight Compute probe on the authorized RTX UUID,
under the usual reservation and idle checks, failed with
`ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly=1`). No bytes were read
from counters. Never substitute utilization, host copies or logical
bytes. Use an operator with existing counter access. Do not change
clocks, services, fleet settings or driver policy.

Use the signed e365158 qualification build on core-1 with the same
verified checkpoint and CUDA 13.5. The ordinary build remains unmarked.
Only the counters target enables NVTX. The final warm request opens
`ifn_nano_decode_30` after the first token and closes it on token 31.
The marked run passed the 180-step timeline and field digest. Nsight
Systems counted exactly 29,430 kernels, 3,900 copies and 300 fills inside
the single range. The full app-range command reached this range on the signed binary
and failed with the same counter permission error as the short probe.
Both devices returned idle and the service states were unchanged.

In the existing isolated e365158 directory, under all normal exclusive
lab reservations with the approved idle GPU UUID exported and service
state checked, use a fresh private output directory. The binary hash
identifies this build only. A rebuild requires fresh identity checks.

```sh
set -eu
umask 077
: "${INKLEBERRY_TEST_GPU_UUID:?approved reservation required}"
cuda=/usr/local/cuda-13.5
bin=.build/nano-grouped-joint-join-indexed-sparse-quad-pick-split-chunk-band-head-four-seed-shape-project-mix-short-counters-benchmark
echo "f69b0855e55b58ac03d398085c8a26f32d7f6109b21442756a21ee6795b5fda9  $bin" | sha256sum -c -
mkdir dram
INKLEBERRY_TEST_TIMEOUT_SECONDS=3600 python3 -B tools/run_cuda_smoke.py \
    "$cuda/lib64" "$cuda/bin/ncu" --replay-mode app-range --nvtx \
    --nvtx-include 'ifn_nano_decode_30/' --clock-control none --cache-control none \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum --page raw --csv \
    --print-units base --log-file dram/counters.csv "$bin" ../weights >dram/field.log
```

Check idle state and services on exit including failure. Require a
successful guarded exit, exactly one matched range and both metric
columns in bytes. Check the seven request samples per pass using
`nano_performance.report` and require field digest
`9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c`.
Reject missing metrics, replay disagreement or partial captures. Keep
the logs private. Repeat in fresh directories. At ca137a1 or later run
`python3 -B test/nano_decode_budget.py warm --dram-range-bytes READ WRITE`
with the two whole-range integer totals. Report read and write separately
and their sum divided by 30. Use the unprofiled throughput for comparisons.
Do not infer individual kernel traffic from this range.
