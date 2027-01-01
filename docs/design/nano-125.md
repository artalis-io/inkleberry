# Nano-125 ordinary decode audit

[Track A](#track-a-checkpoint) froze at **159.25 ordinary tok/s**
on 1 January 2027 with the opt-in fixed-grid parity graphs.

[Nano-150](#nano-150-checkpoint) reached **150.19 ordinary tok/s** on
the experimental SM120a vector profile on 31 December 2026.

30 December 2026. The [frozen Nano-125 checkpoint](#nano-125-checkpoint)
achieved 126.88 ordinary tok/s. The [40-write trial](#mxfp8-attention-writes)
reached **130.28 ordinary tok/s** on one SM120a RTX.
The fixed baseline below predates both architectural experiments.
[Paired reads](#paired-pre-mixer-reads-on-sm120a) reached 108.01 tok/s.
[Concurrent routing](#two-stream-route-experiment-on-sm120a) reached
122.48 tok/s. Both are opt-in vector diagnostics.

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

## Paired pre-mixer reads on SM120a

Signed f4a6a83 adds the `-short-dual-` diagnostic. Keep d8b375c
unchanged on both sides. Each MoE block launches two CTAs against
the same three immutable rows on the existing stream. Each CTA uses
its own gate, gain, shared memory and destination. The feed read
still consumes the post-mixer rows. Both results preserve the same
ordered arithmetic, including rounding before normalization.
This independently implements the dual-read scheduling idea in
spark.cu model.cu 9004–9014. No upstream source was copied.

The guarded `nano-mix-rms` fixture compared both outputs against
separate mix and RMS calls across 64 inputs including zero and
saturated logits. It rejected overlapping output spans and overlap
with the input rows. The three teacher-forced captures matched the
original vector traces byte for byte at all 36 positions. Typed
retrieval passed through EOS at 4096 and 8064 prompt tokens with
17 and 18 generated IDs. The independent fifth-position discrepancy
persists. No provider defaults change.

| Field metric | Before | Paired | After |
| --- | ---: | ---: | ---: |
| Warm decode tok/s | 102.818 | 108.009 | 102.770 |
| Decode SD | .026 | .040 | .039 |
| TTFT ms | 307.21 | 290.84 | 307.29 |
| Total ms | 599.00 | 568.62 | 599.20 |

Candidate inter-token p50/p95/p99 were 9.256/9.294/9.300 ms.
Load and preparation took 151.71 and 3.19 s. The field digest,
both timing comparisons, transfer counts, cancellation, callback
stop, repeat and release retry passed. Unchanged device allocation
was 55,639,128,068 bytes for this field workload.

Add `--dual` to the baseline `nano_timeline.py --split --four --project 2
--mix --short` analysis. The 180 warm steps each contain 28 paired
and 45 single combined reads plus 28 standalone RMS calls.
Device activities fell from 1121 to 1093. Paired and single
combined reads cost .460595 and .742197 ms respectively. Combined
read cost fell by 447.83 µs, close to the 446.48 µs scheduling estimate.
Profiled step cost fell by 459.34 µs to 9.292883 ms. The unprofiled
gain also includes variation outside the read kernels.

## Two-stream route experiment on SM120a

Signed 04e98bb adds private stream dependencies. Signed 791c1af
selects `-short-dual-fork-` in the same qualification targets.
Use f4a6a83 on either side. The idea follows the optional fork/join
schedule in pinned spark.cu model.cu 9219–9232 and 9286–9304.
The implementation is original and uses the existing device and
completion backends and the existing stream-wait operation in the
internal CUDA bridge. No shared backend structure or ABI changed.

Each prepared lane owns one additional stream and two reusable events.
Each of 28 paired reads records a dependency on the main stream.
The side stream waits for that read, then takes the resident gate,
latent projection, ten experts, weighted sum, normalization and up
projection. The original host cancellation points stay in place.
The main stream runs the mixer and shared branch. Before the final
feed write consumes the routed result it waits on the completion
event. Stream-local scratch is disjoint. Both branches can atomically
set the invalid flag. Its initialization precedes the fork and its
readback follows the join. Error exits drain both streams before
reuse, including cancellation before the join. Close retains live
handles for retry if a synchronization or release fails.

Run `make nano-branch-check` for the CPU failure sweep (12 operations
including partial creation, both edges, both drains and destruction).
The guarded lane begins a cancellation after gate and latent submission,
checks unpublished history and then retries. It also checks malformed
routes, reset, prefill/decode, repeated execution and greedy selection.
All three full captures again matched all 36 vector positions.
Executor cancellation, callback stop, repeat and release retry passed.

| Field metric | Before | Concurrent | After |
| --- | ---: | ---: | ---: |
| Warm decode tok/s | 108.028 | 122.482 | 108.072 |
| Decode SD | .042 | .044 | .029 |
| TTFT ms | 290.78 | 252.54 | 290.63 |
| Total ms | 568.51 | 497.50 | 568.24 |

The unprofiled gain is 13.36% against the average of surrounding
controls, saving 1.09048 ms/token. Inter-token p50/p95/p99 were
8.161/8.194/8.205 ms. Load and preparation took 152.52 and 3.17 s.
The benchmark's owned device allocation remained 55,639,128,068 bytes.
This counter excludes driver-internal stream and event resources.
Both transfer phases matched, including 90 host sync calls over 30
decode intervals. Device-side waits are additional dependencies.
Both timing gates and the field digest passed.

### Time attribution with concurrent work

Use `test/nano_timeline.py --split --four --project 2 --mix --short
--dual --fork warm`. The two-stream analysis requires 28 ordered
nine-kernel route sequences per step. Each must fit between completion
of its paired read and the second writer that consumes the result.
Check each stream for illegal self-overlap. Durations for the following
categories partition each interval. Counts for these time categories
are zero in the JSON since a single activity can span categories.

| Warm mean over 180 steps | ms/token |
| --- | ---: |
| Main stream alone | 5.944924 |
| Both streams active | 1.789478 |
| Routed stream alone | .157685 |
| Gap before API entry | .007462 |
| Gap during API | .014862 |
| Gap after API return | .274983 |
| **Total before rounding** | **8.189394** |

Both profiles had 1093 device activities per step. Summing individual
durations including overlap gives 8.92484 ms serial and 9.68156 ms
concurrent. The difference of .75673 ms offsets part of the 1.78948 ms
overlap. Gaps decreased by .07074 ms, giving 1.10349 ms net savings
in the profiles. The largest duration increases were the grid-128
raw BF16 group (+166 µs), packed GDP outputs (+112 µs) and row
normalization (+94 µs). These changes identify candidates for
contention analysis. They do not measure physical DRAM traffic.
The actual intersection can exceed the old fixed-duration estimate
because individual operations now take longer.

The concurrent build also passed exact typed retrieval at 4096 and
8064 input tokens through EOS (17 and 18 generated IDs). Both devices
returned idle. Service states were unchanged. This establishes
equivalence on the tested vector fixtures only. The fifth ID is
still 1682. No independent numerical acceptance or deployment.
The 8.16450 ms unprofiled interval leaves 164.50 µs to reach 125 tok/s.

## Nano-125 checkpoint

Signed 907a33bfdf207be317d66e8b00a225ecc602a071 adds the
`half-` suffix to the concurrent diagnostic targets. This halves the
ordered replay group size. It does not convert values to FP16.
Only mixed reads use 256 threads and 16 squares per group. The
translation table still covers up to 256 squares per span. The spare
warp seeds 64 squares. Both BF16 rounding points, FP32 addition order,
exponent checks, serial fallback and standalone RMS remain intact.

The cf2f2cc probes checked 3,552 pre-rounding sums against serial FP32
(including NaN classification), 64 single and 64 paired mixtures.
Seven warm batches of 512 calls per arm gave median single times of
9.948 and 9.947 µs between 10.984–10.986 controls. Paired times were
10.050 and 10.046 µs between 11.082–11.087 controls. The input
distribution affects how often the sum crosses an exponent boundary.

Same 300 W SM120a device, pinned weights and vector workload as above.
One cold and six warm requests per arm, 35 prompt tokens, 31 generated
including EOS, 30 ordinary intervals. No speculation or graph replay.

| Median | 791c1af before | 907a33b | 791c1af after |
| --- | ---: | ---: | ---: |
| Warm decode tok/s | 122.440 | 126.880 | 122.491 |
| TTFT ms | 252.64 | 243.04 | 252.57 |
| Inter-token p50 ms | 8.165 | 7.879 | 8.161 |
| Inter-token p95 ms | 8.196 | 7.913 | 8.195 |
| Inter-token p99 ms | 8.206 | 7.924 | 8.202 |

Warm candidate decode standard deviation was 0.030 tok/s. Median
end-to-end time was 479.51 ms. All arms matched the output digest and
55,639,128,068 allocated bytes. The transfer gate passed with zero
decode H2D and eight D2H bytes per step. All 36 forced positions matched
the saved vector traces byte for byte. Partial-branch cancellation,
greedy selection, callback stop, repeat and release retry passed.
Typed retrieval matched through EOS at 4096 and 8064 input tokens
(17 and 18 output IDs). Both devices returned idle and services were
unchanged. Fifth ID 1682 remains independently unresolved.

Private read-only snapshot `nano-125-907a33b` contains the exact source
archive, build log, environment, commands, candidate binaries, control
benchmark, traffic, traces, timings, lifecycle, retrieval and profiler
evidence. All 2,622 source files matched the extracted build input.
All nine checkpoint files were rehashed against the frozen Nano-100
identities. The snapshot contains hashes only for those external inputs.
Signed 32-file manifest SHA-256
`30f135bd7d8e872b760f3bb2d0a109b472f0ef6086e7278823575ab62e700c90`.

Two a33e234 follow-ups remain operator probes only. Extending composition
to 512 squares reduced single/paired medians from 9.89/9.99 to 9.64/9.83
µs. Seeding 128 squares then gave 9.47/9.66 µs. Both passed the same
grid and mixture checks twice bracketed by their respective controls.
Neither is part of Nano-125.

## Nano-150 concurrency audit

Run `python3 -B test/nano_timeline.py --split --four --project 2 --mix --short --dual --fork warm`
with c24e932 on each private capture. Both 180-step replays reproduced
all previous aggregate fields exactly. The new operations_ms section
charges simultaneous activity to each participant. Count the intersection
once in elapsed time. Running alone does not establish how much work
could be removed from the critical path.

| Mean ms per step | 791c1af alone | 907a33b alone | 907a33b concurrent |
| --- | ---: | ---: | ---: |
| Packed GDP input grid 4632 | 1.54337 | 1.54837 | .29177 |
| Vocabulary grid 2048 | .82578 | .82581 | 0 |
| MXFP8 grid 384 | .56581 | .56474 | 0 |
| MXFP8 grid 512 | .40611 | .35440 | .06920 |
| Paired mixed RMS | .45984 | .35348 | 0 |
| Single mixed RMS | .45406 | .35222 | .22128 |
| Residual writes | .28720 | .28638 | .14444 |
| GDP update | .21863 | .21728 | .33009 |

The new 7.91312 ms profile splits into 5.65311 main only, 1.80570
both, .16968 route only and .28464 idle. The .27627 ms reduction
includes .20820 ms less uncovered mixed RMS and .05171 ms less
uncovered grid-512 work. That grid actually ran about .010 ms
longer in total. Overlap changed the apparent benefit.

The unprofiled 7.88145 ms leaves 1.215 ms to reach 150 tok/s.
At that rate the unchanged logical matrix payload alone implies
1,022 GB/s. Physical traffic and contention remain unmeasured.
Rank these isolated experiments against 907a33b. Savings below are
sensitivity calculations at fixed overlap, not predictions.

1. Audit grid-384 and grid-512 projection consumers for independent
   work and redundant materialization. Hiding one third of their
   combined solo time would save .306 ms. Preserve ordered output
   and both branch lifetimes in src/engine/nemochonk/forward.c.
2. Test residual write and subsequent read fusion only where the
   intermediate has no other consumer. Removing 30% of exposed
   writes and mixed reads would save .298 ms. Preserve BF16 boundaries.
3. Measure packed input contention with authorized DRAM counters
   before retuning the layout. A 20% reduction in exposed input
   time would save .310 ms. Even hiding the entire remaining route
   tail at fixed durations would save only .170 ms.

Retain surrounding controls, exact traces, cancellation and retrieval
for each experiment. No production promotion or MTP on this evidence.

### MXFP8 feed and residual writes

Signed e858d39 is the optional `write-` suffix after Nano-125.
All 40 grid-384 projections per token in the baseline were followed
by a residual write. In 5,040 routed instances the side stream always
finished before the corresponding feed down projection began. Keep
the explicit event join. Move it before that projection so the fused
writer cannot race routed output. The fork, feed up projection and
activation remain independent. Prepare three FP32 gain/retention pairs
on device per feed using the existing ordered sigmoid. Charge 72 slots
of six FP32 values (1,728 bytes) in the session constants.

The operator keeps the attributed spark.cu dot reduction, broadcasts
lane zero's BF16-rounded projection and preserves the visible intermediate
for comparison. Six lanes apply two columns across three residual rows.
The routed add still precedes multiplication by the write gain. The
retained stream is rounded at the original final BF16 boundary.
No approximate reduction, speculation or default path change.

The signed 60b6a6f checked adapter matched 12 projection shapes and 40
synthetic projections with three output rows each. With all inputs
ready, the fused operator took 634.07 and 634.20 µs per 40 calls
against 844.61–846.08 µs for surrounding separate controls. These
optimistic operator timings include eight attention shapes which the
first integrated trial leaves separate.

| Same field workload | 907a33b before | e858d39 | 907a33b after |
| --- | ---: | ---: | ---: |
| Warm decode tok/s | 126.869 | 129.660 | 126.843 |
| TTFT ms | 243.122 | 237.145 | 243.073 |
| Total ms | 479.565 | 468.551 | 479.610 |
| Inter-token p50 ms | 7.879 | 7.712 | 7.881 |
| Inter-token p95 ms | 7.912 | 7.743 | 7.920 |
| Inter-token p99 ms | 7.922 | 7.756 | 7.930 |

Candidate SD .021 tok/s. The device plan used 55,639,129,796 bytes.
Transfers and synchronization counts matched exactly in both phases.
The timing gate, all 36 trace positions, partial branch cancellation,
repeat, release retry and typed 4096/8064 retrieval through EOS passed.
Both devices returned idle and the service states were unchanged.
This saved about 170 µs of the proposed 300–450 µs per step.
Keep 907a33b frozen.

For every Nano-150 trial report per-operation exposure alongside
unprofiled controls. Add `--write` to the timeline command for e858d39.
It checks 32 fused writes, eight separate grid-384 projections,
40 standalone residual writes and all routed join windows. Across
180 profiled intervals the mean dropped from 7.91312 to 7.74538 ms.
Exposed grid-384 plus residual writes fell from .85112 to .70528 ms
(.48565 fused, .09824 attention projection, .12139 separate writes).
The main-only, concurrent, route-only and idle intervals were 5.50461,
1.79739, .17063 and .27276 ms respectively. The eight remaining
attention writes contributed .04019 ms alone.

See [the numerical contracts](nano-precision.md#numerical-contracts-for-nano-150)
for exact arithmetic and fifth-token evidence. Neither timing nor
trace equivalence changes the independent acceptance result.

### MXFP8 attention writes

Signed 23eba10 adds the optional `all-` suffix to the feed writer
diagnostic. It uses the same checked operator on the eight already
rounded attention outputs and keeps the separate projection visible
for tracing. Attention writes publish mixed rows on the main stream.
The routed join remains at the feed projection. Eight extra sets of
six FP32 factors add 192 bytes to the device plan, now 55,639,129,988.
The first trace session lost its SSH connection during the turns
capture. The child finished and released the reservation. After
rechecking service state, locks and the idle device, all three trace
files matched before the full timing sequence began.

On the same SM120a field workload, warm ordinary decode was
129.648 / **130.278** / 129.681 tok/s against e858d39 controls.
Candidate SD .0232 tok/s. TTFT 235.810 ms, total 466.136 ms,
inter-token p50/p95/p99 7.675/7.708/7.713 ms. Transfer and lifecycle
gates passed. Use both `--write` and `--attention-write` with the
concurrent timeline command. All 180 steps had 40 fused projections
and 32 separate residual writes. Exposed fused projections took
.58566 ms and residual writes .08119 ms. Combined exposed time
decreased .03843 ms. Main only 5.46222 ms, both 1.80081 ms, route
only .16922 ms, idle .27104 ms, total 7.70329 ms. The profile saved
.04209 ms versus .03635 ms unprofiled using the midpoint of the
surrounding controls.

The measured ordinary latency of 7.67588 ms leaves 1.00922 ms to
reach 150 tok/s. Remaining paired and single mixed reads ran alone
for .35362 and .35257 ms. The grid-512 MXFP8 group ran alone for
.35265 ms and overlapped .07247 ms. Inspect the eight sparse
Q/K/V and index projections for shared input staging and independent
work before adding a stream. The device counter limitation still
applies.

The 40-write build passed the same 4096/8064 retrieval checks with
17/18 generated tokens through EOS. Fifth ID 1682 remains unchanged.
Retain as an opt-in vector experiment. Keep the 32-write arm available
for attribution and the 907a33b snapshot as the frozen control.

### Joined sparse projections · 132.06 tok/s

On the 40-write control, the two extra 12,288-byte copies per sparse
layer account for 11.55 µs per token and the two extra dynamic FP8
conversions for 17.60 µs. The sixteen grid-32 K/V calls contribute
89.23 µs outside overlap. The grid-64 index query contributes 63.01 µs
total but only 8.11 µs alone. Its input has passed through layer norm.
The index key and coefficients retain their BF16 projections. None of
these index paths can consume the converted Q/K/V buffer.

The opt-in `qkv-` suffix after `write-all-` copies and scales the shared
3072-wide input once. One grid schedules 512 Q blocks and 32 each
for K and V. Each warp still computes two adjacent rows within one
matrix with the existing FP32 reduction and BF16 store. The three
output spans, scale offsets, stream, workspace and downstream consumers
are unchanged. There is no new queue or cross-stream event.

Staging alone offers 29.15 µs on this capture. Even hiding all K/V work
as well would remove only 118.38 µs at unchanged Q time, about 132.3
tokens/s starting from 130.28. This is a local thought experiment.
The larger grid still reads the K/V weights and may increase Q time.

Require the same surrounding 40-write controls and frozen vector trace
comparisons. Expect 16 fewer D2D copies and 196,608 fewer bytes per
step. Add `--qkv` to the 40-write timeline analysis. Require eight
grid-576 calls and reject residual grid-32 projections. Compare total,
exposed and overlapping time, reset, cancellation and both retrieval
lengths before retaining a winner.

The 1f54c64 experiment built at signed 637c535 passed on the same
SM120a host. The benchmark SHA-256 was
`88433b6f8c6efaea2617ebe22be5c75c4927b0d7b54fc2ec8cd3afbf3f50be77`.
Warm ordinary decode was 130.318 / **132.059** / 130.366 tok/s
between 23eba10 controls. Candidate SD .0373 tok/s, TTFT 232.246 ms,
total 459.410 ms, inter-token p50/p95/p99 7.570/7.603/7.610 ms.
Load and preparation took 152.129 and 3.191 s. The field allocation
remained 55,639,129,988 bytes. Both traffic phases matched the
specified copy and byte reductions. All 36 forced positions matched
the vector control byte for byte. Cancellation and executor checks
passed. Typed retrieval at 4096 and 8064 returned the expected answers
through EOS in 17 and 18 tokens. Retain the opt-in control. Fifth
prediction 1682 and the independent acceptance failure remain.

The 180-step timeline averaged 7.59912 ms (5.37200 main only, 1.79987
both, .16988 route only and .25738 idle). The .10417 ms reduction
against the previous capture agrees with .09976 ms unprofiled versus
the midpoint of surrounding controls. Exposed grid-512, grid-32 and
joined projection calls together fell from .44188 to .37849 ms.
Exposed dynamic FP8 and 12,288-byte copies fell from .15388 to .12445 ms.
These groups include untouched calls. The result is consistent with
less staging and more efficient projection scheduling. Physical DRAM
traffic cannot be inferred from copy counters.

### Parallel index heads

The 637c535 timeline attributed .15738 ms alone to index scoring.
The isolated 0ff4f29 trial assigns one block per causal position and
one warp per head, producing independent FP32 products. Lane zero
sums in column order. Head order, nonfinite flags, exhaustive bitonic
selection and tie policy remain unchanged. No persistent allocation.

Compare `nano-head-grid`, `nano-index-warp-grid`, `nano-head-grid`
under the same guard. At all 11 lengths from 1 to 8192, ranks matched
the CPU reference, peak-error reports and FP32 output hashes agreed
between binaries. The four-head cancellation/tie fixture and nonfinite
control passed. Five synchronized calls per median, µs for the entire
sparse operation.

| Visible | Before | Trial | After |
| ---: | ---: | ---: | ---: |
| 32 | 38.559 | 23.586 | 38.779 |
| 65 | 47.663 | 29.014 | 47.693 |
| 2047 | 604.294 | 576.030 | 607.078 |
| 2048 | 601.169 | 580.627 | 603.652 |
| 2049 | 669.452 | 644.484 | 670.885 |
| 8192 | 1224.802 | 1198.851 | 1227.125 |

Use the `qkv-index-` suffix and add `--warp-index` to the joined
timeline check for the 8a6e40a connected trial. Require exactly eight
parallel score launches and zero serial score launches per step.

### Connected parallel index trial · 134.66 tok/s

Signed 8a6e40a benchmark SHA-256
`acee8f454a8317554e8bec71b0098df4dedeb720d387170d48cf320d3f8fc3c3`.
Same SM120a field workload and 637c535 controls, ordinary decode
132.106 / **134.662** / 132.047 tok/s. Candidate SD .0394 tok/s,
warm TTFT 228.743 ms, total 451.531 ms, inter-token p50/p95/p99
7.425/7.443/7.455 ms. Load 152.120 s, preparation 3.132 s.
Allocation and transfers matched the joined control. All 36 forced
positions matched vector byte for byte with cancellation before join.
Executor and traffic checks passed. Both typed retrieval cases matched
at 4096 and 8064 prompt tokens through EOS in 17 and 18 generated tokens.
Retain as an opt-in experimental vector build. The fifth ID is still 1682.
Keep the independent acceptance gate closed.

All 180 profiled steps passed the scoring and projection counts.
Main alone 5.22540 ms, both 1.80046 ms, route alone .16874 ms and
idle .25715 ms total 7.45175 ms. Scoring fell from .15738 to .01372 ms
alone. Profiled savings .14737 ms versus .14540 ms unprofiled.
Ordinary 7.42598 ms leaves .75932 ms to reach 150 tok/s.

For each of 1,440 sparse calls, subtract the route stream intersection
from every main activity. Sum the smaller exposed arm per call, then
divide by 180. Overlapping just the two activation copies, conversions
and projections gives .00917 ms per token. A broader split gives
.13688 ms with unchanged durations and perfect overlap. One arm
contains both index normalizations, index key and coefficient projections,
index query staging and projection, index quantization, index cache
copy, invalid clear, scoring and bitonic selection (.14577 ms alone).
The other contains Q/K/V staging and projection, K/V quantization and
cache copies (.14049 ms alone). These estimates are alternatives.
They exclude new waits and contention. A third stream would require
disjoint conversion scratch, separate cache readiness and an explicit
join before softmax. The current `ifn_nano_sparse_step` requires all
three rows staged. Avoid weakening that condition. Mixed RMS reads
still expose .70661 ms and head softmax .14742 ms.

### Multi-row execution design · no enabled path

The first experiment should amortize immutable projection reads across
two already-known inputs. The paired MXFP8 kernel today shares one
activation across two **output channels**. A second token dimension
would share one weight tile across two **inputs**. Keep the two axes
separate. No second ordinary greedy token is known before the first
winner. Measure singleton latency separately from batched throughput.

| Workload | Which rows are available | State and publication |
| --- | --- | --- |
| Independent requests | One current token per active request | Disjoint histories, context capacities, status and cancellation. Advance each successful row exactly once. |
| Teacher-forced prefill | A contiguous known suffix | GDP and convolution update in position order for each mixer. Limit each sparse row to its causal prefix. |
| Future MTP verification | Candidate suffix from an independently checked draft head | Verify the first proposal with the preceding target logits. Each subsequent decision uses logits after its predecessor. Publish only accepted history and handle the correction token once. |

**First slice.** Replay two saved input activations on one shared W2
matrix through the checked scaled operator boundary. Compare against
two separate paired launches, with an independent activation conversion
and scale span per input. The backend may load one packed MXFP8 group
for both accumulators. Preserve each group's column order, warp tree,
BF16 store and residual boundary. Start with dense/shared projections.
Expert weight reuse requires equal selected expert IDs and independent
rank weights. Do not force common routing. Measure registers, spills,
work per pair, time to each output and bytes on both sides of staging.
Two rows can at most halve logical weight reads per row for that
projection. Actual device traffic remains unmeasured.

**Ownership.** Keep one execution owner. The prepared lane in
`src/infer/nemochonk/device_session.c` currently bundles mutable state
and weights. The offset of `ifn_nano_constants_at` depends on the
single layout in `src/engine/nemochonk/forward.h`. Before connected
multi-request execution, expose a borrowed immutable view of prepared
banks and constants within the engine. Charge those once. Budget each
row's mutable work, route branch destinations, flags and history
separately through the current checked layout and device backend.
Never copy the owning lane. Keep one-row session admission, provider
capabilities and ABI unchanged until that extension is reviewed.
Schedule projection tiles only after all participating inputs are ready.
Join each routed branch before consuming its result or recycling storage.

**Commit boundary.** In `history.c`, each independent history needs
two GDP banks of 32 planned strides and eight sets of K/V/index rows
(20,480 bytes per context position, 160 MiB at 8192 before GDP).
The two banks protect only one unpublished transition. Advancing
twice and decrementing position would corrupt the committed state.
For initial verification research, replay a proposed suffix on a
private scratch history and commit accepted inputs through the existing
single-step lane. Charge the scratch copy and replay in the benchmark.
Require exact GDP, convolution, index, K/V and logits agreement after
every prefix, rejection, cancellation, retry and reset. Failures must
drain dependent work before reuse. No speculative state or output is
visible to callbacks during verification.

**MTP prerequisites.** Inventory in `tools/mistral_layout.py` identifies
`mtp_norm_e`, `mtp_norm_h`, `mtp_linear`, `mtp_layers.0` attention and
experts, and `mtp_norm`. Require independent captures of shifted
embedding and hidden inputs, their concatenation and normalization,
draft state and logits at each depth. Keep draft history separate.
Test all acceptance lengths including zero, EOS, a rejected first
proposal, context exhaustion and a cancelled peer. Qualify target
greedy equivalence before considering probabilistic verification.
Do not enable MTP, change numerical gates or count proposed tokens
as ordinary throughput.

### Dependency audit at 134.66 tok/s

Replay the unchanged 8a6e40a Nsight export (SQLite SHA-256
`ff3ed989a1db7cffdcea28a9fb84487f951690efea73877230d90b4858fc1c50`)
with `python3 -B test/nano_decode_budget.py --parallel-index warm`.
The original timeline and recomputation agreed exactly. At each feed
join, compare the last main producer's end with the last route producer's
end. The later end to consumer start is a gap. Tails include gaps on
their respective streams and overlap the existing latency accounting.

| Mixer | Joins over 180 steps | Route finished last | Main tail µs/step | Join gap µs/step |
| --- | ---: | ---: | ---: | ---: |
| GDP | 3600 | 0 | 297.56 | 5.91 |
| Sparse | 1440 | 0 | 876.90 | 2.36 |

The entire 168.74 µs of route-only time can coexist with zero late
routed arrivals. Removing route work can still change contention.
The measurements give no evidence for a blocking route tail. Do not
count route-only duration as additional direct savings.

| Main operations | Alone µs/step | Concurrent µs/step |
| --- | ---: | ---: |
| Packed GDP input | 1548.32 | 291.75 |
| Packed vocabulary | 825.99 | 0 |
| Paired and single mixed RMS | 706.61 | 221.42 |
| Fused projection and write | 583.91 | 0 |
| Remaining MXFP8 grids including Q/K/V | 534.31 | 122.52 |
| GDP update | 215.86 | 325.34 |
| Attention softmax | 147.42 | 0 |

For 150 tok/s prioritize these tests, one at a time.

1. The RMS long-seed and wide-span probes have standalone evidence.
   Applying the measured 9.89 to 9.47 and 9.99 to 9.66 µs ratios to
   the current exposed single and paired times gives only about 27 µs.
   Validate the connected schedule before retaining either.
2. Check short-context head softmax with parallel column products and
   ordered accumulation. Its full exposed cost caps direct savings at
   147 µs. Keep selected order and the actual softmax denominator.
3. Compare a whole index branch with the 137 µs ideal split above
   only if the independent scratch and synchronization cost fits.
4. The packed GDP input and vocabulary contain 4.018 GB of logical
   payload combined. At 1,792 GB/s one pass requires about 2.242 ms,
   versus 2.666 ms of measured kernel time including overlap. The
   424 µs difference is conditional on streaming each byte once and
   cannot all be charged to single-token headroom.

None of these individual estimates covers the 759 µs gap. Do not sum
them. The current lab driver still reports `RmProfilingAdminOnly: 1`.
Physical read/write counters remain unavailable to the lab account.
The matrix-only model gives 6.815 GB/step and 917.74 logical GB/s
at 134.66 tok/s. Actual DRAM service, register occupancy and contention
require an authorized counter capture. No driver policy was changed.

### Weight reuse across independent inputs

Run `python3 -B test/nano_decode_budget.py --reuse join` on the same
build's three trace files. Count a hit only when both inputs select
the same expert in the same layer. Preserve rank and weight per input.
The cross column pairs every position across different fixtures.
Aligned pairs zip equal positions through the shorter fixture.

| Inputs | Aligned hits / possible | Cross hits / possible |
| --- | ---: | ---: |
| Five IDs × literal | 269 / 1400 | 783 / 7000 |
| Five IDs × conversation | 551 / 1400 | 5749 / 36400 |
| Literal × conversation | 255 / 1400 | 2318 / 36400 |

The 285 cross pairs include 8,850 hits out of 79,800 (11.09%).
At 3,342,336 logical bytes per expert this permits about 103.79 MB
of shared expert reads per pair with perfect reuse. The equal-position
subset includes a common BOS and gives 25.60%. These correlated
short prompts cannot predict a serving distribution. Non-routed matrices account
for 5,879,405,056 logical bytes per step and are shared unconditionally
at matching layers. Start with dense/shared W2 (519,045,120 bytes).

### Independent-input MXFP8 operator trial · rejected

Signed 6991ced, guarded SM120a `nano-mx8-inputs` binary SHA-256
`62a839d678da354faa23113746f644321624e8f945cc0bf5a0abe75a345a83f3`.
The MIT adaptation in `cuda/mxfp8_project.cuh` assigns one output
channel and two inputs per warp. It shares weight decoding across two
separate FP32 accumulators with the original BF16 writeback. The
existing single-input arm uses two output channels per warp. Keep both
activation conversions. The synthetic inputs include different scales
and a zero group. All 32 W2 matrices matched bitwise on both 3071 and
3072 output rows, including converted inputs, powers and output tails.
The same-power-buffer negative control was rejected.

Each median covers seven synchronized samples after warmup, each sample
32 sweeps of the 28 shared and four dense W2 projections. Units are
µs per sweep for **both** inputs. No request scheduling or residual
fusion is included. Each trial ran in a freshly guarded process.

| Trial | Separate | Joined | Separate |
| --- | ---: | ---: | ---: |
| 1 | 920.333 | 940.024 | 919.576 |
| 2 | 920.409 | 939.555 | 919.242 |
| 3 | 920.278 | 939.947 | 919.467 |

The trial was 2.1–2.2% slower. Close succession of the two baseline
matrix reads allows cache reuse. The new mapping also loses activation
reuse across output channels. Neither mechanism is isolated by this
timing. Do not equate fewer logical loads with measured DRAM savings.
Keep the trial diagnostic only. No batching, GDP rollback or MTP is
enabled. At teardown both RTX devices returned to 2/26 MiB and the
inference and metrics services retained their initial states.

## A1a · resident residual factors

Signed `a6e118a` includes the read preparation from `a6c7236`. Only the
combined `index-read-` trial was measured. On upload the existing device
sigmoid and BF16 round produce three read factors in the resident logit
slots. Expansion to FP32 in the mixer is exact. The 32 GDP writers use
six FP32 gain/retention factors each from the existing device preparation
kernel (+768 bytes). No host transcendental or new rounding boundary.

On the same SM120a field protocol, single and paired read medians in µs
were 9.963/10.063 before, 6.816/6.822 prepared and 9.959/10.057 after.
64 fixtures matched including both separate and in-place residual writes.
Against `8a6e40a` the before/trial/after medians were 134.624/139.135/134.722
ordinary tok/s and 228.74/220.51/228.71 ms to first token. The 180 warm
Nsight steps averaged 7.207 ms. Exposed single/paired mixing and standalone
writes fell from 353/354/81 to 273/265/29 µs. All 36 forced positions
matched the vector traces bytewise. Cancellation before join, callback
stop, repeat, release retry, traffic accounting and exact 4096/8064 retrieval
passed. Retain as experimental control only. Independent acceptance remains
blocked.

## A1b · GDP projection and residual write

Signed `ce72d8b` adds `read-store-` against `a6e118a`. One warp retains
the rounded update and distributes lane zero to three residual lanes.
All 32 fixtures matched the update and both write destinations including
the high-exception layer. Projection plus write took 8.501/6.489/8.500
µs per matrix before/trial/after. Ordinary field decode measured
139.098/141.615/139.091 tok/s with unchanged allocation and transfer
counts. All 36 forced positions, cancellation, repeat, callback stop,
release retry and exact retrieval at 4096 and 8064 passed.

The 180-step timeline confirmed all 32 standalone writes disappeared.
Mean time fell 7207 → 7081 µs. Main-only, route-only, concurrent and
idle time changed from 4934/323/1691/259 to 4874/180/1780/247 µs.
Only 29 µs had been exposed standalone writer time. Overlap changed
across the schedule, so attributing all 126 µs to writer execution
would overstate the direct effect. Retain the experimental trial.

## A1c · validate final writes in place

Signed `5f05241` adds `store-finite-` against `ce72d8b`. Only the
final three residual rows per block contribute to the existing sticky
flag. Intermediate mixer writes still feed the same downstream checks.
Convolution checks both shifted history rows and the new projection.
Tiled state export checks both 64-column halves. The pre-publication
flag copy and decision are unchanged. All 21 GPU probes agreed with
standalone scans and retained a pre-existing error bit. History was
checked before state propagation.

The 180 warm steps had zero standalone scans (previously 41), including
removal of the one 31.65 MB next-bank read. Mean latency fell from
7081 to 7006 µs with 4808/175/1780/243 µs main-only, route-only,
overlapping and idle. Ordinary before/trial/after medians measured
141.592/143.262/141.658 tok/s. All 36 forced positions, cancellation,
repeat, callback stop, release retry, traffic and memory counters and
exact 4096/8064 retrieval passed. Retain as experimental only.

## A3 · rejected for short-context regression

Signed diagnostic `47bc342` uses warp-coalesced products transposed
through shared memory, ordered column sums, the same rank-ordered
denominator and the existing double-precision exponential. The same
block consumes the scores for the value product. The experimental
`finite-softmax-` suffix remains separate from the retained A1c build.
No cross-head reuse was added.

On the same guarded RTX, run `nano-index-warp-grid`, then
`nano-fused-head-grid`, then the first binary again. Each cell below
is µs per sparse operation, the median of nine batches of 32 calls.
These include selection and index work. All 17 lengths (1–8192)
matched the control output hashes, CPU rank IDs and existing CPU
error bound. Both long rows select 2048 keys.

| Visible | Before | Trial | After | Change vs control midpoint |
| ---: | ---: | ---: | ---: | ---: |
| 35 | 22.657 | 26.717 | 22.654 | +17.9% |
| 66 | 26.744 | 28.923 | 26.722 | +8.2% |
| 4096 | 695.447 | 516.826 | 695.133 | −25.7% |
| 8064 | 1196.732 | 1009.136 | 1195.929 | −15.6% |

Separate `nano-clock-grid` measurements use 16 heads × five repeats
per length and verify the instrumented outputs against the uninstrumented
fusion. Median thread-zero elapsed clock cycles for the exponential
phase were 1093/1230/20665/20665 in table order, or 2.83/2.93/2.73/2.72%
of the instrumented fused head. This interval includes subtraction,
`ifn_ordered_exp`, probability writes and the barrier. It cannot
isolate the FP64 exponential alone or predict a decoder speedup.

Stop at the short-context regression. No A3 full decoder timing, forced
trace, lifecycle, timeline or retrieval claim. Keep `5f05241` for the
next control. Independent acceptance remains blocked. No A2, Track B,
speculation or serving change.

## A2a · out-of-place projection conversion

Signed `0912f73` branches from the A1c execution profile (`5f05241`).
The projection, triplet and residual write adapters read the source into
the existing rounded scratch. Sparse-cache conversion stays in place.
At widths 32 and 128, 1027 groups each matched the in-place conversion
bitwise with sources intact. Overlaps were rejected.

Same guarded single RTX field protocol. Ordinary before/trial/after
143.211/144.946/143.260 tok/s, 213.36/210.43/213.33 ms to first token.
Exactly 88 copies and 1,376,256 bytes removed per step in both phases,
unchanged allocation. The 180 warm steps averaged 6912 µs (4761 main
only, 189 route only, 1750 concurrent, 211 idle, independently rounded).
All 120 conversions and 24 sparse-cache copies remained. All 36 forced
positions, lifecycle including cancellation and retry, and exact 4096
and 8064 retrieval passed. Retain the experimental trial.

## A2a-2 · normal power-of-two scaling

Signed `05ca6f2` against `0912f73`. Explicit FP32 RN multiplication
for normal powers (shifts −126 through 127), otherwise ldexpf. The
non-FTZ GPU probe compared shifts −150…150 across all 255 finite FP32
exponent fields, seven mantissas and both signs. All 1,074,570 cases
matched ldexpf bitwise. Both group widths matched the ldexpf conversion
on 1027 groups each.

Before/trial/after 145.033/145.084/145.055 ordinary tok/s. Warm sample
standard deviations 0.026/0.020/0.035 tok/s. The trial clears the gate
but the margin is comparable to run variation. Exposed conversion fell
114.42 → 110.71 µs, while mean profiled latency fell 6912 → 6910 µs.
Unchanged allocation and traffic. All 36 forced positions, cancellation,
callback stop, repeat, release retry and 4096/8064 retrieval passed.
Use as an isolated experimental control without claiming a durable gain.

## A2b-1 · feed curve before the join

Signed `31ca3e9` against `05ca6f2`. Preserve the BF16-rounded hidden
row and convert into the existing scratch before the routing join.
All 65536 BF16 encodings matched the separate curve and conversion
for the observer, scales and converted row. The 32 curve calls vanished.
Exposed curve plus conversion fell 132.28 → 104.63 µs. Concurrent
conversion increased 39.18 → 83.28 µs. Mean profiled time fell
6910 → 6878 µs per step. Ordinary before/trial/after measured
145.174/145.963/145.078 tok/s, 210.04/208.81/210.20 ms to first token.
All 36 forced positions, lifecycle, unchanged traffic and allocation
and exact retrieval at both lengths passed. Retain the trial.

## A2b-2 · attention rounding

Signed `8c2093a` against `31ca3e9`. The conversion publishes the BF16
observer value before computing FP8 group peaks. Across 196608 inputs
immediately below, at and above rounding boundaries, the observed
row, projection input and scales matched the two-call sequence. The
eight separate rounds (8.40 µs exposed) disappeared. Mean profiled
time fell 6878 → 6861 µs. Ordinary before/trial/after measured
145.970/146.213/145.970 tok/s. All 36 forced positions, lifecycle,
allocation and traffic checks and 4096/8064 retrieval passed. Retain.

## A2b-3 · sparse slot trial stopped at the traffic gate

Signed `4779d7f` against `8c2093a`. Replace four conversion launches
and three D2D copies per sparse block with one launch writing the
observer rows and unpublished cache slots. Expected net reduction is
48 activities per token (56 replaced by eight), pending timeline
verification. All nine fault locations, slot canaries and scale checks,
36 forced positions, cancellation, callback stop, repeat and release
retry passed. Ordinary before/trial/after measured 146.201/147.220/146.256
tok/s and 208.37/206.72/208.31 ms to first token. **Unqualified.**

The report parser in `test/nano_performance.py` requires strictly
positive D2D bytes. It raised `incomplete backend counters` before
the matched traffic gate could run. Raw records in field order:

| Phase | Revision | H2D bytes | D2H bytes | D2D bytes | Copies | Syncs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Through first (35 steps) | control | 0 | 144 | 716800 | 876 | 71 |
| Through first | trial | 0 | 144 | 0 | 36 | 71 |
| Decode (30 steps) | control | 0 | 240 | 614400 | 780 | 90 |
| Decode | trial | 0 | 240 | 0 | 60 | 90 |

Independent inspection found exactly 24 fewer copies and 20480 fewer
D2D bytes per step with the other counters, output hash and device
allocation unchanged. This does not pass the existing gate. No A2b-3
timeline or 4096/8064 retrieval run. Keep A2b-2 as the last retained
experimental profile. Before resuming, define a dedicated staging
traffic contract requiring exactly zero D2D bytes and exact remaining
counters in both phases. Reject missing or noninteger counters and
retain the positive D2D requirement for prior profiles. No A4a or
context-specialized attention trial started.

## A2b-3 · sparse slot closeout

Retain signed `4779d7f` at 147.220 ordinary tok/s. The original
146.201/147.220/146.256 controls above passed replay under the explicit
`sparse-stage` contract in `1aa3789`. Select the contract from the
signed build because the experimental vector provider ID is shared.
The earlier default still rejects zero D2D. Both phases require every
counter in the table above, with integer types. Nsight independently
verifies the copy directions. All 180 warm steps had zero D2D, 88
remaining dynamic conversions and eight fused staging calls. Mean time
fell 6861 → 6817 µs (4689 main only, 171 route only, 1772 concurrent,
185 idle). Both exact 4096/8064 retrieval checks passed on the same
verified binaries, completing the earlier trace and lifecycle checks.

## A4a · checked greedy selection

Signed `9a3f3db` against `4779d7f`. Lane zero of the final split
reduction consumes the sticky flag before writing the winner. Nonzero
status or nonfinite scores produce the count sentinel. Full logits
still validate before any output transfer. Only an already synchronized
and validated step can use the internal publication helper. The original
history finish still synchronizes other callers.

The `status-pick` contract passed with no H2D or D2D. Through first
token recorded 35 copies, 140 D2H bytes and 35 syncs. Decode recorded
30 copies, 120 D2H bytes and 30 syncs. All 180 warm timeline steps
returned exactly one four-byte ID. Matched ordinary before/trial/after
147.163/147.452/147.166 tok/s. Mean profiled latency fell 6817 → 6801 µs.
All 36 positions, full-logit rejection, forced greedy failure with
finite logits, unchanged winner and state, retry, cancellation,
callback stop, release retry and both retrieval lengths passed.
Retain the experimental trial.

## A3-spec · context-specialized attention

Signed `23781de` against A4a. At most 128 selected keys use one
thread per dot and 128 shared scores per head. Larger counts retain
the 32-key transpose from `47bc342`. Both consume the shared terms
in the same launch for value accumulation. Column order, selected
rank order, probability and mass writes, and `ifn_ordered_exp`
are unchanged. Only the explicit context trial selects this object.

All 17 grid hashes agreed, including counts 128 and 129. Medians
in µs for the sparse grid on SM120a follow. The final two workloads
select 2048 keys.

| Visible | Before | Trial | After |
| ---: | ---: | ---: | ---: |
| 35 | 22.654 | 21.152 | 22.654 |
| 66 | 26.719 | 25.759 | 26.719 |
| 4096 | 695.131 | 517.326 | 696.956 |
| 8064 | 1194.041 | 1006.753 | 1199.095 |

Ordinary decode measured 147.392 / 147.908 / 147.358 tok/s,
with TTFT 206.784 / 206.119 / 206.763 ms. All 36 forced positions
matched the frozen vector traces. Lifecycle, failure injection and
the A4a traffic contract passed. The eight separate value launches
disappeared. Exposed head and value time fell from 190.10 to
176.34 µs. Total profiled time fell 20.26 µs against the prior
profile. The unprofiled difference against the surrounding controls
was 24.48 µs per token.

### A3-spec warm timeline

Mean over 180 decode steps in `test/nano_timeline.py`, µs per token.
Main alone 4663.57 + route alone 170.67 + both 1776.94 + neither
169.91 = 6781.09. Each overlapping interval appears on both streams
in the concurrent column. Count it once for wall time. Alone measures
uncovered activity, not the saving available from removing a kernel.

| Stream and operation / grid | Alone | Concurrent |
| --- | ---: | ---: |
| `main/ifn_band_gemv/4632` | 1543.54 | 290.75 |
| `main/ifn_band_gemv/2048` | 826.14 | 0.00 |
| `main/ifn_mxfp8_write/384` | 582.71 | 0.00 |
| `main/ifn_mix_rms_pair` | 264.82 | 0.00 |
| `main/ifn_mix_rms` | 259.37 | 280.65 |
| `main/ifn_gdp_update` | 214.05 | 322.41 |
| `main/ifn_mxfp8_project_rows/512` | 206.15 | 125.65 |
| `main/ifn_head_softmax` | 176.34 | 0.00 |
| `main/ifn_mxfp8_project_rows/1536` | 151.78 | 0.00 |
| `main/ifn_band_gemv/768` | 96.86 | 220.60 |
| `main/ifn_mxfp8_triplet/576` | 90.17 | 19.77 |
| `main/ifn_dynamic_fp8` | 71.11 | 79.69 |
| `route/ifn_spark_bf16_gemv/768` | 65.28 | 63.15 |
| `route/ifn_mx4_vector_rows/48` | 58.35 | 325.09 |
| `main/ifn_bitonic_indices` | 47.12 | 0.00 |
| `main/ifn_normalize_row` | 32.80 | 270.63 |
| `main/ifn_gdp_convolve` | 26.62 | 45.03 |
| `main/ifn_sparse_groups` | 17.01 | 0.00 |
| `main/ifn_index_warp_scores` | 14.17 | 0.00 |
| `route/ifn_parallel_topk` | 11.56 | 251.19 |
| `main/ifn_spark_bf16_gemv/128` | 10.97 | 32.11 |
| `route/ifn_rms_row` | 9.77 | 146.30 |
| `main/ifn_sparse_status` | 9.30 | 0.00 |
| `route/ifn_capped_square` | 8.93 | 26.47 |
| `route/ifn_mx4_vector_rows/64` | 8.43 | 444.62 |
| `route/ifn_ordered_weighted_sum` | 8.35 | 91.40 |
| `main/ifn_spark_bf16_gemv/4` | 6.73 | 34.12 |
| `main/ifn_mxfp8_project_rows/64` | 5.98 | 55.53 |
| `main/fill` | 3.37 | 0.00 |
| `main/ifn_argmax_parts` | 3.15 | 0.00 |
| `main/ifn_argmax_finish` | 1.56 | 0.00 |
| `main/ifn_broadcast_row` | 1.35 | 0.00 |
| `main/d2h/4` | 0.40 | 0.00 |
| `route/ifn_spark_bf16_gemv/128` | 0.00 | 283.14 |
| `route/ifn_spark_bf16_gemv/192` | 0.00 | 145.58 |

Both exact retrieval checks passed (4096 and 8064, generating 17
and 18 tokens respectively). Retain as experimental only. The fifth
vector prediction remains 1682 and independent acceptance stays open.

At 147.908 tok/s the unprofiled gap to 150 is 94.3 µs. A5 is the
next proposed experiment. MXFP8 operations account for 1036.78 µs
alone, including 582.71 µs in the grid-384 write. Closing the gap
from this family alone would require about 9.1% to reach wall time.
A4b would have to recover over half of all profiled idle time to
close it from gaps alone. The timeline cannot attribute every gap
to submission or determine physical DRAM throughput.

## A5 · MXFP8 geometry and loads

Signed fixture `ccb996f` compared 30 configurations on SM120a. Build
`.build/nano-wave-<threads>-<rows>[-nc4|-nc8][-shared]` with the same
CUDA flags as the staging trial. Use 128/2, 64/2, 32/2, 64/4 or 32/4.
Run each under the idle UUID guard. Each shape compares the actual
checked adapter with the test kernel on 32-byte-aligned and 16-byte-offset
packed data. The latter exercises the paired-load fallback. Compare
the 12 output hashes across binaries too. All 360 comparisons passed.
The write fixture includes the rounded projection and three residual
rows, with and without extra input. The sticky status stayed clear.

Each timing is the median of nine synchronized batches after a warmup.
Each batch rotates over more than 192 MiB of synthetic packed data
16 times. Timings include activation preparation for projections and
the triplet. Writes take an already prepared input. The isolated
costs below cannot measure stream overlap in the decoder.

| Rows × columns | Calls | Before µs | 64/4 µs | After µs |
| --- | ---: | ---: | ---: | ---: |
| 3072 × 4096 write | 36 | 12.5277 | 11.1657 | 12.5280 |
| 3072 × 12288 write | 4 | 30.4935 | 29.5807 | 30.4610 |
| 4096 × 3072 W1 | 28 | 12.6032 | 11.8211 | 12.6031 |
| 12288 × 3072 dense W1 | 4 | 37.7738 | 29.2644 | 37.7963 |
| 4608 × 3072 QKV | 8 | 13.9233 | 12.8913 | 13.9286 |
| 512 × 3072 index query | 8 | 7.4249 | 7.7445 | 7.4234 |

These are repeat measurements. Keep the index query paired. The first
five shapes saved about 117 µs weighted by calls in both sweeps.
Over all six shapes the first sweep saved 114.7 µs for plain 64/4,
114.3 with paired read-only loads and 94.5 with 256-bit loads.
Adding shared staging to plain 64/4 cost 46.4 µs versus control.
32/4 with paired read-only loads saved 114.6 µs overall but lost
8.8 µs on index queries. The repeat put it within 0.2 µs overall
of plain 64/4. Prefer a single geometry change with ordinary loads.

Signed `fcdf5cc` opts into 64 threads with four rows per warp for
the five winning shapes. Both geometries process eight rows per CTA,
so grid sizes stay unchanged. These results do not demonstrate that
partial waves caused the earlier cost. The existing pinned dot template
supports four rows directly. Its source, MIT notice, SHA-256 and
verification rules remain unchanged. Candidate load instructions and
shared staging stay in the MIT-attributed test fixture.

## Nano-150 checkpoint

31 December 2026. Retain `fcdf5cc` as a frozen experimental control.
One RTX PRO 6000 Blackwell Max-Q, SM120a, 300 W limit, driver
620.70.10, CUDA 13.5.37 and GCC 13.3. Compile with `--fmad=false`
and `--ftz=false`. NemoChonk Nano
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`, same packed weights
and vector arithmetic as `23781de`. Ordinary greedy, one request,
no graphs or speculation. Feed 35 tokens and generate 31 including
EOS. One cold and six warm samples per arm.

| Warm metric | Before | A5 | After |
| --- | ---: | ---: | ---: |
| Median decode tok/s | 147.848 | 150.189 | 147.845 |
| Decode standard deviation | 0.049 | 0.030 | 0.031 |
| Median TTFT ms | 206.267 | 202.495 | 206.177 |
| Median total ms | 409.213 | 402.247 | 409.133 |
| Inter-token p50 ms | 6.766 | 6.656 | 6.765 |
| Inter-token p95 ms | 6.781 | 6.679 | 6.781 |
| Inter-token p99 ms | 6.789 | 6.688 | 6.794 |

The trial saved 105.49 µs per token against the mean control rate
(+1.58%). All three allocated 55,639,130,756 device bytes excluding
driver overhead. Candidate load and preparation took 156.18 and
3.11 seconds. The `status-pick` contract passed with no H2D or D2D
and one four-byte D2H and one sync per decode step. The three
teacher-forced traces matched all 36 positions against `8a6e40a`.
Invalid route, invalid greedy status, cancellation, retry, reset,
context bound, prefill/decode, callback stop and release retry passed.
Exact retrieval through EOS passed at 4096 and 8064 input tokens
(17 and 18 generated tokens). Both GPUs returned idle. Service state
was unchanged.

The private read-only snapshot `nano-150-fcdf5cc` preserves source,
build log, environment, commands, candidate binaries, control benchmark,
sweep results, traces, traffic, lifecycle, timings, retrieval and Nsight
artifacts. Verified 2629 source files and rehashed all nine external
checkpoint files against Nano-125. Only the checkpoint hashes are stored.
Signed 107-file manifest SHA-256
`af27dd85e3ff1840bf9ae24d2f85ab677b425806a26df901492bb3906a0cb193`.

### A5 warm timeline

Nsight recorded 64 threads per block for both writes, both W1 shapes
and the triplet. The grid-64 index query retained 128 threads. Across
180 warm steps the profiled rate was 149.79 tok/s. Exposed MXFP8
time fell from 1036.78 to 935.80 µs. Total profiled time fell
105.85 µs. These are elapsed activity measurements. Physical DRAM
counters remain unavailable.

| Mean µs/token | A3-spec | A5 |
| --- | ---: | ---: |
| Main only | 4663.57 | 4560.59 |
| Route only | 170.67 | 193.14 |
| Both streams | 1776.94 | 1745.78 |
| Neither | 169.91 | 175.73 |
| Total | 6781.09 | 6675.24 |

Each concurrent interval contributes to both streams below. Count
overlap only once for elapsed time.

| Operation / grid | A3-spec alone µs | A5 alone µs | A5 concurrent µs |
| --- | ---: | ---: | ---: |
| `main/ifn_band_gemv/4632` | 1543.54 | 1545.18 | 290.19 |
| `main/ifn_band_gemv/2048` | 826.14 | 826.22 | 0.00 |
| `main/ifn_mxfp8_write/384` | 582.71 | 533.68 | 0.00 |
| `main/ifn_mix_rms_pair` | 264.82 | 263.60 | 0.00 |
| `main/ifn_mix_rms` | 259.37 | 259.87 | 279.72 |
| `main/ifn_gdp_update` | 214.05 | 213.31 | 322.98 |
| `main/ifn_mxfp8_project_rows/512` | 206.15 | 195.60 | 113.43 |
| `main/ifn_head_softmax` | 176.34 | 175.32 | 0.00 |
| `main/ifn_mxfp8_project_rows/1536` | 151.78 | 111.63 | 0.00 |
| `main/ifn_band_gemv/768` | 96.86 | 96.84 | 221.05 |
| `main/ifn_mxfp8_triplet/576` | 90.17 | 88.88 | 10.29 |
| `route/ifn_spark_bf16_gemv/768` | 65.28 | 77.67 | 46.36 |
| `main/ifn_dynamic_fp8` | 71.11 | 70.09 | 76.53 |
| `route/ifn_mx4_vector_rows/48` | 58.35 | 68.11 | 315.47 |
| `main/ifn_bitonic_indices` | 47.12 | 47.07 | 0.00 |
| `main/ifn_normalize_row` | 32.80 | 31.60 | 271.61 |
| `main/ifn_gdp_convolve` | 26.62 | 26.40 | 44.08 |
| `main/ifn_sparse_groups` | 17.01 | 16.72 | 0.00 |
| `main/ifn_index_warp_scores` | 14.17 | 13.75 | 0.00 |
| `main/ifn_spark_bf16_gemv/128` | 10.97 | 12.37 | 28.54 |
| `route/ifn_parallel_topk` | 11.56 | 11.57 | 250.57 |
| `route/ifn_rms_row` | 9.77 | 10.40 | 143.65 |
| `main/ifn_sparse_status` | 9.30 | 9.31 | 0.00 |
| `route/ifn_mx4_vector_rows/64` | 8.43 | 8.61 | 443.24 |
| `route/ifn_capped_square` | 8.93 | 8.45 | 26.15 |
| `route/ifn_ordered_weighted_sum` | 8.35 | 8.34 | 89.69 |
| `main/ifn_spark_bf16_gemv/4` | 6.73 | 7.65 | 29.61 |
| `main/ifn_mxfp8_project_rows/64` | 5.98 | 6.02 | 57.75 |
| `main/ifn_argmax_parts` | 3.15 | 3.16 | 0.00 |
| `main/fill` | 3.37 | 3.03 | 0.00 |
| `main/ifn_argmax_finish` | 1.56 | 1.55 | 0.00 |
| `main/ifn_broadcast_row` | 1.35 | 1.34 | 0.00 |
| `main/d2h/4` | 0.40 | 0.40 | 0.00 |
| `route/ifn_spark_bf16_gemv/128` | 0.00 | 0.00 | 284.44 |
| `route/ifn_spark_bf16_gemv/192` | 0.00 | 0.00 | 146.21 |

Independent acceptance remains blocked. The fifth vector prediction
remains 1682. This checkpoint qualifies the measured RTX workload only.

## A6a-1 · register staging

On 31 December 2026, signed `d947073` on top of `5e883f7` used the
[Nano-150](#nano-150-checkpoint) setup and verified frozen benchmark.
Each of 256 threads holds 12 rounded entries across the ordered square
fold. The square table still indexes the original columns. Scalar-aligned
inputs use a fallback. Both single and paired kernels use 40 registers
and 17,204 shared bytes instead of 29,492 bytes. No local or stack bytes
were reported. All 64 single and paired cases and the offset check passed.
Single medians before/trial/after were 6.815/5.138/6.813 µs and paired
6.815/5.742/6.816 µs.

Ordinary warm decode measured 150.236/155.741/150.125 tok/s. TTFT
was 202.514/194.191/202.588 ms. The 36 forced positions, cancellation,
failure atomicity, release retry, traffic contract and 4096/8064 retrieval
through EOS (17/18 tokens) passed. Retain the opt-in trial. Independent
acceptance remains open.

The 180-step timeline averaged 6441.07 µs. Main alone 4305.54, route
alone 229.16, both 1730.57 and idle 175.80. Exposed paired RMS fell
263.60 → 174.49 µs and single RMS 259.87 → 164.39 µs. Grid-512
MXFP8 alone fell 195.60 → 143.17 µs as overlap grew 113.43 → 172.70 µs.

## A6a-2 · isolated fold trials

Signed `42088a0` on the same guarded RTX. Long seed, eight columns
and centered variance each matched the scalar FP32 fold on 3552 rows
before rounding, including nonfinites and halfway cases. Every arm
passed single, paired and offset checks and matched both row digests.
Each entry below is the median of seven synchronized 512-call batches
after warmup, µs per call. Controls use the A6a-1 register schedule.

| Trial | Before | Trial | After |
| --- | ---: | ---: | ---: |
| 32-group span and 128-square seed, single | 5.1718 | 4.7253 | 5.1865 |
| Same, paired | 5.6832 | 5.3795 | 5.6844 |
| Eight-column groups, single | 5.1596 | 5.1398 | 5.1581 |
| Same, paired | 5.7057 | 5.7038 | 5.6970 |
| 768-column RMS | 4.0035 | 3.8071 | 4.0028 |
| 3072-column centered variance | 17.9692 | 14.2386 | 17.9651 |

Keep eight-column groups isolated. The paired median sits within the
controls. Test the 16-column span and seed winner first.

### Connected span and seed

Signed `3feaab2` against `d947073` measured 155.815/156.294/155.873
ordinary tok/s. TTFT 194.147/193.566/194.116 ms. The same 36 trace,
lifecycle, failure, traffic and 4096/8064 retrieval checks passed.
Mean profiled latency was 6428.32 µs across 180 steps. Exposed mixed
RMS fell to 322.26 µs (165.93 paired and 156.33 single). Retain.

## A6b · GDP prologue

Signed `9329d69` separates the four unit vectors, decay and three beta
gates onto lanes 0–7. The 16-column span control bracket measured
156.276/156.359/156.222 tok/s and 193.577/193.451/193.594 ms TTFT.
All 36 positions, lifecycle, traffic and both retrieval tests passed.
Retain as a small change. Profiled median 6420.47 µs. A 19.738 ms
interval raised the 180-step mean to 6495.15 µs (249.93 µs idle).
GDP update alone fell 212.36 → 203.51 µs. Preserve the entire capture.

### Head-local GDP fusion rejected

Signed `8405f18` ran between two `9329d69` controls on the same
SM120a host and Nano-150 workload. The opt-in kernel gathers 704
channels per head, publishes convolution values only for an observer
and retains both history and state finite checks. The independent
fault fixture matched all 21 sticky scan controls. All 36 forced
positions, greedy comparisons, cancellation, retry, callback and
release checks passed. Traffic remained one four-byte D2H and one
sync per decode step with no H2D or D2D. Device allocation stayed
at 55,639,130,756 bytes.

| Warm metric | Before | Fused | After |
| --- | ---: | ---: | ---: |
| Decode tok/s | 156.277 | 154.418 | 156.344 |
| Decode SD | 0.032 | 0.045 | 0.048 |
| Median TTFT ms | 193.527 | 196.274 | 193.497 |
| Median total ms | 385.519 | 390.591 | 385.407 |
| Inter-token p99 ms | 6.425 | 6.503 | 6.418 |

The decode rate lost to both controls, adding 78.41 µs/token relative
to their mean rate. Stop at the timing gate. No fused timeline or
long retrieval was collected. The retained prologue timeline shows
25.09 µs alone and 41.89 µs concurrent for convolution, 203.51 and
313.26 µs for update. Both update images report 255 registers/thread.
Fusion increases block size from 64 to 256, shared bytes from 36,372
to 39,188 and leaves only two warps doing recurrence after convolution.
These resource changes merit investigation but do not establish cause.
Keep `9329d69` as the performance control. No graph trial started.

### A4b two-parity replay stopped at attribution

Signed `d98a7cd` enables the separate `gp-gr-` trial on the prologue
control. The rejected GDP fusion stays disabled. On the RTX PRO 6000
Blackwell Max-Q, CUDA 13.5 SM120a, ordinary Nano-150 workload, the
six warm requests per run gave these medians and pooled p99 values.

| Metric | Before 9329d69 | Replay | After 9329d69 |
| --- | ---: | ---: | ---: |
| Decode tok/s | 156.358 | 158.438 | 156.306 |
| Decode SD | 0.025 | 0.037 | 0.035 |
| TTFT ms | 193.517 | 193.648 | 193.541 |
| Total ms | 385.400 | 383.022 | 385.506 |
| Inter-token p99 ms | 6.430 | 6.354 | 6.423 |

The trial patches 24 sparse kernel nodes before launch. The input
kernel stages token and position in logit scratch. Prefill including
the first selection stays eager. Replay polls before dispatch and
before publication. Cancellation during a graph waits for the step
fence. The 36 eager observer positions matched bytewise and both
graphs reproduced the corresponding greedy IDs. This does not compare
every graph intermediate. Poisoned GDP state, reset, cancellation,
retry, close and executor checks passed. The owner reported
55,639,130,756 device bytes, excluding driver graph overhead.
Each decode had one 4-byte D2H and one sync, zero H2D and D2D.

Nsight node tracing with `--cuda-graph-trace=node` exposed one context,
eager streams 13/14 and graph IDs 2 and 5 on 15/16 and 17/18 respectively.
Each graph had 105 launches with 406 and 330 distinct kernel nodes on
its two streams. The existing `nano_timeline.py` two-stream check
rejected the trace. Keep the original gate and retain `9329d69`.
No 4096/8064 retrieval ran. Sparse transitions beyond the short
workload remain unverified.

Diagnostic only, using the existing selection marks and excluding
request boundaries, sweep kernel, memset and copy start/end events
across the 180 warm decode intervals. Mean 6429.52 µs comprised
4370.88 µs singly active, 1835.99 µs overlapping and 222.65 µs idle.
The largest singly active times were GDP input 1545.53 µs, vocabulary
817.26 µs and MXFP8 writes 530.50 µs. This does not validate logical
fork/join ordering. A separate graph profile would need to verify
each launch and both dependency paths independently of physical stream
assignment, and count the graph launch API once per replay.

### A4b retained after graph attribution and retrieval

Signed analyzer `1cebe3d` with `--graph` verified the saved node export
for `d98a7cd`. Both alternating graphs ran 105 times. Each launch had
24 sparse parameter updates and 28 routed sequences bounded by the
paired read and consuming write. Physical streams swap logical roles
between joins. The eager profile still rejects this export.

Of 222.65 µs idle per warm step, 107.07 µs was inside the graph and
115.59 µs outside. Parameter get/set APIs occupied 84.14 µs of the
outside interval under node tracing. These measurements include
profiler overhead and do not predict untraced parameter cost.
Guarded exact retrieval passed at 4096 and 8064 tokens (17 and 18
generated). Retain the opt-in A4b control at 158.44 tok/s for
matched trials. Independent numerical acceptance remains open.

### A5b isolated packed BF16 sweep, no promotion

Signed `a27c743`, target `.build/nano-band-sweep`, CUDA 13.5 SM120a
on the same guarded RTX. Three runs each measured 73 cases including
surrounding controls. Each cell below is the median across runs of
seven CUDA event samples, six repetitions per sample, in µs for 32
launches plus reduction for vocabulary. Synthetic packed groups
include one aligned raw exception per 32. GDP inputs cycle four
matrices, outputs cycle 32, vocabulary spans 32 distinct 8192-row
tiles. These timings exclude the connected decoder and graph overlap.

| Shape | Before | One-row uint4 | Best multi-row | After |
|---|---:|---:|---:|---:|
| GDP 18528 × 3072 | 1768.133 | 1769.712 | 1780.971 | 1779.872 |
| Vocabulary 262144 × 3072 | 844.203 | 844.992 | 845.365 | 844.000 |
| GDP write 3072 × 1536 | 204.016 | 206.075 | 214.411 | 203.675 |

The fastest multi-row cases used two rows per warp, scalar exception
loads, full unrolling and 64/128/128 threads respectively. Four-row
variants also lost. The fastest fused vocabulary pick (two rows,
128 threads, unroll four, scalar) took 871.643 µs including the final
reduction. Projection and residual comparisons were bitwise. Fused
selection compared IDs against the split reduction. Separate zero-tie,
nonfinite and sticky-status controls passed. No variant beat both
controls. Stop before connected qualification and keep A4b unchanged.

## Track A checkpoint

1 January 2027. Freeze signed `d54cbf3` (A4b-2) as the experimental
SM120a ordinary vector control. Use `NANO_FIXED_TRIAL` in
`mk/qualification.mk` with the Nano-150 checkpoint, hardware and
workload above. One RTX PRO 6000 Blackwell Max-Q, batch one, no
speculation, no additional quantization. Compare to the same signed
`d98a7cd` benchmark before and after the trial. One cold request and
six warm requests per arm, 35 input tokens and 31 generated.

| Warm metric | Before | A4b-2 | After |
|---|---:|---:|---:|
| Median decode tok/s | 158.390 | 159.252 | 158.450 |
| Decode SD | 0.062 | 0.070 | 0.058 |
| Median TTFT ms | 193.673 | 193.739 | 193.724 |
| Median total ms | 383.078 | 382.124 | 383.074 |
| Inter-token p50 ms | 6.311 | 6.282 | 6.310 |
| Inter-token p95 ms | 6.335 | 6.308 | 6.342 |
| Inter-token p99 ms | 6.354 | 6.313 | 6.346 |

The measured improvement was 0.525% (32.97 µs/token) against the
mean control rate. TTFT increased by 0.016–0.067 ms. One input
kernel stages token, position, visible length and bitonic span in
16 bytes of idle logit storage. Replay uses a fixed 256-block
grid-stride indexer, a bounded comparator network using the
attributed spark.cu ordering, and a device-selected attention
path at the 128-key boundary. The two GDP banks, eager prefill,
observer and full-logit paths retain their existing roles.

Nsight Systems 2026.5.2 node tracing with `nano_timeline.py --graph
--fixed` and the A4b schedule flags verified 210 launches across both
parities, 5880 fork/join windows and zero kernel parameter get/set
APIs. Warm mean over 180 intervals was 6314.97 µs. Main alone used
4179.20 µs, routing alone 166.96 µs and overlap 1840.52 µs. Compared
to the earlier A4b capture, inter-launch idle fell from 115.59 to
22.68 µs and intra-graph idle from 107.07 to 105.61 µs. The traced
84.14 µs of A4b parameter APIs overstates the unprofiled net saving.
The trial also changes sparse execution, so it cannot isolate the
cost of the host calls alone.

The fixed grid matched eager attention outputs bitwise and CPU
selection IDs on all 17 synthetic lengths through 8192. The connected
run reproduced 36/36 eager observer traces and 36/36 graph greedy
IDs. Cancellation, reset, invalid-state rejection, retry, callback
stop and teardown passed. Each decode had zero H2D and D2D copies,
one four-byte D2H and one sync. Reported allocation stayed at
55,639,130,756 bytes excluding driver overhead. Exact retrieval
passed at 4096 and 8064 (17 and 18 generated tokens). These gates
establish regression equivalence for the sampled workload only.
Independent numerical acceptance remains open.

The private read-only snapshot `track-a-d54cbf3` includes the signed
revision's source archive, binaries, build and run records, control,
traces, timing, retrieval and profile. Verified 2633 source files and
all nine external checkpoint hashes against Nano-150. Weights remain
external. Signed 37-file manifest SHA-256
`1f9b3218ad7b4c6a2798fe69fb3d2c1ca75581b2bd20a0422315d36889fd5d53`.
