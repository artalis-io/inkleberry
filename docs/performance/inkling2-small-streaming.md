# Small expert working sets

The [control](inkling2-small-results.md) uses lazy RAM backing,
bounded page locking and independent GPU LRUs with a free-space guard.
A RAM miss reads original tensor slices from the checkpoint. Linux
may supply them from page cache. A VRAM miss need not imply storage I/O.
Establish distinct demand from cold RAM misses without evictions,
removing the two extra host scalars for each NVFP4 expert as in
[the prefill analyzer](../../tools/analyze_small_prefill.py).

| Positions | Distinct experts GPU0 / GPU1 | Distinct GiB | Upload GiB per repeat | Optimistic repeat floor GiB |
|---:|---|---:|---:|---:|
| 2,048 | 6,087 / 6,395 | 237.98 | 237.98 | 83.98 |
| 4,096 | 6,481 / 6,892 | 254.57 | 254.57 | 100.57 |
| 8,192 | 6,760 / 7,255 | 266.62 | 266.62 | 112.62 |

The floor subtracts the full 154 GiB budget, assuming perfect protection
and placement and ignoring staging space. LRU scans the whole model in
the same order three times. No extra load within each cold pass is
needed. No net payload is saved on the repeat. A new request cannot
know its future expert set. Even perfect repeat placement could save
at most 154/53.6 = 2.87 s at fully pinned single-link speeds for this
traffic model. The first scan cannot recover that benefit. Avoid the
assumption that a larger cache alone will resolve the prefill gap.

The 350.26 GiB expert set fits a 352 GiB host budget by payload. These
shorter traces have yet to demonstrate full residency. The entire model
cannot reside in 192 GB VRAM at its original precision. The actual host
pin limit is much lower than the checkpoint size. Retain the bounded
SSD fallback and measure page faults and process I/O, including on warm
runs. Any policy change must survive unseen prompts and transitions
without hurting decode residency. LRU remains the default.

## Split expert placement on the captured 8K prompts

Replay all 384 windows per input, 8,192 picks each, with one byte-bounded
LRU per GPU. Each prompt begins with empty expert caches. Use 75,776
and 81,920 MiB caps and the exact device payload per expert. The replay
uses payload budgets only. It cannot predict allocator fragmentation
or reserve-triggered evictions. For the 24/24 control it reproduces the
observed upload bytes exactly on both devices in all three repetitions
of each prompt. The NVFP4 denominators stay on the host.

| Prompt | Policy | Uploaded GiB GPU0 / GPU1 | Sum of larger upload per window GiB | Larger pick count per window, summed / total | Extra peer GiB |
|---|---|---:|---:|---:|---:|
| C | Layer | 112.79 / 153.83 | 266.62 | 100% | 0 |
| C | Stripe | 133.27 / 133.35 | 142.59 | 55.54% | 33.35 |
| C | Balanced | 133.08 / 133.54 | 140.61 | 50.96% | 33.82 |
| Hungarian | Layer | 111.64 / 146.30 | 257.94 | 100% | 0 |
| Hungarian | Stripe | 128.73 / 129.21 | 138.39 | 55.59% | 34.30 |
| Hungarian | Balanced | 128.86 / 129.08 | 138.65 | 54.97% | 33.10 |

Stripe assigns expert ID modulo two. Balanced ranks each layer's
experts by C-prompt pick count and assigns each consecutive pair
to opposite devices, heavier first to the less loaded side. Both use
192 experts per device per layer. Freeze the map before evaluating the
Hungarian input. Development and held-out are generated continuation
prompts from the [campaign tool](../../tools/benchmark_small_campaign.py).
They do not represent a production workload distribution.

The larger upload column gives a hypothetical byte cost with independent
equal-speed links and a barrier per window. It does not measure overlap.
At 53.55 GiB/s per fully pinned link the Hungarian stripe would need
at least 2.58 s versus 4.82 s for the layer control under those assumptions.
Only about 60 GiB may be pinned in this campaign. The earlier profile
found substantial asymmetry in pageable transfers. No policy removes
any bytes of H2D demand in this replay. Peer payload counts the full
FP32 input per split window plus one vector per returned expert pick.
It excludes metadata and the existing trunk handoff. For the isolated
CUDA timings and scope see [profiling](inkling2-small-profiling.md).

## Does the placement gain survive checkpoint uploads?

The [resident replay](inkling2-small-profiling.md#resident-results-and-decision)
left a cost unmeasured. PCIe carries both remote slot contributions
and the original weights for expert misses. Test first-use transfers
within the same timing interval on core-1, with no change to the model
executor, checkpoint precision, layer split, production ABI or Mini.

### Reproduction

The unprofiled transfer experiment used `10da8d6`. The two-device
fixture adds a [verified checkpoint wrapper](../../test/inkling2_small_placement_stream.py).
Use the existing model and receipt from the [ledger](inkling2-small-results.md),
and the `ep1/inputs` files from the same route capture. Inputs must
contain all 384 recorded windows for one 8K prompt. Under the exclusive
reservation run from an empty output directory with source and tool
paths available, using the existing GPU and health guards.

```bash
nvcc -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS -std=c++20 -O3 \
    --Werror all-warnings --fmad=false -gencode arch=compute_120a,code=sm_120a \
    -Itest -Icuda -Isrc test/inkling2_small_placement.cu cuda/kernels_gemv.cu -o placement
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1"
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
for suite in dev held; do
    for gpu in "$GPU0" "$GPU1"; do
        INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py "$LD_LIBRARY_PATH" /bin/true
    done
    [[ $(ulimit -l) = unlimited || $(ulimit -l) -ge 12582912 ]]
    awk '/MemAvailable:/ {exit !($2 >= 67108864)}' /proc/meminfo
    /usr/bin/time -v -o "$suite.time" timeout 1200 python3 -B \
        test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" ./placement \
        "inputs/$suite.txt" inputs/stripe.map inputs/balanced.map "$suite.csv" 2>"$suite.log"
done
python3 -B tools/summarize_small_placement.py dev.csv held.csv
```

Raw directory `ep3` includes the scripts, CSVs, logs and process
receipts. CUDA executable SHA-256
`197846f80a3cccbfad84fbd579194e404797709907130d06c3a858e011688995`.

### Scope

Verify the pinned checkpoint receipt before deriving extents and check
identity again before publishing the CSV. Use one portable pinned buffer
of 12,612,796,416 bytes (11.75 GiB), sized for the largest MXFP8 layer.
Read all four matrices and scale arrays for each layer (two weights
and two scales). Obtain NVFP4 outer factors from the corresponding
expert amax and layer denominators. Each GPU has the same scratch and
synthetic initial bank allocations as the previous replay. Upload
every requested expert on its first appearance per layer, policy and
pass. Reuse it for later windows in that layer. Each GPU queues its
assigned slices on the stream that will consume them. Both streams
finish before the pinned buffer is reused. There is no lookahead into
later windows. The real 24/24 control uploaded the same byte volume
on every pass of these prompts.

The clock covers the H2D calls, GPU execution, peer transfers, packing,
synchronization and ordered combination. It excludes filesystem reads,
host allocation, expert ID grouping, descriptor setup and output checks.
Inputs and coefficients for the timed experiment are synthetic.
All repetitions for a layer finish before loading the next layer.
Each sample sums the corresponding pass over 48 layers. It does
not measure continuous request latency. The control here also benefits
from fully pinned per-layer backing. The full model uses a mixture
of pageable and pinned weights. These costs cannot be substituted
directly into its TTFT.

### Timed results

One warm-up and six measured repetitions per layer. Percentiles pool
the 2,304 timed windows for each policy. Intervals use the paired
bootstrap on complete sums described for the resident replay. Narrow
intervals reflect trial variation on a fixed input only.

| Input | Placement | Seconds median [range] | Relative speed [interval] | Window p50 / p95 / p99 ms |
|---|---|---:|---:|---:|
| C | Layer | 25.147 [25.118, 25.164] | 1 | 48.62 / 127.10 / 225.62 |
| C | Stripe | 14.042 [14.026, 14.046] | 1.791 [1.789, 1.793] | 27.91 / 70.33 / 117.72 |
| C | Balanced | 13.230 [13.219, 13.241] | 1.901 [1.898, 1.903] | 25.42 / 67.45 / 115.70 |
| Hungarian | Layer | 24.917 [24.899, 24.934] | 1 | 48.86 / 122.07 / 197.64 |
| Hungarian | Stripe | 13.867 [13.861, 13.871] | 1.797 [1.796, 1.798] | 28.06 / 66.26 / 103.05 |
| Hungarian | Balanced | 13.845 [13.838, 13.849] | 1.800 [1.799, 1.800] | 27.22 / 65.84 / 102.74 |

All 5,376 three-way comparisons including warm-ups matched bytewise.
The Hungarian trained-map advantage over stripe is 0.16%. There is
little reason to distribute or update a workload-specific map yet.
The two inputs do not establish how the placement behaves on decode
or with other simultaneous users.

Each process read 350.26 GiB of expert tensors once. Time in layer
reads was 72.37 s on C and 26.94 s on Hungarian. GNU time reported
331,065,728 and zero filesystem input blocks respectively (about
157.86 and zero GiB of process-attributed block reads using 512-byte
units). This is consistent with different Linux page-cache states.
It does not establish a disk bandwidth or a guaranteed zero-I/O
production regime. Peak process RSS 12.13 and 12.14 GiB, sampled GPU
usage 19,722 / 19,746 MiB. These are isolated replay footprints.

### Independent transfer accounting

Repeat only the held-out workload under Nsight Systems with
`4bef3a4`. Add `-DIFN_SMALL_PLACEMENT_PROFILE` to the build above
and name the executable `profile`. This selects one diagnostic pass
and adds NVTX ranges around each timed section. Keep the same
reservation, environment and guards. See `ep3/trace.sh` and
`ep3/tracebuild.sh`. The latter uses an identical source named
`test/profile.cu` in the scratch checkout.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --output="$PWD/stream" \
    python3 -B test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" \
    ./profile inputs/held.txt inputs/stripe.map inputs/balanced.map trace.csv
nsys export --type sqlite --output stream.sqlite stream.nsys-rep
python3 -B tools/summarize_small_placement.py stream.sqlite >overlap.json
```

| Seconds in 384 marked windows | Layer | Stripe | Balanced |
|---|---:|---:|---:|
| Elapsed | 25.118 | 14.020 | 14.009 |
| At least one GPU active | 25.080 | 14.008 | 13.999 |
| Both GPUs active | 0 | 11.379 | 11.297 |
| Kernels active on either / both | 20.213 / 0 | 11.182 / 8.655 | 11.259 / 8.509 |
| H2D active on either / both | 4.867 / 0 | 2.791 / 2.220 | 2.791 / 2.219 |
| GiB/s during H2D activity | 53.00 | 92.42 | 92.40 |

Device activity includes kernels and copies. Each category uses
interval unions and intersections. Rows overlap and cannot be summed.
The denominator for H2D bandwidth is time with at least one upload in
flight. Both devices did work during 81.2% of the stripe interval.

All three profiles uploaded exactly 276,958,973,952 bytes. The
per-device bytes agree with the placement replay for every policy.
Measured peer traffic was 0 / 36,826,951,680 / 35,538,149,376 bytes,
also matching the model exactly. Simultaneous weight transfer on
separate devices recovered much of the second link's capacity, even
with the extra peer handoff inside these ranges. There is no evidence
here that uploads and computation overlap effectively on the same
device. Each stream still issues its own weight copies before using
those experts.

### Full-model activation replay

At `4bef3a4` we repeated the Hungarian 8,192-token holdout on core-1
with the 24/24 model and captured the first pass. Add
`-DIFN_SMALL_CAPTURE_MOE` to the expert-channel test library build
(`ep4/capturebuild.sh`). Build the unprofiled placement executable as
above. Keep the same reservation, memory checks and checkpoint paths
as the timed trial. The full script, logs and CSV are in sibling
directory `ep4` under the same campaign root.

```bash
umask 077
export CUDA=$PWD/capture.so
INKLEBERRY_SMALL_CAPTURE_MOE=1 SUITE=held OUT=$PWD/capture LENGTH=8192 \
    bash tools/benchmark_small_campaign.sh extended
cmp capture/long8192/prompt-0.jsonl ../ep1/cap-held/long8192/prompt-0.jsonl
python3 -B test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" \
    ./placement inputs/held.txt inputs/stripe.map inputs/balanced.map \
    held.csv --capture capture/long8192/experts.bin
```

All three capture runs reproduced the prior predicted token and
logits SHA-256 `0ff8021121482d5a371547911e88dd339aa64ad416fe0cad857e52d03f92a2cd`.
The first route trace matched byte for byte. The 14,520,683,520-byte
private capture stayed outside Git (SHA-256
`9e7d532b08a8dc9b4eae1c522db75549f131889dc88a0c42f565d0c0602dc8f3`).

Replay used the original activations, expert IDs, coefficients and
checkpoint weights. Layer, stripe and balanced each matched the
ordered expert sums before convolution bit for bit across 48 layers
× 8 windows × 1,024 rows × 4,608 channels. The CSV contains each
window and policy exactly once, for 1,152 successful checks and
1,811,939,328 FP32 values per policy. This is a one-pass equivalence
test against the running implementation. Capture overhead excludes
these runs from performance comparisons.

**Decision for review.** Test even/odd expert placement in live Small
prefill under one execution owner. The trained map added little on
the holdout. Keep the 24/24 path as a selectable control, preserve LRU
and ordered reduction, and leave decode, MTP and Mini unchanged.
The measured expert-stage gain includes direct uploads from a pinned
layer. Integration must measure bounded staging, competition with
live cache allocations, end-to-end TTFT and the effect on subsequent
decode. No full-model speedup has yet been measured for this placement.

## The transition from striped prefill to layer-owned decode

A prefill speedup can make the first decode step slower. The current
24/24 decode path needs the selected weights on the layer owner.
After even/odd prefill about half of the survivors may be on its peer.
Before moving any live cache, replay this transition at `655a56b`.

```bash
python3 -B tools/replay_small_placement.py \
    "$RAW/ep1/cap-dev/long8192/prompt-0.jsonl" \
    "$RAW/ep1/cap-held/long8192/prompt-0.jsonl" switch --handoff
```

Raw outputs are `ep1/switch/{dev,held}-handoff.json` in the
[controller archive](inkling2-small-results.md#reproduction).
Reserve the first seven windows per layer for a 7,168-row cold
prefill and replay the final 1,024 rows in token-major order.
This uses the fixed router trace of a teacher-forced prompt.
It estimates cache traffic, without claiming agreement between
prefill and generated decode routes. Prefix uploads total 264.65
GiB for C and 255.21 GiB for Hungarian in both placements.

Each branch starts from a copy of the exact same prefill LRUs for
that placement, capped at 74 and 80 GiB of expert payload. Per step
charge the device payload on each miss. The activation transfer
model charges one FP32 input per split layer plus one returned FP32
vector per remote pick. Model metadata and layer handoffs are excluded.
No cache is flushed. The alternatives after stripe prefill are

- **Layer** loads from host on a local miss, ignoring peer copies.
- **Migrate** moves a peer hit to the layer owner, then drops the source.
- **Borrow** runs a peer hit where it resides, loading new misses on
  the layer owner.
- **Stripe** retains even/odd execution for misses as well as hits.

| Prompt | Prefill → decode | Host GiB first step | Host GiB first 128 | Host GiB all 1,024 | Peer GiB all 1,024 |
|---|---|---:|---:|---:|---:|
| C | Layer → layer | 2.95 | 88.66 | 284.67 | 0 |
| C | Stripe → layer | 5.49 | 118.14 | 316.06 | 0 |
| C | Stripe → migrate | 3.29 | 89.66 | 286.23 | 29.82 |
| C | Stripe → borrow | 3.29 | 93.74 | 272.33 | 1.30 |
| C | Stripe → stripe | 3.22 | 89.89 | 254.59 | 4.17 |
| Hungarian | Layer → layer | 2.80 | 78.62 | 192.69 | 0 |
| Hungarian | Stripe → layer | 5.37 | 106.80 | 224.34 | 0 |
| Hungarian | Stripe → migrate | 3.02 | 80.72 | 196.39 | 27.95 |
| Hungarian | Stripe → borrow | 3.02 | 80.86 | 200.65 | 1.83 |
| Hungarian | Stripe → stripe | 2.97 | 80.57 | 189.22 | 4.28 |

The simple switch adds 28–30 GiB of host reads by step 128. For
Hungarian its extra 2.56 GiB in the first step alone would occupy
one 53.55 GiB/s link for about 48 ms. A peer migration shifts most
of the traffic to another link. Borrowing and continuing stripes
reduce the byte count but introduce small cross-device operations
at many layers. Their latency needs direct measurement. Compare
first-to-second-token delay as well as TTFT during integration.
