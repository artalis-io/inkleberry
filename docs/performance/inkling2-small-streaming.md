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

## Pageable backing and bounded double buffering

**Question.** Does striping still help when the source layer is
pageable? Can a small pinned staging pool recover the original
fully pinned speed? This is a separate CUDA replay in commit
`b9506fa`. No change to production, LRU or checkpoint arithmetic.

Use the same [verified checkpoint wrapper](#does-the-placement-gain-survive-checkpoint-uploads)
and inputs as `ep3`, from the checkout root. The [campaign archive](inkling2-small-results.md#reproduction)
directory `hoststage1` contains `run.sh`, `check.sh`, `run-timed.sh`,
`timed.sh`, `trace.sh`, the build commands, logs, CSVs and Nsight
capture. Run under the same reservation, UUID checks and health
guards. The new compile flag changes arm 2 to the **same stripe map**
with explicit staging. The previous balanced map file is checked for
validity by the harness and ignored for this arm. The CSV header
distinguishes the two experiments.

```bash
export OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
flags=(-DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS -DIFN_SMALL_PLACEMENT_STAGING
       -Xcompiler=-fopenmp -std=c++20 -O3 --Werror all-warnings --fmad=false
       -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc
       test/inkling2_small_placement.cu cuda/kernels_gemv.cu)
/usr/local/cuda-13.5/bin/nvcc "${flags[@]}" -o placement
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_PLACEMENT_PROFILE "${flags[@]}" -o profile
for suite in dev held; do
    taskset -c 16-23 python3 -B test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" \
        ./placement "inputs/$suite.txt" inputs/stripe.map inputs/balanced.map "timed-$suite.csv"
done
python3 -B tools/summarize_small_placement.py timed-dev.csv timed-held.csv
```

Binary SHA-256 `65f23a0df0e1c2224d0d4b01548cdda63c7496df13052625db6c53f29fb894be`.
The capture check ran first with the extra `--capture` argument as
in `ep4`. Every first-use destination was poisoned before each policy
to expose stale weights. The 1,152 full-window checks matched the
captured activations, covering 1,811,939,328 FP32 values per policy.
The two timed panels use the same real weights, recorded routes
and synthetic inputs as `ep3`. Each arm had one warm-up and six
measurements per layer, rotating order within each window. Checkpoint
reads, grouping, descriptor setup and checking remain outside the
timer. Host copies to staging, waiting for slots and all CUDA
execution inside the window are included.

The host holds one pageable layer, at most 11.75 GiB. Each device
has two portable pinned slots of four MXFP8 experts each, totaling
525,533,184 bytes (501.19 MiB) across both cards. All arms reserve
the same slots. Eight CPU threads copy disjoint 64 KiB pieces. One
owner queues the original four DMA slices per expert, alternating
cards after each group of four. A CUDA event protects reuse of each
slot. The two streams drain before the next window.

| Prompt | Placement / source | Median sweep s [min, max] | Speedup vs layer [95%] | Window p50 / p95 / p99 ms |
|---|---|---:|---:|---:|
| C | Layer / pageable | 30.986 [30.973, 30.992] | 1 | 50.0 / 234.0 / 390.4 |
| C | Stripe / pageable | 22.408 [22.400, 22.411] | 1.383 [1.3826, 1.3830] | 31.8 / 214.3 / 349.3 |
| C | Stripe / staged | 25.150 [25.119, 25.210] | 1.232 [1.2301, 1.2333] | 33.5 / 253.6 / 434.2 |
| Hungarian | Layer / pageable | 30.483 [30.466, 30.495] | 1 | 49.8 / 223.8 / 333.4 |
| Hungarian | Stripe / pageable | 22.194 [22.191, 22.198] | 1.374 [1.3731, 1.3740] | 32.1 / 206.5 / 295.7 |
| Hungarian | Stripe / staged | 24.777 [24.757, 24.787] | 1.230 [1.2300, 1.2310] | 34.0 / 242.0 / 362.0 |

Paired bootstrap on six 384-window sums, 10,000 resamples, seed 127.
Window percentiles pool the 2,304 measured windows per arm. These
are expert-stage times and exclude all other model operations. Direct
striping saved 8.58 s and 8.29 s respectively. Staging made the stripe
arm slower on both inputs. Direct time divided by staged time was
0.891 [0.8896, 0.8918] and 0.896 [0.8956, 0.8963]. Reject this
specific host-copy strategy. Keep the experiment in the test fixture.

### Why bounded staging lost

Under the same guards and environment, use the profile build from
the preceding section. One held-out diagnostic pass with NVTX ranges
around synchronized windows, including all staging work.

```bash
taskset -c 16-23 nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    --output=stream python3 -B test/inkling2_small_placement_stream.py \
    "$MODEL" "$VERIFIED" ./profile inputs/held.txt inputs/stripe.map inputs/balanced.map trace.csv
nsys export --type sqlite --output stream.sqlite stream.nsys-rep
python3 -B tools/summarize_small_placement.py stream.sqlite >overlap.json
```

| Duration in seconds | Layer | Stripe | Staged stripe |
|---|---:|---:|---:|
| Window wall sum | 30.715 | 22.341 | 25.071 |
| Any device activity | 28.965 | 20.594 | 16.092 |
| Neither GPU active in ranges | 1.750 | 1.746 | 8.979 |
| Simultaneous kernels | 0 | 8.626 | 8.455 |
| Kernel union | 19.613 | 10.884 | 10.988 |
| Upload union | 9.352 | 9.322 | 4.946 |
| Simultaneous uploads | 0 | 0 | 0.014 |

All arms transferred 276,958,973,952 weight bytes from RAM. Both
stripe arms returned the same contributions and transferred exactly
36,826,951,680 peer bytes. Device activity includes peer copies. Only
the active union and neither-active interval sum to wall time.
Pageable striping benefited from concurrent kernels while uploads
remained serialized. Explicit staging recovered 4.38 seconds of
upload activity but added 7.23 seconds with neither device active
inside the ranges. The shared CPU team fills one slot at a time
and queues only 14 ms of simultaneous H2D across the sweep. The
trace does not assign individual idle gaps to specific CPU routines.
The fully pinned result above is an optimistic transfer case. Use
the pageable stripe result when planning the conservative trial.

## Two concurrent pageable uploads on core-1

The previous trace showed no simultaneous uploads from a single
submitter. At `de65e16eb0822dfb489e7d285cf44690ee4ff343` the third arm
keeps the stripe map and four DMA slices per expert. Two OpenMP threads
each select their own GPU and submit its misses to its stream. They
join before the same peer exchange, projections and ordered sum.
This isolates submission concurrency from changes in arithmetic,
placement and application-managed pinning.

Raw [campaign directories](inkling2-small-results.md#reproduction)
are `parallel1` and `parallelprof1`. Each contains its exact `run.sh`.
Use the same GPU guards, checkpoint receipt and `ep4/inputs` as above.
The timing binary SHA-256 was
`bf741fca4c9969c0aff05934625658b74c874e9b0200c45de2b9ff46bc014f73`.
Reproduce in Bash with the campaign environment and CUDA 13.5.

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
flags=(-DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS
       -DIFN_SMALL_PLACEMENT_CONCURRENT -Xcompiler=-fopenmp -std=c++20
       -O3 --Werror all-warnings --fmad=false -gencode arch=compute_120a,code=sm_120a
       -Itest -Icuda -Isrc test/inkling2_small_placement.cu cuda/kernels_gemv.cu)
nvcc "${flags[@]}" -o placement
nvcc -DIFN_SMALL_PLACEMENT_PROFILE "${flags[@]}" -o profile
replay() {
    taskset -c 16-23 python3 -B test/inkling2_small_placement_stream.py \
        "$MODEL" "$VERIFIED" ./placement "inputs/$1.txt" inputs/stripe.map \
        inputs/balanced.map "$2.csv" "${@:3}"
}
replay held check --capture ../ep4/capture/long8192/experts.bin
replay dev dev
replay held held
python3 -B tools/summarize_small_placement.py dev.csv held.csv
# Run the Nsight commands in the preceding section using this profile binary.
```

All three arms matched every captured Hungarian FP32 expert sum
bitwise, 384 windows × 1,024 positions × 4,608 channels per arm.
Miss slots were poisoned before each check. Timing used checkpoint
weights, recorded routes and seeded fixture inputs with exact output
agreement between arms. Each layer runs one warmup and six measured
passes through eight windows. First-use tracking resets each pass.
Policy order rotates. Timed work excludes file reads, input and
descriptor preparation, output readback and comparisons. Each process
held a single pageable layer with no explicit pinned slots. Peak RSS
was 12.14 GiB on each prompt. All arms share the
same preallocated device buffers.

| 8K prompt | Placement and submitters | Median sweep s [min, max] | Speedup vs layer [95%] | Window p50 / p95 / p99 ms |
|---|---|---:|---:|---:|
| C | Layer, one | 31.000 [30.989, 31.015] | 1 | 50.0 / 233.4 / 392.2 |
| C | Stripe, one | 22.434 [22.431, 22.444] | 1.382 [1.3814, 1.3824] | 31.7 / 214.3 / 350.5 |
| C | Stripe, two | 21.303 [21.296, 21.311] | 1.455 [1.4548, 1.4556] | 31.2 / 193.6 / 326.7 |
| Hungarian | Layer, one | 30.400 [30.380, 30.428] | 1 | 49.7 / 222.2 / 331.3 |
| Hungarian | Stripe, one | 22.120 [22.106, 22.133] | 1.374 [1.3735, 1.3751] | 32.0 / 204.9 / 293.9 |
| Hungarian | Stripe, two | 21.032 [21.029, 21.039] | 1.445 [1.4449, 1.4463] | 31.7 / 185.1 / 273.7 |

The second submitter improved expert-stage throughput over one
striped submitter by 1.0531× [1.0530, 1.0533] and 1.0518×
[1.0510, 1.0522]. Same paired bootstrap as above. Intervals describe
repeatability within each prompt. The 48 first windows (window index
modulo eight equals zero) accounted for 82.1% and 77.0% of upload
bytes by first-use expert size. Their median summed durations fell
from 10.718 to 9.761 seconds and 9.864 to 8.982 seconds.

### What changed on the critical path

The single Hungarian diagnostic sweep in `parallelprof1/overlap.json`
used the same ranges as the staging trial. All arms uploaded exactly
276,958,973,952 weight bytes. Both striped arms sent 138,218,213,376
to GPU 0 and 138,740,760,576 to GPU 1 and exchanged 36,826,951,680
peer bytes. The layer arm exchanged zero peer bytes.

| Duration in seconds | Layer | Stripe, one | Stripe, two |
|---|---:|---:|---:|
| Window wall sum | 30.786 | 22.397 | 21.278 |
| Any device activity | 29.048 | 20.654 | 20.891 |
| Neither GPU active in ranges | 1.738 | 1.743 | 0.387 |
| Both GPUs active | 0 | 8.819 | 15.065 |
| Kernel union | 19.686 | 10.904 | 10.885 |
| Simultaneous kernels | 0 | 8.639 | 8.610 |
| Upload union | 9.362 | 9.365 | 9.610 |
| Simultaneous uploads | 0 | 0 | 6.283 |

Only the active union and neither-active times partition the wall
interval. Concurrent submission removed 1.356 s of gaps while the
active union grew 0.237 s. The same bytes divided by the union of
active upload intervals gave 27.54 and 26.84 GiB/s respectively.
The two streams clearly overlap, yet achieve no aggregate bandwidth
gain on this pageable source. This trace cannot distinguish driver
staging costs from contention for host memory.

**Decision.** Retain as an isolated comparison. Two submitters
consistently improve the striped replay, but even eliminating every
remaining idle interval would save under 2% here. Prioritize a
review of expert ownership and direct transfers from already pinned
cache entries before adding submission threads to the runtime. An
integrated trial must account for placement changes, metadata,
miss handling, and contention with concurrent requests. These
sweep times cannot establish whole-model TTFT or decode throughput.

## How much B=4 upload traffic can fixed pins cover?

The [turnover capture](inkling2-small-batching.md#joint-execution-on-fresh-histories)
contains 28 independent prompts with 128 greedy outputs each. Replay
the first four to populate both device caches and train one static
set of host sources. Score the next six cohorts without changing
that trained set. There are 6 × 4 × 127 = 3,048 post-first tokens.
Both widths serve four histories. Width one advances one lane per
call and width four groups all four within each layer. These are
offline traffic calculations. No model timing comes from the replay.

Reproduce under the campaign root on core-1 with the tools in this
checkout. The `pinbound2/manifest` receipt pins the analysis sources
and the earlier traffic file. Output SHA-256 was
`cb4885d33747c3c52a738acc9bc64a21834c7a5382d5c49a96830d2ec812e8f6`.

```bash
python3 -B tools/bound_small_pinning.py "$RAW/turncap1/result/reference" \
    "$RAW/turn1/result/reference" "$RAW/turnreplay1/traffic.jsonl" >pins.jsonl
```

All eight geometries reproduced the prior seven-cohort traffic
records exactly. The replay checks every recorded device miss against
phase totals and checks the all-pinned times against the sum of
per-layer maximum link bytes. GPU expert payload budgets are 74 and
80 GiB. Keep host pinning within 61,432 MiB in each feasible model.

* **First fit** assigns half the budget to each original 24-layer
  host bank. Pin whole payloads in first-upload order. Keep the
  chosen sources across cohorts. Read-ahead, host eviction and
  allocation timing can change the live order.
* **Trained** pools both host budgets. Rank experts by the number
  of uploads during both phases of cohort zero, breaking ties by
  layer and expert ID. Admit whole payloads that fit. Assume free
  placement and retention. This also relaxes the bank split.
* **Upper bound** allows an oracle to choose a different fixed set
  per phase with knowledge of all six scored cohorts. Each byte of
  a source saves one pageable byte per miss. Sort by miss count and
  allow the last payload to be fractional. The bound applies to
  bytes served from a static set. Dynamic staging can exceed it.

| GPU cache / ownership | Width | Prefill coverage %, first / trained / upper | Decode coverage %, first / trained / upper |
|---|---:|---:|---:|
| LRU / layer | 1 | 22.6 / 25.6 / 31.8 | 22.9 / 24.8 / 32.1 |
| LRU / layer | 4 | 11.9 / 17.0 / 27.4 | 23.8 / 25.3 / 32.2 |
| LRU / stripe | 1 | 23.5 / 24.9 / 32.7 | 22.3 / 25.9 / 32.9 |
| LRU / stripe | 4 | 16.5 / 16.6 / 27.4 | 22.9 / 26.2 / 32.8 |
| Reset / layer | 1 | 14.6 / 21.4 / 33.0 | 15.8 / 26.2 / 38.1 |
| Reset / layer | 4 | 10.1 / 19.0 / 28.9 | 17.7 / 25.8 / 38.1 |
| Reset / stripe | 1 | 16.6 / 20.7 / 33.1 | 15.9 / 26.4 / 38.6 |
| Reset / stripe | 4 | 15.9 / 19.0 / 28.7 | 18.0 / 26.0 / 38.5 |

Reset clears frequency scores between cohorts while preserving
device payloads. Its first-fit layer/width-one estimate of 15.8%
is close to the observed 417 / 2,607 GiB (16.0%). This agreement
does not validate the proposed striped schedule or its timings.

### Decode sensitivity to source bandwidth

For each GPU within one layer, add pageable GiB / 27.54 and pinned
GiB / 53.55. Sum the larger of the two device times at every layer
and divide 3,048 by the sum. The pageable rate comes from the single
submitter's active copy intervals above. The pinned rate assumes
half the measured simultaneous 107.1 GiB/s. Both links may work
concurrently here. This is optimistic given the observed 26.84 GiB/s
aggregate pageable rate under concurrent submission. Decode copies
can also differ from prefill copies. The model omits compute, host
staging, peer exchange, synchronization overhead and SSD reads.

| GPU cache / ownership | Width | H2D GiB | Transfer-only aggregate tok/s, pageable / first / trained / all pinned |
|---|---:|---:|---:|
| LRU / layer | 1 | 3,115 | 26.94 / 30.32 / 30.63 / 52.39 |
| LRU / layer | 4 | 3,219 | 26.08 / 29.49 / 29.73 / 50.71 |
| LRU / stripe | 1 | 3,125 | 33.15 / 36.93 / 37.48 / 64.46 |
| LRU / stripe | 4 | 3,240 | 38.14 / 42.77 / 43.34 / 74.17 |
| Reset / layer | 1 | 2,466 | 34.04 / 36.87 / 39.01 / 66.19 |
| Reset / layer | 4 | 2,462 | 34.09 / 37.29 / 38.98 / 66.29 |
| Reset / stripe | 1 | 2,475 | 40.75 / 43.98 / 46.19 / 79.24 |
| Reset / stripe | 4 | 2,468 | 48.20 / 52.75 / 54.65 / 93.73 |

**Decision.** Keep LRU as the default. Under scored striped B=4,
even the static oracle leaves 1,517 GiB pageable. Reaching 90 tok/s
allows 33.87 seconds, requiring 44.8 GiB/s of pageable traffic alone
even if all pinned traffic is free. The earlier all-pinned case is a
sensitivity test outside the static budget. Measure actual mixed-source
copies on the decode miss sequence before committing to an ownership
change. The trained set only saves 2.00 modeled seconds over first
fit in 57.78 seconds. Reducing total miss bytes or overlapping bounded
staging with useful work offers more opportunity.

## Checking the model against the actual B=4 transfer schedule

The mixed-source assumption above was too optimistic on core-1.
On the sampled steps, trained pinning needed **5.476 s** to service
the transfers alone, versus **3.740 s** from the independent-link
model. The all-pinned control came within 1.3% of its estimate.

The CUDA fixture uses the reset/stripe/width-four misses above.
Generate masks over all 36,576 scored layer groups and check both
pin selections and total bytes against the complete replay. Time
steps 0, 16, …, 112 of each 127-step cohort, retaining all layers.
Each sweep moves 178,555,871,232 bytes for 48 steps of four lanes.
It covers 192 positions and averages 0.866 GiB per position versus
0.810 on the full schedule. Apply the same model to the identical
sample to avoid attributing sampling differences to copy overhead.

One persistent OpenMP thread per GPU issues four CUDA copies per
miss in checkpoint tensor sizes. Wait for active streams and join
at each nonempty layer. Synthetic sources rotate across 32 slots
per device with 1 GiB each of pinned, pageable and device storage
per GPU. The all-pinned control reuses this bounded allocation
and assumes data is available there for free. No expert load,
CPU staging copy, model execution or generated tokens. Peak RSS
was 4.35 GiB. Arm order rotates within each step. Exclude one
warmup sweep. Report six sweep sums and the nearest-rank
percentiles of 288 step observations per arm.

| Source | Pinned % | Predicted s | Measured median s [min, max] | Effective GiB/s | Copy-only positions/s | Step p50 / p95 / p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| Pageable | 0 | 4.222 | 6.724 [6.722, 6.727] | 24.73 | 28.56 | 123 / 299 / 333 |
| First fit | 17.35 | 3.870 | 5.912 [5.910, 5.914] | 28.13 | 32.48 | 108 / 267 / 301 |
| Trained | 25.24 | 3.740 | 5.476 [5.473, 5.480] | 30.37 | 35.06 | 101 / 260 / 283 |
| Fully pinned | 100 | 2.171 | 2.199 [2.198, 2.200] | 75.63 | 87.32 | 40 / 92 / 103 |

The trained arm improved transfer throughput by 1.0797× over first
fit [1.0791, 1.0801], paired percentile bootstrap over sweep indices,
10,000 resamples with seed 127. This quantifies repeatability on one
fixed sample. The pageable result includes host and synchronization
time. These measurements do not identify a particular driver lock.

**Decision for review.** Under the current layer barrier, even the
free all-pinned control exceeds the 2.133 s available for 192 positions
at 90 tok/s. Striped dispatch plus static pinning alone is unlikely
to achieve the B=4 target. Prioritize reducing misses and overlapping
work across requests before adopting a new runtime ownership model.
Retain existing cache defaults, Mini and the public ABI.

### Reproduce

On core-1 in the campaign environment use the same idle guards and
reservation. `pintransfer1/run.sh` includes the guards. The manifest
records the C fixture, Python generators, executable and mask hashes.
The generated coverage report matched `pinbound2/pins.jsonl` byte for
byte. The mask SHA-256 was
`83277d42b11c6de382423ba26797e989ea806f76ecdd1c15e6479a205dd38486`.

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE
cc -std=c11 -O3 -Wall -Wextra -Werror -fopenmp -I/usr/local/cuda-13.5/include \
  test/inkling2_small_upload.c -L/usr/local/cuda-13.5/lib64 -lcudart -o upload
python3 -B tools/bound_small_pinning.py "$RAW/turncap1/result/reference" \
  "$RAW/turn1/result/reference" "$RAW/turnreplay1/traffic.jsonl" \
  --capture-stripe masks.txt >pins.jsonl
taskset -c 16,18 env OMP_PROC_BIND=TRUE ./upload <masks.txt >timings.csv
python3 -B tools/summarize_small_upload.py .
```

## Protecting a layer during striped prompt scans

On the [live striped prefill fixture](inkling2-small-prefill.md#striped-expert-prefill-across-both-rtx-gpus),
the 8K C prompt transferred 266.976 GiB on every pass with LRU.
The cycle exceeds the device budget. By the time the same layer
returns, the previous pass has lost all useful residency.

The opt-in test in `5076eac` evicts the most recently touched slot
outside the active layer. All chunks of that layer remain protected.
This uses the fixed sweep order, without knowing any future route.
It fails if the active layer cannot fit. On first fill this can keep
early layers resident indefinitely. It should not be used as a general
decode or multi-request policy. LRU remains the default.

### Replay and live results on core-1

Offline, `$RAW/stripe4/{replay,scan}.py` combine consecutive pairs of
1,024-row windows from `ep1/cap-{dev,held}/long8192/prompt-0.jsonl`.
These are earlier FP32 captures. Assign even and odd expert IDs to
different devices and apply 75,776 / 81,920 MiB payload budgets.
The modeled scan transfers 266.62 GiB on the first C prompt, 112.64
on its repeat and 138.81 on switching to Hungarian. LRU needs 266.62,
266.62 and 257.94 respectively. These estimates exclude allocator
pressure and are not Hungarian throughput measurements.

The live residual profile used the same placement and binary hashes
across all arms. One first request and six repeats per process, fresh
KV and no prefix reuse. The first LRU control is the placement trial
in `stripe4`. The placement experiment's final layer control and
a synthetic memcheck intervened before `stripe5`. The second LRU
control immediately followed scan. The table reports throughput through
first prediction and samples VRAM every 500 ms.

| Eviction | Cold tok/s | Warm tok/s [min, max] | Warm median TTFT | Warm expert GiB | GPU0 / GPU1 MiB |
|---|---:|---:|---:|---:|---:|
| LRU | 121.65 | 228.23 [226.61, 228.83] | 35.893 s | 266.976 | 89116 / 89296 |
| Layer-protected scan | 127.90 | 263.59 [260.34, 266.74] | 31.079 s | 117.302 | 89396 / 89298 |
| LRU | 123.41 | 227.63 [227.55, 228.75] | 35.988 s | 266.976 | 89116 / 89294 |

Matched warm speed ratios 1.1549 and 1.1580, paired bootstrap 95%
intervals [1.1446, 1.1624] and [1.1459, 1.1657]. Uploads fell 56.1%.
All cold uploads remained 266.976 GiB. First-request process storage
reads varied from 94.8 to 122.4 GB, so the cold speeds cannot isolate
eviction cost. All six warm scan passes recorded zero process storage
reads. No warm scan payload came from pinned memory, versus 59.984 GiB
for each LRU repeat. Check placement of the same bounded pin budget
against actual misses before increasing it.

To reproduce, use the same build and environment as the placement
test. Run in a new directory with the prepared prompt files.

```bash
export PROMPT_EP=parallel
for arm in before trial after; do
    unset PROMPT_SCAN
    if [[ $arm = trial ]]; then export PROMPT_SCAN=1; fi
    LENGTH=8192 REPEAT=7 OUT="$PWD/$arm" bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --prompt-scan \
    {before,trial,after}/long8192/generation.json
```

`59c6169` checks the single policy difference. All five distinct timing
arms across both experiments used the same host and CUDA library
digests. Each of 35 predictions and complete logit hashes matched the
residual reference. Raw comparisons are `stripe5/{placement,scan}.json`.
The external queue script erroneously repeated a loop after the last
control. Exclusive output directory creation rejected the duplicate
and its error replaced the outer trial console log. Each original
`.time` records exit 0. The per-arm command files, telemetry, hashes
and generation reports remained intact and were independently rechecked.

**Decision for review.** Retain both options in qualification only.
Warm performance improved on this single repeated input. Fresh
workload transitions, long continuations, decode handoff and concurrent
request latency need independent qualification. Even the faster repeat
takes 31.08 s against the initial 16.38 s objective.

## Delayed pinning on the two-device scan

The scan retained early layers on the GPUs. First-touch pinning
therefore served zero warm expert uploads. In `9143849` the campaign
can instead defer host pinning until the host cache has committed
157,696 MiB, the sum of both device expert budgets. This is a fixed
threshold, not an oracle for future misses. It uses the existing
loader, 61,432 MiB pin cap, 352 GiB host cache and unchanged CUDA
binaries. Only the opt-in striped scan experiment selects it.

On core-1, `$RAW/pinstripe1/{before,trial,after}` repeated the same
8,192-token C prompt seven times per process with fresh KV. Each
process includes one cold request. Warm throughput is the median and
range over the other six requests, through first prediction. These
are single-request prefill rates.

| Pin placement | Cold tok/s | Warm tok/s [min, max] | Warm median TTFT | Peak pinned GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| First touch | 125.38 | 263.75 [260.43, 267.52] | 31.060 s | 59.984 | 89396 / 89290 |
| After 154 GiB | 124.56 | 276.17 [270.88, 279.96] | 29.663 s | 59.987 | 89394 / 89300 |
| First touch | 127.41 | 264.46 [260.34, 267.06] | 30.977 s | 59.984 | 89396 / 89296 |

Both warm ratios cleared parity, 1.0471 [1.0317, 1.0576] and 1.0443
[1.0298, 1.0522] with paired bootstrap 95% intervals. The total
median expert upload stayed at 117.302 GiB. Delayed pinning supplied
59.56 GiB of the first warm upload and 56.26 GiB of the last. None of
the six warm trial requests recorded a process storage read. Peak RSS
was 282.0 GiB in the trial and within 0.2 GiB of either control.
GPU peaks are 500 ms samples. The pinned figures cover expert backing.

All 21 full logit digests matched the [residual profile](inkling2-small-prefill.md#placement-reversal).
The cold trial was slower than both controls. Initial pinning took
11.50 s versus 10.92 and 11.06 s, with different physical read
volumes. Keep this option for repeat-workload tests only. Neither
the delay threshold nor the result generalizes to other cache sizes,
unseen workloads or sustained serving without further measurements.

With the same libraries and prepared inputs as the placement panel,
use a new output directory and run the following from the fixture root.

```bash
export PROMPT_EP=parallel PROMPT_SCAN=1
for arm in before trial after; do
    unset PROMPT_PIN_AFTER_MIB
    if [[ $arm = trial ]]; then export PROMPT_PIN_AFTER_MIB=157696; fi
    LENGTH=8192 REPEAT=7 OUT="$PWD/$arm" bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --pin-after-mib 157696 \
    {before,trial,after}/long8192/generation.json
```

## Reassigning the pinned budget to MXFP8 layers

In the [device row capture](inkling2-small-profiling.md#measured-effect-of-device-rows),
1.992 of the 2.922 seconds of expert uploads without concurrent kernels
were in layers 40–47. Hiding every such MXFP8 interval at constant
kernel and idle time would yield at most 1.091× for that 23.831 s run.
We tested a narrower hypothesis. The same 61,432 MiB pin budget might
hide more transfer latency if reserved for those eight layers.

At 6a846d8, run the 21,800-token device-row configuration with
`PROMPT_PIN_MX=1` for the trial only. This supplies `--pin-layers 40
41 42 43 44 45 46 47` to the existing loader. Keep
`PROMPT_PIN_AFTER_MIB=157696` in all arms. The input, dense and
expert arithmetic, cache budgets and CUDA libraries stay fixed.

| Arm | First tok/s | Six warm tok/s in order | Median tok/s | Peak GPU MiB |
|---|---:|---|---:|---|
| Delayed, preceding | 368.71 | 762.38, 939.06, 946.20, 947.23, 950.41, 953.32 | 946.71 | 90872 / 89296 |
| Delayed, MX only | 363.39 | 951.66, 966.20, 956.85, 947.91, 940.01, 931.59 | 949.78 | 90850 / 89298 |
| Delayed, return | 336.64 | 903.04, 968.01, 968.85, 973.05, 974.69, 977.16 | 970.95 | 90872 / 89286 |

**Reject the placement change.** The warm ratios are 1.003
[0.983, 1.119] and 0.978 [0.959, 1.017] with descriptive paired
bootstrap intervals. No tail latency claim. Predictions, full logit
hashes and per-GPU projection counts agreed across all 21 runs.

The trial stopped at an additional byte-for-byte transfer equality
check. We ran the return control separately. Per-request aggregate
uploads differed by up to 0.020 GiB on roughly 149 GiB. GPU 0 peak
expert residency was 67.813 vs 67.715 GiB. Free-space decisions in
the cache can change residency under fixed caps. This was not a
fixed-transfer replay. The return control reproduced the original
upload counts. Raw files are in `$RAW/pinmx/{mx,control}`, with
scripts `run.sh` and `return.sh`. Compare timings with

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill --pin-mx \
    "$RAW"/{dlong/drows1,pinmx/mx,pinmx/control}/long21800/generation.json
```

### File-backed pageable experts

**Hypothesis.** Repeated process starts filled anonymous expert buffers
while the kernel cached the same checkpoint pages. Some trials
swapped even with a 352 GiB logical RAM budget on the 512 GB host.
Borrowing pageable ranges from private shard mappings should reduce
reclaim pressure. It may also defer faults to the CUDA copy thread.

This is an opt-in Small long-prefill loader experiment. Use the
[combined CUDA profile](inkling2-small-prefill.md#combined-one-component-trial)
without vector stores or expert prefetch. The Linux probe requires
unchanging verified safetensors files for the mapping lifetime.
The application opens each shard read-only. Private copy-on-write
mappings allow ctypes to borrow addresses. No writes are needed.
Advising an aligned range with MADV_WILLNEED requests readahead
without guaranteeing residency. Physical read traffic can occur
on any access. Pinned destinations still use direct preadv.
LRU membership, logical payload accounting, the four-read queue,
device placement and the 61,432 MiB pin cap are unchanged. Dropping
the owner after joining workers releases its mapping references.
Measurement uses process I/O counters separately from mapped range
lengths, preadv bytes and GPU upload counts. A zero-byte process
read sample cannot prove the whole host did no disk I/O.

```bash
export MAPPED_PAGES=1
INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3 OUT="$PWD/capture" bash "$bench" extended
LENGTH=21800 REPEAT=7 OUT="$PWD/trial" bash "$bench" extended
```

See `mapcap1/run.sh` and `maptrial1/run.sh` under the campaign root.
At 8192 positions the three route captures and full logit arrays
matched `combo1/capture` byte for byte. The first request admitted
222,844,079,488 mapped bytes plus pinned reads. Both repeats
recorded zero additional mapped or storage-read bytes. No tracing
timings enter the speed comparison. The host tests exercise mixed
pinned and mapped banks, private shard sharing, out-of-bounds
rejection and cleanup.

On core-1, `vreturn/trial` and `maptrial1/trial` ran seven
predictions each with prefetched GPU experts disabled. The mapped
run followed a traced 8K run, so the kernel file cache was already
populated. No page cache was dropped.

| 21,800 positions | Anonymous | File-backed |
|---|---:|---:|
| Initial process prompt, tok/s | 356.66 | 501.71 |
| Initial process storage reads, bytes | 165456863232 | 4143247360 |
| Warm median tok/s ± MAD | 1366.29 ± 4.28 | 1368.97 ± 2.45 |
| Warm median seconds through prediction | 15.956 | 15.924 |
| Sampled steady RSS GiB | 298.23 | 300.96 |
| Anonymous / file / shared GiB | 230.96 / 7.13 / 60.13 | 7.62 / 233.21 / 60.13 |
| Peak GPU MiB | 90866 / 89296 | 90866 / 89296 |

The resident figures are medians of 59 one-second samples per
process between 72 and 12 seconds before the last observation.
`rss.tsv` records Unix seconds, PID, VmRSS, RssAnon, RssFile,
RssShmem, VmSwap (KiB from /proc/PID/status) and the system
memory-pressure full avg10. Components can be shared with other
mappings. The useful change is reclaimability, not lower total RSS.

The first mapped prompt admitted 239,825,376,456 mapped bytes plus
64,392,744,960 direct reads. The total matched anonymous preadv
bytes. All six repeats recorded zero process storage reads, with no
swap sampled. Expert traffic per GPU, picks per GPU, full logit digest
and winner 150497 matched the combined profile on all seven runs.
Keep as an optional research backend. There is no measurable warm
speed advantage here. Different initial disk traffic prevents assigning
the startup difference to the loader. No claim about cold disks,
other memory budgets, production decode or other request mixes.

### Independent staging rings for parallel scans

Experimental at `fb305d7`. The [earlier replay](#why-bounded-staging-lost)
used a shared team to pack a batch and then switched cards. It left
both cards idle for longer despite faster uploads. Here each scan
uploader owns two pinned slots, each large enough for a single MXFP8
expert. The hypothesis is that both links can make progress while
the host prepares subsequent misses. Every staged byte incurs an
extra host read and write. Measure end-to-end prefill before deciding.

Add `-DIFN_SMALL_SCAN_STAGE` to the [fresh slot build](inkling2-small-results.md#upload-newly-allocated-slots-on-the-scan-stream)
with both `IFN_SMALL_SCAN_DMA` and `IFN_SMALL_SCAN_FRESH`.
Use the same binary for direct and staged controls. Set `SCAN_STAGE=1`
only for the staged arm of the two-device `tc-panel` campaign.
The reader needs parallel striped scans and slot reuse. The command
rejects multiple predictions, pipeline mode and MTP. The feature
remains off by default.

- The 61,432 MiB pin allowance covers 61,304 MiB of backing plus
  four lazily allocated 32 MiB slots across both GPUs.
- Existing pinned sources follow the direct upload path. The
  protected scan packs the four pageable slices in slot order and
  submits one contiguous H2D transfer. A CUDA event protects the
  source until the copy completes. The existing compute-wave event
  still protects consumption of the destination.
- A failed submission drains the upload stream before returning.
  Fresh slots are freed locally. Recycled slots stay with the
  original owner for cleanup. The caller drains both uploaders on
  abort or early prefetch yield.

Qualification order on core-1 under the existing reservation guards:

1. Run `compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B test/inkling2_small_cuda_ep.py "$CUDA"`
   with wave sizes 2 and 24. Both formats must match synchronous
   projections for fresh slots and recycled slots.
2. With the 24-wave build run the held-out 16K `tc-panel` capture
   in both modes. Compare all eight route files and all eight final
   logits byte for byte with the previous control. Verify that
   `scan_stage_mib` is 128 only in the staged report and that both
   cards report nonzero `staged_upload_bytes` over the panel.
3. Disable capture with `PANEL_TRACE=0`. Run direct, staged and direct
   again. Check each arm against its own capture with
   `tools/compare_small_tc.py --timing`. Compare first, unseen and
   revisit times, worst latency, throughput, memory peaks and storage
   reads. The staged and directly pinned counts are disjoint subsets
   of expert upload bytes. Remaining uploads use the ordinary fallback.

Local host tests covered dispatch and accounting. A temporary
delayed-copy stand-in exercised slot reuse and failure cleanup with
ASan and UBSan. [GPU qualification](inkling2-small-results.md#independent-double-buffered-uploaders)
passed numerical checks and regressed throughput. Keep direct uploads.

### Does a second remote use justify local admission?

After the [long peer run](inkling2-small-results.md#longer-continuation-on-the-same-c-prompt),
we measured the cost of the peer callback directly. Start with
`968822c`, the same `peerd1` binary, 8,192 C input tokens, 512
outputs and three requests. Raw `peercost512a/run.sh` sets
`INKLEBERRY_SMALL_TRACE_CONTINUATION=1` and records the step, layer,
remote slot mask and monotonic wall duration around the synchronous
peer helper in `DeviceExperts.refill`. Reconciled callback uploads
with both runtime counters, and matched every token, first and full
logit hash and prompt TC count against `peerd512ctrl`. This traced
run is excluded from speed reports.

| Request | Remote calls | Expert rows | Distinct (layer, expert) | Median call µs | Total call s | Calls entirely eliminated s | Minimum new weight GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| First | 18,366 | 54,792 | 1,705 | 155 | 2.992 | 2.816 | 31.45 |
| Repeat 1 | 4,618 | 9,756 | 312 | 128 | 0.589 | 0.562 | 7.39 |
| Repeat 2 | 1,552 | 3,801 | 158 | 134 | 0.211 | 0.196 | 4.29 |

For the last two columns, reset the seen set at each request.
Read remote masks in step order. Charge the payload of each key
on its second remote appearance, once. Count the duration of a call
only if **all** its remote keys had already appeared before it.
This assumes a fixed route and no subsequent eviction. The first
request would need at least 0.59 s at 53.55 GiB/s, or 1.17 s at
26.84 GiB/s, for the new weights alone. Callback time includes work
overlapping local projections. It cannot all be recovered. The
first request still spent 5.73 ms per token in the peer helper over
steps 128–511. Repeat 2 spent just 0.40 ms per token there.

The live scratch trial `promote512a/run.sh` used the existing local
refill path from host memory on the second and later peer opportunities
in a request. Each request started with empty frequency counters.
It used the same GPU binary as both controls. No frequency predictor
or extra weight storage was added. These three untraced generations
of 512 tokens each matched the pinned local control's token IDs,
prompt and full logits hashes, and TC counts. Both GPU directions
were exercised. Peak sampled GPU usage was 90,872/89,312 MiB,
matching the local control. No process storage reads or boundary
swap were reported.

| Policy | First decode tok/s | First upload GiB | First ITL p50/95/99 ms | Repeat decode tok/s | Repeat ITL p50/95/99 ms | Repeat total s |
|---|---:|---:|---|---:|---|---:|
| Local | 17.08 | 211.64 | 53/97/138 | 18.41 | 53/72/82 | 36.35 |
| Peer | 17.17 | 176.58 | 56/78/87 | 18.19 | 53/75/101 | 35.87 |
| Admit on second use | 16.75 | 221.79 | 55/103/114 | 18.36 | 53/70/83 | 36.41 |

**Decision.** Reject second-use promotion. First-request remote
calls fell from 18,366 to 609, but uploads increased by 45.21 GiB
versus the peer arm and even exceeded the local control. Only
1,181 first-request promotions were recorded. Changed evictions and
subsequent routing locality invalidate a fixed-cache forecast.
Repeats performed only 45 and 44 promotions, respectively. Their
mean wall times are close to local execution. The controls came
from the preceding experiment. This is a screening result on one
prompt, with no claim about other thresholds or workload families.
No promotion code was retained.

### Locality versus concurrent scalar expert execution

The [callback trace](inkling2-small-profiling.md#scalar-decode-gaps-and-bf16-projections)
at 8K shows only one active device at a time in ordinary layer-local
decode. [Maya](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L11849-L11932)
partitions experts between devices within a layer and copies remote
rows back together. The original Small selective peer path sends
one 18 KiB message per remote expert. Only a mixed route with a
peer hit can use it. Changing which picks go remote and how their
results return are separate experiments.

**Where to place experts.** Replayed local LRU with even/odd placement
only inside selected layer ranges using `peercost512a` (scratch
replay in `stripecheck1/run.sh`). As in the
[cut replay](inkling2-small-results.md#fixed-budget-layer-cut-replay),
the input snapshot, bytes and routes are fixed. Keeping all eight
MXFP8 layers striped increases modeled warm C uploads to 373 and
368 GiB from 206 and 194. The last two layers alone give 198 and
186 GiB. A layer's maximum of two upload volumes is an optimistic
overlap estimate. Actual refill, device switches and GPU projection
still need timing.

Raw `suffix46c/run.sh` tests placement on both GPUs with the existing
individual return copies. Prefer parity on layers 46–47 at the
post-prompt reorder. On a mixed miss there, load even picks on GPU 0
before delegating, preserve existing local hits and keep the normal
all-miss fallback. No new CUDA code. The run's scratch policy tag
was rejected by the standard summary parser. Kept the parser strict
and ran the script's independent generation checks directly. All three
512-token outputs, first and full logits hashes and TC pick counts
matched `prod512c`. GPU 0 handled 4,098 delegated rows in 1,021 calls
per request. Measured first uploads fell from 211.64 to 201.47 GiB
and repeat uploads from 168.11 to 161.60 GiB/request. Repeat decode
rose from 22.29 to 22.47 tok/s but full repeat time changed from
31.51 to 31.59 s. Warm p95 was 60 ms versus 62. Peaks were
90,872/89,312 MiB. No measured process reads or swap delta.
Reject this policy. No scheduling or admission changes retained.

**How to return rows.** On build `products2`, a fully resident
four/four NVFP4 split took about 174 µs against 164 µs all local
in `residentEP2`. MXFP8 took 210 µs against 262 µs. Four separate
copies give up to three removable startups per layer. At 13.3 µs
per historical staged 90 KiB handoff that is roughly 40 µs of
opportunity before packing overhead. This is a scale estimate,
not a measured 18 KiB link latency. Even 40 µs saved at every
layer would save just 1.92 ms per token.

Add `-DIFN_SMALL_DECODE_PACK` to the `products2` build.
Reuse the existing prompt gather and scatter kernels when the peer
owns all outstanding slots and at least two rows. Gather into dead
gate/up scratch and return one contiguous FP32 buffer to the unused
second output row of the owner's prompt workspace. Wait for peer
completion before scattering on the owner stream. The ordered
reduction still reads each original slot. Validate the order before
launch. A single remote row or a pending local refill keeps the old
copies. No extra persistent allocation, format change or Mini change.
The packed binary SHA-256 from `residentPack1/build.sh` is
`4e23e71a31b1ae933fc380cad9c8bbde700e1284734ab1a7ac602c3cfbfa3828`.
Control `products2/nv.so` is
`ecf65e25d3e37719f91d470536539af1f9eb926939bd7aac69b9024b98ae9216`.

Use the campaign lock, both UUID guards and both visible devices.
The single-device smoke wrapper hides GPU 1 if used to launch
the test itself (`residentEP1` stopped with invalid device ordinal).
Use the wrapper for each idle check before running the pair.

```sh
python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --resident-decode
```

**8K C screen.** Use the [staged attention](inkling2-small-results.md#single-query-attention-with-staged-fp32-products)
environment, both GPU guards, `wide16/layerhost.so`, and either
`products2/nv.so` or `residentPack1/nv.so` as CUDA. Set a new OUT
for each invocation. Scripts and hashes live in `pack8control` and
`pack8trial`. Retain the source archive with each executable. The
test-only pack flag is recorded in the CUDA build and hash, not the
numerical profile ID, which is the same in both runs.

```sh
DECODE_PEER=1 DECODE_LOCAL_LRU=1 NO_PEER_ACCESS=1 TC_OUTPUTS=512 \
  LENGTH=8192 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-peer \
  "$RAW/prod512c/trial/long8192/generation.json" "$OUT/long8192/generation.json"
```

| Request | Peer calls | Delegated rows | Individual decode s | Packed decode s | Saved ms |
|---|---:|---:|---:|---:|---:|
| First | 18366 | 54792 | 24.938 | 24.581 | 357.1 |
| Repeat 1 | 4618 | 9756 | 23.615 | 23.545 | 69.4 |
| Repeat 2 | 1552 | 3801 | 22.882 | 22.873 | 8.4 |

Calls and rows include all delegated work, including individual copies.
Both runs matched the independent layer-local control `prod512c` for
all tokens, prompt and full logit digests and TC counts. Both peer
runs matched each other's peer counters and per-card prefill and decode
expert bytes on all three requests. No process storage reads or swap
changes reported. Sampled peaks were 91,558/92,122 MiB vs 90,872/89,312.
Throughput across the 511 first-request intervals went from 20.49 to
20.79 tok/s and p95 stayed at 68 ms. Across the next 1,022 intervals,
21.98 became 22.02 tok/s and p95 stayed at 65 ms. Warm prefill
changed from 1,054 to 1,052 tok/s. Warm end-to-end times averaged
31.02 and 31.00 s. No evidence of a steady-state win with two warm
requests per arm. The local v2 rate was 22.29 tok/s. Keep the
transfer experiment opt-in, with layer-local decode as the control.

**Controlled resident timings.** In `residentPack5`, run
`--resident-decode` in three fresh processes (individual, packed,
individual). Both cards store all eight synthetic experts before timing.
Hide selected owner descriptors between cases. Each sample times
the scalar router through retrieval of the ordered projection, with
host dispatch and status checks. It excludes cache refills and
post-convolution. Vary eight input vectors and routing coefficients.
Check every output byte against the fully local path. Each cell has
160 timed calls per mask and direction after initial warmup. The
raw logs retain nine masks, including 1–7 remote rows, and both
directions. These are operator times in microseconds on core-1.

| Format / owner | Remote mask | Control p50 | Packed p50 | Control after p50 | Packed p95 |
|---|---|---:|---:|---:|---:|
| NVFP4 / 0 | 0 | 164.3 | 163.7 | 163.3 | 165.5 |
| NVFP4 / 0 | 0x11 | 135.6 | 137.0 | 135.7 | 141.8 |
| NVFP4 / 0 | 0x55 | 173.5 | 137.0 | 173.5 | 144.8 |
| NVFP4 / 1 | 0x55 | 175.5 | 144.8 | 173.6 | 146.3 |
| MXFP8 / 1 | 0 | 261.5 | 262.4 | 260.8 | 262.8 |
| MXFP8 / 1 | 0x11 | 209.5 | 209.6 | 209.4 | 212.3 |
| MXFP8 / 1 | 0x55 | 210.5 | 171.4 | 202.4 | 173.7 |
| MXFP8 / 0 | 0x55 | 209.3 | 171.5 | 209.1 | 173.6 |

At a fixed four/four split the gain survives both adjacent controls.
Two remote rows show no consistent gain. Even with perfect residency
and four remote picks everywhere, substituting the measured 0x55
medians for the packed build's all-local times would save about
1.70 ms per token (24 NVFP4 layers owned by GPU 0, 16 by GPU 1 and
8 MXFP8 by GPU 1). The actual remote-hit distribution and partial
residency reduce the opportunity. The operator result alone cannot
explain the published Maya decode gap.

**Memory and failure checks.** The first full timing loop under
Compute Sanitizer (`residentPack2`) exceeded 240 seconds. The next
guard (`residentPack3`) refused a busy device while CUDA released
memory. After both cards returned to idle, the original striped
prefill and abort fixture (`residentPack4`) passed. The shorter
`residentPack5` memory check removes timing repetitions, retains
all inputs and masks, and includes abort followed by partial local
refill. Both formats and directions passed with zero reported errors.

```sh
compute-sanitizer --tool memcheck --error-exitcode 19 \
  python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-resident
```

## Prompt demand as a decode eviction signal · 16 December

The first pair used 243.88 GiB of expert uploads during decode.
Only 82.90 GiB were absent on first use starting from the actual
post-prompt cache. Even with perfect foresight, those bytes must be
supplied for these placements. The larger total includes experts
evicted before a subsequent reference. Can the two prompt routing
histograms help keep those experts resident?

The qualification driver records both prompts into one counter per
layer, resets those counters for each pair and captures the initial
device key order, pinned sources and subsequent selected IDs. The
trace does not use outputs from a future request to rank slots.
The simulation checks all 48 layers per step, 8 unique picks per row,
pair overlap, prompt count totals, initial placement and aggregate
uploaded bytes. It protects the current selection on each card. The
real CUDA allocator can grow the cache or reclaim slots under pressure.
The two simulation capacities measure sensitivity to that difference.

Use the [pair recipe](inkling2-small-batching.md#reproducing-the-pair-experiments)
and an empty destination. Raw capture on core-1 is
`stripehist1/parallel/pair8192`. Exclude capture timings.

```sh
TC_TURNOVER=1 TC_PAIR=parallel INKLEBERRY_SMALL_TRACE_CONTINUATION=1 \
  OUT="$capture" bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_tc_pair.py "$RAW/stripefresh1/serial/pair8192/generation.json" \
  "$capture/pair8192/interleaved.json"
python3 -B tools/replay_small_continuation.py --joint "$capture/pair8192"
python3 -B tools/replay_small_continuation.py --joint "$capture/pair8192" --budget-mib 75776 81920
```

All six traced histories matched the independent serial runs. Simulated
decode upload GiB below use the same observed post-prompt contents in
each column. Each row represents 254 transitions.

| Requests | Capacity GiB | LRU | Prompt rank | Rank by cost | Protected | Compulsory |
|---|---:|---:|---:|---:|---:|---:|
| C, English | 136.88 | 263.68 | 246.97 | 246.88 | 182.28 | 82.90 |
| Hungarian, math | 136.87 | 151.21 | 132.74 | 132.92 | 113.06 | 66.39 |
| Legal, extraction | 136.91 | 129.18 | 107.50 | 108.26 | 99.73 | 57.18 |
| C, English | 154.00 | 188.58 | 175.41 | 175.47 | 145.07 | 82.90 |
| Hungarian, math | 154.00 | 96.93 | 85.42 | 85.79 | 86.85 | 66.39 |
| Legal, extraction | 154.00 | 87.53 | 76.92 | 77.34 | 74.96 | 57.18 |

- Prompt rank initializes LRU once per pair. More frequent experts
  start nearer the protected end. Ties keep their previous recency.
- Cost halves the score of pinned experts to approximate their lower
  reload cost. Upload traffic changes little. Keep this in replay only.
- Protected starts from prompt rank. An initially resident expert
  earns protection on its first decode hit. Newly loaded experts
  enter probation and need a later hit. The protected segment holds
  at most 90% of initial resident bytes on each GPU. Demotions return
  to probation. The segment expires at the end of the decode phase.
  The live experiment reuses the existing segmented LRU for this
  interval and keeps the normal prefill scan rules.

The protected fraction came from a development sweep
(`stripehist1/segprobe.py`, fractions 0, .25, .5, .75, .9, .95).
C/English traffic flattened around .90. These transitions informed
the experiment, so they cannot serve as independent release evidence.
The 154 GiB rows assume every nominal cache byte is usable. They
exclude allocator constraints, synchronization and copy contention.
Always check timing on the live stack.

## Bounded staging with alternating prompt lanes

**Reject the paired staging variant.** The [two-slot rings](#independent-staging-rings-for-parallel-scans)
previously lost 16.3% on single-history 16K prefill. The new
[paired trace](inkling2-small-profiling.md#alternating-8k-layers-on-two-independent-histories)
had 162.85 GiB of pageable transfers and 5.55 s of exposed expert
uploads on the C/docs pair. The two-lane test asks whether the
longer lifetime of each layer and predictor overlap can absorb
the cost of an extra host copy.

Raw `pairring1/run.sh` on core-1 reproduces the guarded experiment.
Use a fresh campaign subdirectory with the same verified corpus.
Apply the `pairpredict1` experimental schedule (first-use prediction
and maximum-length reset). In that isolated driver permit staging
with scan retention and striped TC continuation for this test.
Keep the checked-in staging eligibility rules unchanged. Rebuild
the 8K projection library with `IFN_SMALL_SCAN_FRESH` and
`IFN_SMALL_SCAN_STAGE` alongside `IFN_SMALL_SCAN_DMA` for both arms.
The resulting CUDA SHA256 was
`556cb489143c9226ed0a1ed3465a2172510164f02efa5c94e024bc352f3da6b8`.
The host came from `pairwindow8k1/layerhost.so`.

After the GPU guards and common settings in the raw script, use

```sh
compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B test/inkling2_small_cuda_ep.py "$CUDA"
python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-parallel
export TC_TURNOVER=corpus TC_PAIR=protected LENGTH=8192 REPEAT=3 TC_OUTPUTS=128
SCAN_STAGE=0 EXPERT_PINNED_MIB=61304 OUT="$PWD/direct" bash tools/benchmark_small_campaign.sh extended
SCAN_STAGE=1 EXPERT_PINNED_MIB=61432 OUT="$PWD/staged" bash tools/benchmark_small_campaign.sh extended
```

The staged arm reserves 128 MiB of its allowance for four 32 MiB
buffers. Both arms have 61,304 MiB available to pin expert backing.
Both passed the six serial histories against `protectedcorpus1`,
including token sequences, first and full logit digests and TC
pick counts. The raw verifier checks the expected pin cap and
`scan_stage_mib` before reconciling them for the single-window
comparison. It checks every lane and GPU for complete staging of
pageable prompt uploads in the staged arm, zero in the direct arm
and zero staging in decode. Memcheck passed both formats, and
parallel paired projections matched scalar on both devices.

| Measure | Direct | Two-slot staging |
|---|---:|---:|
| Warm-up pair prefill s | 31.371 | 35.740 |
| C/docs prefill s | 12.314 | 15.320 |
| Python/CUDA prefill s | 11.894 | 14.935 |
| Warm prefill tok/s | 1353.60 | 1083.06 |
| Warm aggregate decode tok/s | 15.75 | 15.74 |
| Output/s including prompt | 9.07 | 8.19 |
| ITL p50 / p95 / p99 ms | 119.69 / 197.30 / 269.26 | 120.66 / 195.77 / 268.68 |
| Warm prompt upload GiB | 395.83 | 394.81 |
| Warm directly pinned / staged GiB | 73.17 / 0 | 73.13 / 321.68 |
| Warm summed upload-call s | 23.76 | 34.50 |
| Peak GPU 0 / 1 MiB | 90880 / 91260 | 90686 / 91260 |
| Peak host RSS GiB | 362.00 | 362.12 |

Each arm used one fresh process and two measured pairs with prefix
reuse off. No observed filesystem inputs or process swaps. The first
tokens on the two measured pairs arrived at 12.21 / 12.31 and
11.79 / 11.89 s with direct upload, versus 15.20 / 15.32 and
14.82 / 14.93 s with staging. Pooled prefill fell 20.0% and useful
end-to-end output fell 9.7%. Decode changed by less than 0.1%.
The trial adds 321.68 GiB each of host reads and writes to pack
pageable weights. Upload-call time sums two workers and includes
event waits and CUDA API costs. It cannot be added to wall time or
attributed solely to memcpy. The sample supports keeping direct
uploads on this machine. It does not characterize other CPUs.

## Split the bounded pin budget across decode owners

[The concurrent trace](inkling2-small-profiling.md#why-early-resident-execution-hides-almost-no-dma)
had no pinned expert uploads on GPU 0 during the C/docs continuation.
[Maya](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2337-L2398)
uses fully pinned expert backing. Can a fixed subset reduce transfer
time on both cards under our existing 61,432 MiB cap?

The scratch arm replaced the 157,696 MiB first-touch delay in ExpertRAM.
An expert is eligible when its prompt stripe differs from its decode
owner and one third of that stripe is selected by a fixed rotation.
The predicate is `expert % 2 != int(layer >= 24) and (expert // 2 + layer) % 3 == 0`.
No routing traces trained the selection. Cache budgets, kernels, LRU,
stage locks and prompt predictor were unchanged. Actual occupancy and
miss sequences can vary, so this measures the complete policy.

Use the [four-arm comparison](inkling2-small-batching.md#reproduce-the-four-arm-check)
with the last operand before `--stage-controls` replaced by
`"$RAW/stagepin$i/balanced/pair8192/interleaved.json"`. Both raw
directories contain run.sh and experiment.patch based on 972d76a.
The scratch driver SHA-256 is
`bd606ab74ee207a68a265c69247b004d4cd126891bf52d80acb85114208bf6c5`.
Only these trials set IFN_BALANCED=1. Verify pin_trial is remote-third-v1
for each run. Both panels passed all six independent token, logit
digest and TC pick checks, with zero measured swap. Each line contains
two warm request pairs after one cold pair. The delayed figures are
the preceding layerstage controls, without an order reversal.

| Workload / placement | Pinned decode uploads GPU 0 / 1 GiB | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | p95 / max ITL ms |
|---|---:|---:|---:|---:|---:|
| Repository delayed | 0 / 77.02 | 1150.09 | 22.14 | 9.95 | 149 / 339 |
| Repository distributed | 45.02 / 44.54 | 1232.81 | 22.46 | 10.41 | 146 / 323 |
| Mixed delayed | 0 / 72.36 | 1348.43 | 30.68 | 12.53 | 109 / 298 |
| Mixed distributed | 24.34 / 38.65 | 1281.85 | 29.97 | 12.04 | 108 / 296 |

Cold pair prefill increased from 31.41 to 34.61 s and 31.58 to 34.63 s.
Distributed pinned payload peaked at 61,227,601,920 and 59,621,142,528
bytes versus 64,407,674,880 delayed. Peak RSS was 380,708,704 and
368,390,412 KiB. Sampled GPU peaks were 89,116 / 89,306 MiB and
90,692 / 91,266 MiB. Decode uploads per transition changed from
885.69 to 872.36 MiB and from 505.89 to 509.11 MiB.

**Reject the fixed rotation.** Warm output rate rose 4.6% on repository
inputs and fell 3.9% on mixed inputs. Distributing pinning across both
owners reduced total pinned decode coverage in the mixed run. Neither
panel establishes a repeatable speedup. Keep delayed pinning and test
earlier submission separately from source selection.

## Separating compulsory transfers from avoidable reloads

How much can eviction alone change after prefill? Use the actual
post-prompt contents on each GPU. Feed those keys as the first group
to the existing byte-level [offline bound](../../tools/bound_small_turnover.py)
and subtract their initial load. At each subsequent layer the entire
active selection must fit, including both rows for joint decode.
Duplicate picks count once. The oracle can retain fractions of an
expert and evict bytes in order of farthest future use. Only the
offline tool reads future routes. It reports compulsory first loads
on the assigned device, minimum reloads and their sum. Compare with
online whole-expert LRU using the same fixed assignment, retaining
current selections, retiring inaccessible entries first and touching
each distinct expert in first-pick order.

- Local assigns layers 0–23 to GPU 0 and the rest to GPU 1.
- Stripe assigns by expert parity, even for later reloads.
- Initial owner prefers local if present, otherwise keeps an existing
  peer copy there. Experts absent on both GPUs go to the layer owner.
  Freeze that decision throughout the continuation.

All columns below give **offline minimum / online LRU GiB**, summed
across devices. Each device's capacity defaults to its captured
starting payload. These are counterfactual byte counts. They exclude
peer results, synchronization and allocator growth. Comparing rows
does not simulate how changing ownership affects the next prompt.

| Capture and run | Local | Stripe | Initial owner |
|---|---:|---:|---:|
| soloroute1 first | 142.56 / 213.63 | 75.67 / 153.62 | 103.05 / 307.09 |
| soloroute1 repeat 1 | 79.06 / 157.98 | 120.91 / 196.22 | 76.63 / 155.83 |
| soloroute1 repeat 2 | 81.08 / 159.66 | 118.83 / 193.70 | 79.31 / 158.13 |
| stripehist1 Hungarian/math | 120.46 / 174.41 | 69.37 / 151.21 | 71.44 / 149.68 |
| stripehist1 legal/extraction | 118.80 / 159.29 | 58.88 / 129.18 | 65.35 / 128.57 |
| pairunion1 run 1 | 182.23 / 294.54 | 134.28 / 281.53 | 136.07 / 286.97 |
| pairunion1 run 2 | 139.78 / 195.61 | 88.45 / 181.40 | 92.13 / 183.46 |
| tcjointtrace1 run 1 | 137.07 / 260.99 | 128.63 / 269.60 | 121.70 / 251.39 |
| tcjointtrace1 run 2 | 137.33 / 261.28 | 128.48 / 269.53 | 121.63 / 251.28 |

The first solo layer-local minimum includes 127.06 GiB absent on
the target GPU. Even perfect eviction can only affect the rest.
After prior layer-local decode, the two repeats start with just
58.25 and 60.78 GiB compulsory on the layer owners. Fixed striping
then adds over 48 GiB of compulsory demand on each repeat. A rule
based solely on preserving the initial peer location can also do
poorly online, as the first solo row shows. Keep placement decisions
separate from eviction and use the actual preceding request mix.

```bash
python3 -B tools/replay_small_continuation.py --residency-floor "$RAW/soloroute1/trial/long8192"
for path in stripehist1/parallel pairunion1/protected tcjointtrace1/joint; do
    python3 -B tools/replay_small_continuation.py --joint --residency-floor "$RAW/$path/pair8192" || exit 1
done
```

## Protecting decode hits with layer ownership

**Hypothesis.** The gap between online LRU and the offline minimum
could reflect one-use experts evicting reused ones. Test the existing
segmented policy under 24/24 decode ownership. Retain the prompt
stripe placement, cache capacity, delayed pins, original weights,
v3 attention and ordered reduction. A decode hit promotes the entry
and protected bytes are capped relative to actual starting occupancy
on each GPU. Demoted experts rejoin probation. Release the segment
after decode and charge teardown time. The ordinary prefill scan
therefore sees the preceding decode's surviving entries.

In the experimental driver, hold the entire current selection during
refill. When all but one slot are protected, a second miss can otherwise
evict the first newly inserted expert. The focused test
`RefillTest.test_segmented_refill_holds_entire_selection` failed with
`Incomplete Small group refill` before the fix. The maintained probe
now protects those keys. Ordinary LRU retains its original behavior.

### Independent stage overlap

Use the [four-arm check](inkling2-small-batching.md#reproduce-the-four-arm-check)
with the combined arm replaced by
`$RAW/slrustage$i/protect/pair8192/interleaved.json`. Both scratch
directories preserve run.sh, experiment.patch and driver digest
`a0c54d8fd3229fcbb46ac935818dd93b0595ba087e5cf9387819c230972eed89`.
The tag is cache_trial=local-slru90-v1. The hot segment was capped
at 90% and the initial order favored the local layers. Each trial
matched all six serial histories including complete logit digests.
Rates pool the two warm pairs. The controls are the previous
layerstage candidates. The initial pair is excluded.

| Panel | Policy | Decode MiB/transition | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | p95 / max ITL ms |
|---|---|---:|---:|---:|---:|---:|
| Repository | LRU | 885.69 | 1150.09 | 22.14 | 9.95 | 149 / 339 |
| Repository | Segmented | 874.51 | 1197.71 | 22.19 | 10.19 | 150 / 336 |
| Mixed | LRU | 505.89 | 1348.43 | 30.68 | 12.53 | 109 / 298 |
| Mixed | Segmented | 481.14 | 1292.76 | 31.45 | 12.34 | 109 / 303 |

Trial peaks were 379,590,764 / 367,340,928 KiB RSS and 90,690 /
91,264 and 90,690 / 91,242 MiB on GPU 0 / 1 respectively. Both
trials reduced decode transfers. Across the two following prompts
the mixed panel uploaded 475.75 GiB vs 475.73 GiB. Its slower prefill
cannot be explained by an increase in byte volume alone. End-to-end
results changed by +2.4% and −1.5%. Keep plain LRU as the default.

### Solo after demand-ranked prefill

In a development replay of the three soloroute1 traces, sweep zero,
50, 80, 90 and 95 percent protected at the actual starting byte
capacity. Use the same initial ranking and prefer local layers.
The 95% case predicted 137.3 / 138.2 GiB warm transfers vs 158.1 /
159.7 GiB plain LRU. This informed the trial setting. The next table
reports live measurements. The Hungarian input was used in earlier
qualification and is independent of this sweep.

The scratch 95% trial uses `$RAW/slrusolo1/trial` and
`$RAW/slruhu1/trial`, compared with `cliprank1/trial` and
`cliphu1/candidate`. Both scratch runs label each row
`cache_trial=solo-slru95-v1` under the original global LRU settings.
Their driver digest is
`35fb54ee766e4cde406831e3651000ad85e610078043ab262985dd4d0901c509`.
The maintained version identifies the policy globally as
`local-prompt-count-slru95-v1`. Its command adds
`DECODE_LOCAL_LRU=protected` instead of `ranked` to the 8K, v3,
unmapped, retained-dense TC probe. The corresponding Python flags
are `--decode-local-lru --tc-rank-prompt --tc-protect-hits`.
The previously qualified striped pair uses 90% as before.

Each arm prefills 8192 tokens afresh. Exclude the first request,
pool two warm 512-output C requests or six warm 128-output Hungarian
requests. Count transitions after the first token for decode, all
outputs for wall rate and charge segment teardown to the last gap.
Upload GiB is the sum during warm decode. ITL uses nearest ranks.

| Input | Policy | Upload GiB | Decode tok/s | Output/s incl. prefill | p95 / p99 ITL ms |
|---|---|---:|---:|---:|---:|
| C | Ranked LRU | 297.18 | 24.37 | 17.41 | 55.17 / 65.64 |
| C | Protected | 262.91 | 25.24 | 17.78 | 52.99 / 61.08 |
| Hungarian | Ranked LRU | 187.01 | 26.38 | 10.12 | 52.67 / 65.94 |
| Hungarian | Protected | 186.97 | 26.22 | 10.08 | 53.15 / 66.35 |

All ten scratch requests matched the corresponding v3 controls on
tokens, prefill and complete logit digests and TC pick counts. No
swap was observed. Peak RSS was 298,735,760 / 286,885,980 KiB and
sampled GPU peaks were 89,134 / 89,312 and 89,128 / 89,318 MiB.
C saved 11.5% of decode upload bytes. Hungarian showed little
change and slightly slower execution. Both workload and output
length vary, so these panels cannot establish a length threshold.

### Reversed C check on the maintained driver

Run `$RAW/slruverified1/run.sh` in a fresh scratch copy with the
same verified checkpoint, CUDA libraries and GPU guards. The tested
driver and shell hashes match c0692ea. This time protected ran
first, ranked LRU second. Each arm ran a separate process with
`LENGTH=8192 REPEAT=3 TC_OUTPUTS=512` and the path-specific
`DECODE_LOCAL_LRU` above. The SSH clients disconnected during the
campaign. The original host process retained its lock, completed
both arms and recorded the passed marker. No arm was resubmitted.

| Policy | Warm decode GiB | Decode tok/s | Output/s incl. prefill | Mean TTFT s | p95 / p99 ITL ms |
|---|---:|---:|---:|---:|---:|
| Protected | 262.91 | 25.247 | 17.779 | 8.558 | 52.93 / 61.09 |
| Ranked LRU | 297.18 | 24.375 | 17.398 | 8.464 | 55.10 / 65.57 |

Each arm matched all three reference sequences, both logit digests
and TC counts. Peak RSS was 298,738,664 / 298,739,640 KiB. Sampled
GPU 0 / 1 peaks were 89,134 / 89,312 MiB protected and 90,874 /
89,314 MiB ranked. Both arms used identical budgets. The sampled
peak difference does not establish a lower memory requirement.

The direction reproduced on C (+3.6% decode and +2.2% wall rate,
94 ms slower mean warm TTFT). Keep this as a qualification option.
The earlier Hungarian and two-request results do not support a
general default change. Neither variant changes the inference ABI.

## Keeping experts on their prompt GPU through solo decode · 16 December

**Keep the layer-owned control.** The one-row experiment shortened
the complete request for both repeated prompts. It also slowed warm
generation. The gain came primarily from leaving a better cache for
the *next* prompt. This distinction matters for interactive serving.

### Test and limits

[Maya's expert ownership](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L248-L266)
motivated testing stable per-expert owners on both cards. The first
C trace had a compulsory upload floor of 142.56 GiB by layer and
75.67 GiB by stripe. Even 66.89 GiB saved at 107.1 GiB/s aggregate
only represents 0.62 s of ideal link service. Neither placement
guarantees that rate or that volume. The following requests can
start from different cache contents.

From 86ebcfda46da9260bb9d5b5d6a612c8aa1a177fa, specialize the
two-history test helper in a scratch copy to one row. Keep each
expert on GPU (expert ID modulo two) through the continuation, remove
the layer ownership preference at handoff and allow concurrent refills
on dual misses backed by RAM. Preserve the 24/24 attention split,
original pick order, FP32 combination, v3 attention, demand ranking
and LRU. This tests placement together with the dispatch it requires.
It does not isolate a particular kernel or reproduce Maya's arithmetic.

Both arms ran the experimental TC prompt, original checkpoint
885d78bf, FP32 KV and one greedy history. Explicit peer access stayed
off. VRAM expert budgets were 74 / 80 GiB, RAM budget 352 GiB and
pin budget 61,432 MiB. Every request computed all 8,192 positions.
First means empty process expert caches after initialization. Warm
means the same prompt after a complete generation, without prefix
reuse. Each output count includes the first prediction. Decode uses
511 C or 127 Hungarian intervals. Wall rate counts outputs over
time to first prediction plus decode, excluding process setup.

### First request

| Input | Ownership | TTFT s | Decode upload GiB | Decode tok/s | ITL p95 / p99 ms | Wall output/s |
|---|---|---:|---:|---:|---:|---:|
| C | Layer | 25.95 | 203.77 | 21.59 | 85.27 / 133.27 | 10.32 |
| C | Stripe | 26.01 | 140.24 | 23.79 | 53.77 / 61.80 | 10.78 |
| Hungarian | Layer | 25.80 | 85.74 | 17.35 | 134.86 / 154.48 | 3.87 |
| Hungarian | Stripe | 25.43 | 40.36 | 24.65 | 54.03 / 57.05 | 4.19 |

### Warm repeats

Pooled rates, mean TTFT, total expert uploads by phase across
two C repeats or six Hungarian repeats, nearest-rank pooled ITL.

| Input | Ownership | TTFT s | Prompt / decode GiB | Decode tok/s | ITL p95 / p99 ms | Wall output/s |
|---|---|---:|---:|---:|---:|---:|
| C | Layer | 8.45 | 396.22 / 297.18 | 24.37 | 55.17 / 65.64 | 17.41 |
| C | Stripe | 5.71 | 252.43 / 272.04 | 23.36 | 56.04 / 64.55 | 18.56 |
| Hungarian | Layer | 7.83 | 1110.46 / 187.01 | 26.38 | 52.67 / 65.94 | 10.12 |
| Hungarian | Stripe | 5.35 | 687.39 / 179.02 | 25.58 | 52.39 / 60.57 | 12.41 |

On warm C, GPU 0 / 1 decode uploads shifted from 32.84 / 264.34 GiB
to 151.12 / 120.92 GiB. Balanced traffic alone did not improve
decode. Of 24,528 layer visits per C continuation, only 756, 699
and 690 used the concurrent refill branch. Each continuation routed
97,429 of 196,224 picks remotely. The next profile should measure
the remote join and descriptor publication on resident visits against
the upload time saved on misses. The counters alone cannot attribute
the additional latency.

### Reproduction and integrity

Raw root on core-1 is
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Use `cliprank1/trial` and `cliphu1/candidate` as the earlier v3
controls and `solostripe1/trial` and `solostripehu1/trial` as the
experimental arms. Each contains `long8192.cmd` with the full prompt
IDs and `long8192/generation.json` with timings and counts. Use
the parent directory's `run.sh` in a new scratch copy of the base
revision alongside those directories. The C experiment builds the
library used for both runs. Its `experiment.patch` records the
scratch changes. The striped driver's per-run
`stripe_trial=solo-stripe-parallel-v1` identifies placement. Do not
infer placement from the inherited local eviction flag.

```bash
LENGTH=8192 REPEAT=3 TC_OUTPUTS=512 DECODE_LOCAL_LRU=ranked \
  bash tools/benchmark_small_campaign.sh extended
# Separate output directory, same guarded environment
SUITE=held LENGTH=8192 REPEAT=7 TC_OUTPUTS=128 DECODE_LOCAL_LRU=ranked \
  bash tools/benchmark_small_campaign.sh extended
```

All ten experimental requests matched the controls on all 2,432
output tokens, first and complete logit digests and TC pick counts.
No sampled swap. Peak RSS was 298,731,696 / 286,879,324 KiB for
C / Hungarian. Sampled GPU 0 / 1 peaks were 89,134 / 89,312 MiB
and 90,692 / 91,258 MiB respectively. The candidate CUDA library
SHA-256 was `1ee74ea5127c859c82659d3771f50cc40fbf3b332d7e222400d68c72a41294d3`.
The FP32 oracle, Mini and inference ABI were unchanged.

### Recheck against the unchanged v3 driver

The later Hungarian control in `solostripehucontrol1/trial` matched
all seven earlier control outputs, both digests and pick counts.
The first control came from an earlier session. The stripe and later
control ran back to back under the same reservation procedure.

| Warm median [range] | Prefill through prediction tok/s | Decode tok/s | Wall output/s |
|---|---:|---:|---:|
| C layer | 969 [969–970] | 24.37 [24.36–24.39] | 17.41 [17.40–17.41] |
| C stripe | 1434 [1431–1436] | 23.36 [23.23–23.50] | 18.56 [18.47–18.65] |
| Hungarian layer earlier | 1045 [1040–1056] | 26.29 [25.70–27.40] | 10.12 [10.01–10.24] |
| Hungarian stripe | 1533 [1524–1540] | 25.63 [25.20–25.76] | 12.42 [12.33–12.47] |
| Hungarian layer later | 1045 [1040–1054] | 26.38 [25.71–27.40] | 10.12 [10.02–10.26] |

Paired bootstrap of the Hungarian median ratios by warm repeat
index (Python Random seed 310, 10,000 resamples of six indices,
95% percentile intervals) gives wall gains of 22.75% [21.07, 24.29]
and 22.71% [21.08, 24.40] versus earlier and later controls.
Decode changes were −2.51% [−6.41, −0.16] and −2.82% [−6.63, −0.20].
These intervals cover repeats of one prompt. C has only two warm
samples and a 4.1% pooled decode regression. Neither panel establishes
a fresh-prompt advantage across workload transitions. Keep the
experiment outside the maintained driver.

## Incremental expert residency for striped decode · 16 December

[The callback breakdown](inkling2-small-profiling.md#solo-stripe-residence-and-join-costs--16-december)
found a 39 µs host scan on a resident visit. In scratch only, update
one byte after each successful route descriptor insertion or removal.
Pass the peer's existing 384-byte layer row directly to the striped
decode helper. This costs 18 KiB per device cache on the host. The
prompt path continues to create its own snapshot. No changes to
the joins, math, CUDA binary, layer ownership or explicit peer access.
The test checks the entire mask against live keys after each request.

The same raw root contains `solostripehu1`, `solomaskhu1` and
`solomaskhuafter2` in chronological order. Each uses the preceding
Hungarian launch with `SUITE=held LENGTH=8192 TC_OUTPUTS=128 REPEAT=7`.
The middle arm's `run.sh` includes the scratch transform. Its original
post-run assertion on identical prefill demand counts **failed**.
An automatic follow-up gated on that assertion stopped before inference.
Inspection in `solomaskhu1/reconcile.sh` found equal physical loads
and bytes. The predictor yields to the demand thread. The same
transfer can count as a prefetch followed by a hit, or as a demand
miss when prefetch defers it. The physical totals were 13,753 on
first use and 5,985 / 5,957 / 5,972 / 5,974 / 5,974 / 5,974 on
repeats. All predicted transfers were used. Decode hits, misses
and bytes matched per device, as did all tokens, both digests
and TC pick counts. This separate check preserved the failed run.
No numerical assertion changed.

The campaign summary now exposes `runs[].prompt_uploads` when both
prefetch and phase counters exist. It adds completed predictions
to demand misses and checks that predicted and demand bytes each
correspond to an integral mixture of the two expert formats.

```bash
python3 -B tools/benchmark_small_campaign.py summarize \
  "$RAW/solomaskhu1/trial/long8192/generation.json"
```

### Hungarian reversal with the same striped CUDA code

| Arm | First decode | Warm decode median [range] | Median warm prefill | Median wall output/s | Warm p95 / p99 ITL ms |
|---|---:|---:|---:|---:|---:|
| Scan before | 24.65 | 25.63 [25.20–25.76] | 1533 | 12.42 | 52.39 / 60.57 |
| Incremental | 25.53 | 26.39 [25.98–26.70] | 1533 | 12.59 | 51.19 / 59.05 |
| Scan after | 24.66 | 25.22 [24.71–25.41] | 1526 | 12.30 | 53.46 / 60.70 |

Rates in tokens/s. Against the two scans, the median warm decode
gain was 2.95% [2.42%, 3.58%] and 4.64% [4.06%, 5.51%] using
`benchmark_small_campaign.reversal` on six repeats per arm.
Median wall rate improved 1.40% and 2.34%. Prefill intervals
included zero change. The later scan also reconciled all seven
physical totals. The masked arm sampled 90,692 / 91,258 MiB on
the GPUs and 286,881,524 KiB peak RSS.

The earlier layer-owned driver reached 26.29–26.38 tok/s on this
prompt. Keeping the striped cache now matches that warm decode
rate approximately while retaining the benefit on the next prompt.
This comparison does not imply the same gain on fresh prompts,
longer continuations or the production Mini engine.

### Longer C screen and disposition

`solomaskc1` repeats `solostripe1` with the same masked driver as
the Hungarian trial, 512 outputs and three requests. The same
prefetch demand equality assertion failed. Its separate
`reconcile.sh` confirmed 14,062 / 6,505 / 6,719 physical prompt
loads on both arms. Per-GPU prompt and decode bytes, decode hits
and misses, all 1,536 tokens, both digests per run and TC counts
matched. Sampled peaks were 89,134 / 89,312 MiB and RSS
298,733,052 KiB.

| Metric | Scan | Incremental |
|---|---:|---:|
| First decode tok/s | 23.79 | 24.77 |
| Mean warm TTFT s | 5.714 | 5.728 |
| Pooled warm decode tok/s | 23.36 | 24.53 |
| Pooled warm output/s incl. prefill | 18.56 | 19.28 |
| Warm p95 / p99 ITL ms | 56.04 / 64.55 | 53.79 / 61.92 |

Two warm repeats are a screen only. The masked stripe reached
the layer-owned control's 24.37 tok/s while retaining the better
prompt cache. Keep this candidate isolated pending workload
transitions and [paired traffic reconciliation](inkling2-small-batching.md#peer-residency-lookup-on-independent-pairs--16-december).
The rate still leaves about 17 ms per token to recover for 42 tok/s
at this length. Optimizing the entire measured resident join alone
could not close such a gap. Profile miss staging and overlap together
with resident device work before changing synchronization.

### What survives the second prompt? · 16 December

After [qualifying independent continuations](inkling2-small-batching.md#split-direct-products-with-two-independent-requests--16-december),
check whether retaining lane zero's experts through the second
prefill could close the decode gap. Raw data on `rtx-85b4` under
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Use the protected setup from `dense512pair/run.sh` with its exact
8K libraries and no peer mapping. Capture with
`INKLEBERRY_SMALL_TRACE_CONTINUATION=1` in a fresh process. Source
`8187cfe`, analysis `0cbfb4e`. All three pairs in `dense512residency`
passed the existing serial comparison. Keep trace I/O out of timings.

```bash
panel="$RAW/dense512residency/protected/pair8192"
python3 -B tools/replay_small_continuation.py --joint --prompt-union "$panel"
python3 -B tools/replay_small_continuation.py --joint --residency-floor "$panel"
```

Per pair, deduplicate (layer, expert) keys across 127 transitions
per lane. Compare the resident snapshot immediately before the
second prompt with the one immediately before decode. Lost counts
only displaced keys used by lane zero during decode. Gained counts
only new keys used by lane one. Neither metric measures their
frequency. All figures below are GiB of expert payload.

| Pair | Resident | Distinct demand | Displaced | Lost | Gained | Absent at start | Ideal striped floor | Measured uploads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C / English | 141.15 | 199.65 | 46.24 | 29.12 | 29.61 | 80.78 | 101.23 | 161.92 |
| C / docs | 141.25 | 223.39 | 67.25 | 38.93 | 42.07 | 106.82 | 134.55 | 249.42 |
| Python / CUDA | 141.37 | 194.58 | 51.71 | 24.48 | 26.02 | 84.73 | 88.22 | 162.37 |

The middle pair has 142.60 GiB above first fills of absent keys.
Even an offline farthest-next-use byte cache with the same initial
payload as its fixed capacity needs 27.73 GiB of reloads. That
model permits splitting an expert at byte boundaries and assumes
future knowledge. Actual free space fluctuates. The 114.87 GiB
difference from the modeled floor is a lead for investigation,
not a forecast of savings. All three pairs gain as many or more
useful bytes as they lose. Blanket protection of lane zero risks
transferring the misses to lane one.

Scratch simulations in `dense512residency/{sim,ghost}.py` tested
remembering previous misses across eviction. The two-touch variant
without initial credit reduced modeled uploads on pairs two and
three but increased them on the first. Its simplified budget and
tie ordering differ from the live allocator. Reject promotion of
that policy and leave the measured segmented policy unchanged.

### Extra expert headroom under independent decode · 16 December

**Hypothesis.** Additional room for expert slots can reduce repeated
uploads without changing eviction order, arithmetic or kernel geometry.
Replay of the captured stripe lists with a modeled extra 4 GiB per
GPU projected 260.63 → 236.19 GiB on the second pair and 172.36 →
147.94 GiB on the third. The model fixes the starting slots and uses
payload bytes. It omits allocator overhead. At the historical 107.1
GiB/s aggregate pinned copy rate the measured 830 MiB per transition
would allow at most ~132 aggregate transitions/s under ideal continuous
dual-link utilization. Actual individual refills may use only one
link or include pageable sources. That ideal alone cannot explain
the observed 16.25 tok/s.

**Trial.** Keep budgets 75,776 / 81,920 MiB and the 90% segmented
hit policy. Compare the allocator's usual 8,192 MiB free-space
threshold with 4,096 MiB per GPU. Each arm starts a fresh process.
The harness defaults to 8,192. It accepts the smaller value only
for this protected 8K/128-output experiment without peer mapping.
Reuse the guarded `dense512pair` environment, including both binary
hashes, mapped pages, verified checkpoint, `DECODE_PEER=0`, dev and
held input links and the checked corpus. Leave tracing off.

```bash
export TC_PAIR=protected LENGTH=8192 REPEAT=3 SUITE=dev TC_OUTPUTS=128
export DECODE_LOCAL_LRU=1 NO_PEER_ACCESS=1
# Separate, new OUT directories for every schedule and reserve.
TC_TURNOVER=corpus PAIR_RESERVE_MIB=4096 OUT="$PWD/corpus4" \
  bash tools/benchmark_small_campaign.sh extended
TC_TURNOVER=corpus PAIR_RESERVE_MIB=8192 OUT="$PWD/corpus8" \
  bash tools/benchmark_small_campaign.sh extended
TC_TURNOVER=1 PAIR_RESERVE_MIB=8192 OUT="$PWD/alt8" \
  bash tools/benchmark_small_campaign.sh extended
TC_TURNOVER=1 PAIR_RESERVE_MIB=4096 OUT="$PWD/alt4" \
  bash tools/benchmark_small_campaign.sh extended
```

Raw `dense512reserve` changes the literal threshold in a scratch
copy. `dense512reservealt` uses the benchmark switch in `0cbfb4e`.
Each run.sh records the exact reference cross-check. The workload
starts with C / English in both panels. Exclude that first pair from
rates, include it in sampled memory peaks. The corpus then exercises
C / docs and Python / CUDA. The alternate panel switches to Hungarian /
math and legal / extraction. These prompts have been used in prior
experiments. There are only two post-startup pairs per arm.

| Panel / reserve GiB | Prefill tok/s | Aggregate decode tok/s | Output incl. prefill tok/s | Decode MiB/transition | ITL p50/p95/p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| Corpus 8 | 1041.49 | 16.25 | 8.15 | 830.14 | 116 / 188 / 250 | 90878 / 89314 |
| Corpus 4 | 1056.21 | 17.22 | 8.44 | 749.23 | 110 / 175 / 228 | 93510 / 95358 |
| Alternate 8 | 1212.11 | 24.83 | 10.76 | 373.50 | 77 / 111 / 143 | 90688 / 91254 |
| Alternate 4 | 1230.52 | 26.07 | 11.08 | 328.25 | 73 / 108 / 137 | 93488 / 93412 |

All 12 pairs passed the serial qualification, including the repeated
C / English controls. Across reserves only the free-space threshold
changed in the recorded configuration. Tokens, both logit digests
and dispatch counts agreed lane by lane. Corpus used the matched
serial `dense512pair` reference. Alternate used `stripefresh1` with
its previously qualified 16K/v2/128-row versus 8K/v3/split-512
configuration differences explicitly accounted for. Zero recorded
swap in all pairs.

Aggregate decode improved 6.0% and 5.0%, with uploads down 9.7% and
12.1%. The slow C / docs pair still needed 228.94 GiB versus 249.44
GiB in the control. End-to-end throughput increased 3.6% and 3.0%.
The maximum observed gap on the alternate panel **worsened** from
6.411 to 7.093 s while lane one was prefilling. Maximum gap on
the corpus fell from 8.169 to 7.942 s. Serial prefill still blocks
the other lane.

**Decision.** Keep the capacity switch opt-in. The threshold
applies at expert allocation. It cannot reserve space for all other
allocations. At the observed peak of 95,358 MiB on a 97,887 MiB GPU,
only 2,529 MiB remained. Avoid extending the trial to larger contexts
without measuring transient demand. Keep production, default reserves,
Mini and numerical profiles unchanged.

### Where does paired decode spend the extra 57 GiB? · 16 December

Compare the existing striped capture with new isolated continuations
using the same 8K split build. On core-1 use the guarded environment
of `dense512residency/run.sh` through corpus verification, followed
by the commands below. Raw serial capture in `serialdecomp1`. The
analyzer checks serial qualification, then compares both eight-ID
lists at every layer on every step, preserving order. All 292,608
selections matched. Ignore traced timings.

```bash
TC_PAIR=serial INKLEBERRY_SMALL_TRACE_CONTINUATION=1 OUT="$PWD/serial" \
  bash tools/benchmark_small_campaign.sh extended
python3 -B tools/analyze_small_pair_uploads.py serial/pair8192 \
  ../dense512residency/protected/pair8192 >decomp.jsonl
```

Charge one first fill per distinct key missing from the executing
GPU at decode entry. For the two isolated requests count the two
starting caches independently. The layer owner in serial may have
to fetch an expert even if it is resident on the other GPU. The
`remote` field counts that subset of first fills. The remainder
of measured uploads (`extra`) includes both repeat fills and
loading a formerly resident expert evicted before its first use.
The callback records bytes per group, so individual victims cannot
be identified. All figures below are payload GiB.

| Requests | Serial first | Pair first | Serial extra | Pair extra | Serial total | Pair total |
|---|---:|---:|---:|---:|---:|---:|
| C / English | 142.85 | 80.78 | 22.01 | 81.13 | 164.86 | 161.92 |
| C / docs | 139.47 | 106.82 | 52.93 | 142.60 | 192.40 | 249.42 |
| Python / CUDA | 118.10 | 84.73 | 40.22 | 77.64 | 158.32 | 162.37 |

For C / docs the pair saved 32.65 GiB at entry but spent 89.67 GiB
more beyond first fills. Extra traffic increased 46.47 GiB in
layers 0–23, 15.73 in 24–39 and 27.47 in 40–47. All three groups
contribute. The schedules also differ in placement and eviction.
This attributes the observed gap without claiming that all the
additional bytes can be eliminated.

### Can prompt frequency reduce paired reloads?

**Screen.** Replay the three development captures above with
fixed post-prompt payload capacity on each stripe. Hold each full
selection across refills. With 60/75/85/90/95/98% hit protection,
the best C / docs replay used 75% (254.7 GiB vs 260.6 at 90%).
That setting raised C / English to 180.0 from 170.1 GiB. Keep
the existing 90% as control. Replay ignores dynamic free capacity
and allocator costs. Use measured transfers for policy comparisons.

Instead give each expert a small initial score from the sum of
both prompt counts, including keys outside VRAM. A decode visit
increases the score. Scores survive eviction until the pair exits.
This retains a signal for experts selected by either request
without knowing the continuation. In a development screen of
prior strengths 0, 1, 2, 4 and 8 times the square root of the
count divided by 256 (division inside the square root), choose
4 with an eight-visit saturation limit. This modeled 149.4,
239.2 and 155.3 GiB respectively versus 170.1, 260.6 and 172.4
for segmented LRU. The observed trial uses the existing 32
score buckets with the small discretization difference below.

**Reproduction.** On core-1 use the `dense512residency` 8K
environment above without tracing, 128 outputs and the normal
8 GiB reserve. Use `TC_TURNOVER=corpus` for repository inputs and
`TC_TURNOVER=1` for mixed. Raw `sqrtpair1/run.sh` preserves the
scratch transformation, `experiment.patch` SHA-256
`8491ecfdbb7403e717a05d6a57c3cc4b820798b63f90751e4c65d12254f1f4f5`.
In the candidate only, replace the paired decode protection context
with a temporary `WindowFrequency` per GPU, seeded after
`rank_prompt`. Assign each (layer, expert) with prompt count n
the score `4 * min(7, isqrt(n) // 4)`, otherwise zero. Append
residents in the existing order to their score queues. Standard
decode touches add four up to 31, evict lowest first with LRU
ties. Both measured stripes stay below the 65,536-touch aging
interval. On exit restore ordinary eviction and reorder survivors
by ascending queue and recency before the next prompt. Clear all
scores. Charge setup and teardown to decode.

The candidate declares `stripe-prompt-sqrt-lfu7-v1`. The updated
serial comparator checked every recorded arm under its actual
policy label. Use the same mixed-panel oracle adjustments as the
preceding reserve trial. No change to
checkpoint, routing, decode arithmetic, workspace or memory limits.

**Initial evidence.** The two measured repository pairs went from
830.14 to 763.28 MiB/transition, aggregate decode from 16.25 to
17.05 tok/s and output including prompts from 8.15 to 8.35 tok/s.
C / docs moved 230.40 GiB instead of 249.44. The initial mixed
trial moved 333.52 vs 373.50 MiB/transition but fell from 24.83 to
23.73 decode tok/s and from 10.76 to 9.76 including prompts.
These comparisons use archived controls with zero recorded process
storage reads. The two candidate processes read 4.81 and 21.40 GiB.
Those values include startup.

**Mixed reversal.** Rerun both policies in each order. In
`sqrtpair2` read process I/O around each phase in scratch. In
`sqrtpair3` use the equivalent quiescent RAM snapshots added in
`83c8391`. Each arm starts a fresh process, then runs the initial
C / English pair and two mixed pairs. Pool the latter two only,
508 transitions, 512 useful tokens and 32,768 prompt tokens per
row. The last column sums warm process storage reads in MiB,
separating prompt and continuation. These counters do not measure
the host-to-device uploads in the preceding column.

| Run / policy | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | ITL p50 / p95 / p99 ms | Maximum gap s | Upload MiB/transition | Storage MiB P / D |
|---|---:|---:|---:|---|---:|---:|---|
| 2 first / frequency | 1,198 | 25.41 | 10.78 | 72 / 113 / 157 | 6.54 | 333.70 | 577.64 / 0.56 |
| 2 second / segmented | 1,214 | 23.93 | 10.59 | 79 / 120 / 146 | 6.57 | 373.64 | 521.95 / 6.52 |
| 3 first / segmented | 1,212 | 23.93 | 10.58 | 79 / 118 / 156 | 6.59 | 373.69 | 781.49 / 7.57 |
| 3 second / frequency | 1,161 | 25.47 | 10.60 | 73 / 113 / 156 | 7.49 | 333.59 | 2,352.32 / 0.50 |

All four arms matched the six serial histories including complete
logit hashes. No recorded swap. Across these arms sampled VRAM
peaked at 90,878 / 91,264 MiB. On these repeated inputs decode
improved 6.2% and 6.4% with 10.7% fewer uploaded bytes. Output
including prefill rose only 1.8% and 0.2%. P99 was worse in run 2
and the worst gap increased in run 3. No general latency win.
The earlier mixed trial's reads were not split by phase so the
cause of its slower decode remains unresolved.

**Decision.** Retain as a qualification-only alternative. No change
to the default scheduling or eviction policy. In the same guarded
environment, the maintained benchmark in `sqrtpair4` used

```bash
TC_PAIR=frequency TC_TURNOVER=corpus OUT="$PWD/corpus1" \
  bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_tc_pair.py \
  ../dense512pair/serial/pair8192/generation.json corpus1/pair8192/interleaved.json
```

All six lanes matched the serial oracle. Warm decode was 16.92
aggregate tok/s, 763.18 MiB per transition, p95 184 ms, p99
266 ms. The two measured pairs read 3,661,770,752 bytes during
prefill and 3,903,488 during decode. Including prompts the result
was only 8.16 output tok/s with a worst gap of 8.48 s. Retention
helps transfer volume but cannot remove the alternating decoder's
wait behind the second prefill. Keep the two-stage experiment as
the higher-throughput comparison. These samples cover two 8K
requests and 128 outputs each. They do not test longer-term score
aging, larger cohorts, or MTP.

## Transfer cost by format on six fresh long prompts

In the [turn218ns capture](inkling2-small-prefill.md#trace-of-the-loaded-worker),
layers 40–47 accounted for 0.598 s of the mean 1.742 s of exposed
expert transfers on a warm 21,800-token request. Reproduce by averaging
the sum of `expert_uploads[].exposed_s` for layer >= 40 over the last
six ifn_prompt records in ns-final.json. Removing only that exposure
would improve the 11.579 s instrumented baseline by at most 5.4%.
The older MX-only pinned trial lost pinned coverage on repeated
requests. Keep the 61,432 MiB delayed pin placement unchanged.
Can we retain MXFP8 slots in VRAM instead? Each costs 32,845,824
bytes versus 17,915,904 bytes for NVFP4.

At 541f126 use the [fresh prompt rotation](inkling2-small-prefill.md#all-layer-lookahead-on-fresh-prompts)
with ordinary same-layer prefetch and the dense512real2 binaries.
`mxret1/run.sh` creates a disposable driver
(`0e6c1013daa204d2a33ada6fe4f185394a1c465f1d1abd64c92adef38b1fd17b`).
Keep the minimum selection count at 32 for NVFP4. Change only the
MXFP8 cutoff for retaining unpinned experts after each window from
32 to 16 and back to 32. Pinned experts stay cheap eviction targets.
Each arm uses a fresh process. Exclude its first C prompt from rates
and traffic. Sum both GPU payload counters over the next six inputs.
The trial counters mx_upload and mx_pinned correspond to
mxfp8_upload_bytes and mxfp8_pinned_upload_bytes in 514261f.

| Arm | First TTFT s | Fresh tok/s | Worst fresh s | Total GiB | Pinned GiB | MX GiB | Pinned MX GiB | Storage GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 34.61 | 1973 | 12.50 | 1009.68 | 329.52 | 187.27 | 24.81 | 0.15 |
| mx | 34.12 | 1842 | 12.85 | 1002.72 | 320.59 | 171.21 | 23.37 | 3.38 |
| after | 33.36 | 1857 | 12.94 | 1006.35 | 329.23 | 186.63 | 24.84 | 7.17 |

All 21 predictions, logit digests and TC pick counts matched
dense512real2. Sampled peaks were at most 90,868 / 89,312 MiB.
Prompt boundaries showed zero swap. The concurrent Maya download
and variable storage reads complicate timing attribution. Reject
the policy. It reduced MX transfers but increased pageable uploads
to 682.13 GiB versus 680.16 and 677.12 GiB.

The JSON and math prompts in mx also exposed a slot reuse collapse.
GPU 1 reused only 388 of 4,642 uploads and 276 of 4,368. The first
control reused 4,520 of 4,666 and 4,317 of 4,444 respectively.
To derive upload counts, sum the two formats' bytes divided by
their respective payload sizes. Across both workers summed eviction
time rose from 0.36 and 0.35 s to 2.17 and 2.19 s. These overlapping
host intervals cannot be added to wall time. Check the allocator
reserve condition before attributing these stalls to PCIe bandwidth.

### Distinguishing reserve pressure from expert budget exhaustion

On core-1, `mxmargin1/run.sh` used the same six fresh 21,800-token
requests after one cold request, with the MX retention cutoff held
at 16 for every arm. This is the FP16 expert control profile. The
scratch driver based on 514261f counted free-memory and budget
conditions immediately before each eviction in `access`. For the middle
arm only, pass `info.value - (32 << 20)` to `needs_eviction` to stop
pool growth earlier. Keep the actual free-memory test for reuse and
the 8 GiB reserve unchanged. Run `bash tools/benchmark_small_campaign.sh extended` with the dense512real2 settings, EXPERT_PINNED_MIB=61432 and
PREFETCH_NEXT_MX=0. Patched driver SHA-256
`ff4ff5fbbd3081696db13e2e5848f326b6caeac191bc09e7d882d1b00f401938`.

Warm totals over both workers. Pressure counts eviction decisions with
less than reserve plus 2 MiB available. Below counts the subset already
below reserve. Neither counts unique allocations. The reserve is an
admission check, so other allocations may still consume it.

| Growth margin | tok/s | Worst s | Pressure | Below | Reused slots | Summed eviction s | Upload GiB | Process reads GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 before | 1954 | 11.89 | 4373 | 57 | 49247 | 4.27 | 1003.63 | 0.10 |
| 32 MiB | 1913 | 13.06 | 55 | 55 | 53470 | 2.37 | 1003.91 | 4.07 |
| 0 after | 1951 | 12.03 | 4206 | 57 | 49459 | 4.11 | 1004.42 | 1.15 |

No observed eviction started over the resident byte budget. On the
fourth warm prompt the controls recorded 3,985 and 3,973 pressure
events, all inside the 2 MiB guard band. The extra margin reduced
those to zero. Wall time fell to 10.61 s from 11.89 and 12.03 s.
All 21 predictions, logit digests and TC pick counts matched
dense512real2 with zero prompt swap. Peak sampled GPU usage was
90,868 / 89,312 MiB across the trial. Reject the blanket margin for now.
It fixed the local churn but lost about 2% over the rotation. Variable
reads during the concurrent Maya download limit attribution.

### Can the allocation margin be reserved for growth alone?

The existing prompt scan can decline same-size slot reuse inside the
2 MiB growth guard even though overwriting a retired slot needs no
cudaMalloc. In `reuseguard1/run.sh` (core-1, source b37adbc) allow
only prompt scans to recycle a matching slot down to the actual 8 GiB
reserve. Retain the full growth margin for allocations, the resident
budget and the 32-pick cutoff across both formats. No change to decode.
Scratch driver SHA-256
`1eda24de407895ff5a632ff2f4d36956e734579189b399208dfe8ed13afae1c5`.
Use the same commands and inputs as mxmargin1 with REUSE_GUARD=0,1,0.

| Arm | First s | Fresh tok/s | Fresh TTFT median [range] s | Reused | Eviction worker s | Upload GiB | Reads GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 32.24 | 1912 | 11.09 [10.55, 13.03] | 52788 | 2.79 | 1008.99 | 1.62 |
| Reuse | 32.41 | 1883 | 11.50 [10.99, 12.50] | 53181 | 2.24 | 1003.77 | 2.40 |
| Return | 34.59 | 2004 | 10.79 [10.29, 11.93] | 52821 | 2.81 | 1011.29 | 0.08 |

The last four columns sum six warm requests. Peak samples reached
90,864 / 89,314 MiB. All 21 initial predictions, logit digests and
per-device TC pick counts matched dense512real2. No boundary swap.
Paired throughput ratios were 0.985 [0.961, 1.011] and 0.940
[0.933, 0.947] using all 46,656 paired bootstrap resamples. Neither
control reproduced the earlier severe churn. The concurrent Maya
download and changing storage reads prevent attributing the difference
to reuse alone. Reject promotion. The original guard remains in place.

GNU time counted 17,713 / 41,006 / 23,986 major faults over the full
processes. Since this includes model startup, b223385 adds process
major and minor fault deltas to prefill_ram and decode_ram on systems
with getrusage. These include all worker threads and any other process
mappings. Use the existing process_storage_read_bytes alongside them.
A major fault does not correspond to a fixed number of SSD bytes.

### One-miss allocation headroom · 16 December 2026

A/B/A in core-1 `winpulse1` under the campaign raw root. Source at
4c4db37 with a scratch-only change in the Python driver. Reuse the
win22build direct FP16 libraries and the seven distinct 21,800-token
prompts from win22a. When a demand miss in prompt scan with slot
reuse entered below the reserve plus 2 MiB, charge another 2 MiB to
the eviction check for this miss only. Keep the actual reserve and
the reuse guard unchanged. The hypothesis was that one more eviction
could restore reuse on subsequent misses without permanent slack.
The instrumented script is in winpulse1/run.sh. The patched driver
has SHA-256 7e7350a4da4b3daca0b67a4ca8b769fce2a8702f4929d050a2d4414d70c29e6f.

| Arm | First TTFT s | Fresh tok/s | Median / worst TTFT s | GPU 1 guard entries | GPU 1 reused slots | Storage GiB |
|---|---:|---:|---:|---:|---:|---:|
| Control | 34.32 | 2,109 | 10.14 / 12.00 | 1,506 | 25,362 | 1.65 |
| One miss | 32.74 | 2,000 | 10.18 / 14.12 | 335 | 26,451 | 7.80 |
| Control | 36.88 | 1,917 | 11.61 / 12.24 | 2,845 | 23,739 | 8.90 |

Fresh rates pool the six remaining prompts. Counts and process
storage reads sum those six prefills. GPU 1 stayed above the actual
reserve at these entries. The extra margin alone triggered 188
evictions. The highest sampled memory was 90,872 / 89,314 MiB
across the controls and 89,128 / 89,314 MiB in the trial. All 21
predictions, full logit digests and per-device selection counts
matched win22a/one with zero sampled swap. Paired bootstrap throughput
ratios were 0.948 [0.901, 0.989] and 1.043 [0.957, 1.118]. Storage
traffic varied during the concurrent GGUF download. No consistent
end-to-end improvement. Retain the original policy.

### Where does it pay to keep an expert? · 16 December 2026

The [wide native trace](inkling2-small-profiling.md#upload-attribution)
shows 0.747 s of exposed upload time in layers 40–47 despite those
layers holding only a quarter of the prompt's upload traffic.
With a single 22,016-row window, every layer competes for the same
two caches. The 32-row threshold was originally tested with smaller
windows. On the first C prompt, before excluding pinned sources,
the first 29 layers alone have 98.3 GiB selected at least 32 times,
versus 80.5 GiB at 96. The last eight layers have 51.6 GiB at 32.
Sum the number of qualifying IDs in each layer of
nativeLtfull/capture/long21800/prompt-0.jsonl, charging 17,915,904
bytes before layer 40 and 32,845,824 thereafter.

Two scratch probes use the same arithmetic, original weights, RAM,
VRAM, 61,432 MiB pin budget, unmapped handoff and seven changing
21,800-token inputs as nativeLtfull/wide. Use each run.sh under the
core-1 campaign root with CUDA e42261697537 and host 2c1ac6dc7d38.
The first request is excluded from all columns except first latency.
Volumes average both devices' combined traffic per remaining request.
Each pilot is one process. No process reads from storage or major
faults over the six changing prompts, and no sampled swap.

| Policy | First s | Fresh tok/s | Median / worst s | Total GiB | MX GiB | Unused GiB |
|---|---:|---:|---:|---:|---:|---:|
| nativeLtfull/wide | 29.94 | 2,208 | 9.51 / 11.24 | 179.46 | 45.11 | 18.10 |
| mxguard96 | 30.16 | 2,231 | 9.47 / 11.29 | 179.84 | 33.46 | 18.32 |
| mxcold1 | 29.99 | 2,224 | 9.49 / 11.21 | 179.62 | 45.16 | 18.03 |

The first pilot used 96 rows for NVFP4 only. This displaced almost
exactly as many bytes as it saved. The second started from the 32-row
control and preferred a same-format cold victim over other cold
victims when reuse was possible. Both preserved the control's
predictions, logit digests and per-GPU selection counts. Neither
justifies a new cache policy. Keep both patches outside the repository.

On TypeScript the control and the second pilot both recycled just
954 slots on GPU 1 out of 4,855 and 4,856 evictions respectively.
Worker time inside eviction reached 1.74 and 1.70 s. With the 96-row
cutoff the churn moved to English, where GPU 1 recycled only 482
of 5,019 evictions. The matching rule cannot help when the free-space
guard prevents reuse. These worker timings overlap other work.

#### Why reuse fell on GPU 1

Same seven-prompt rotation and libraries as nativeLtfull/wide.
In each directory run `bash run.sh` from the campaign root's
named subdirectory. Keep GPU 0 at 74 GiB and vary only the GPU 1
expert payload limit. Fresh slots count physical uploads that
did not reuse a retired slot, including prefetch. The slot counters
in `summarize(path, solo_turnover=True)` check byte divisibility
for each weight format, recycling against evictions and total
uploads against the demand and prediction counters.

| Run | GPU 1 cap GiB | Peak payload GiB | Fresh slots on TypeScript | Six fresh tok/s | Worst s |
|---|---:|---:|---:|---:|---:|
| nativeLtfull | 80 | 67.660 | 3,846 | 2,208 | 11.24 |
| mxcap68 | 68 | 67.660 | 3,846 | 2,208 | 11.25 |
| mxcap66 | 66 | 65.991 | 3,844 | 2,212 | 11.22 |

The lower limit constrained peak residency yet left the same stall.
In mxwhy1, log counters at each demand miss using the existing
free-memory observation. See trace-1.jsonl, snapshots 4 and 7.
On English, 813 misses saw less than 8,194 MiB free. On TypeScript
3,600 of 4,800 misses did. Both minima were 8,193.88 MiB. No
observation on those two prompts was below the 8,192 MiB reserve
on GPU 1. Its payload peaked at 64.47 GiB during the latter prompt.
The growth margin was blocking even same-size reuse. Other phases
did see free memory below the reserve, including GPU 0 at the start
of English. This reserve governs expert allocation only.

#### Apply the growth margin only to growth in a prompt scan

Repeat the 16K reuse experiment at the 22,016-row reservation on
the wide four-component build. For an identical-size retired slot
allow overwrite when free memory is at least the reserve and live
payload is within budget. Keep the 2 MiB margin for allocations.
The test driver requires slot reuse, scan retention and one prediction.
Default, decode and lookahead paths keep their existing guard.

Run the nativeLtfull/wide configuration with the extended campaign,
`SCAN_KEEP_ROWS=32` and `SCAN_RECYCLE=0` or `1`. See mxguardQual22/run.sh
for the integrated switch. mxreuse1 used an equivalent scratch edit.
Compare turnover_identity after checking and removing only the
experiment field (scan_recycle=reserve-only-v1 in the integrated run).
All arms use unmapped peer transfers. Worker eviction seconds sum
GPU 1's host-side eviction time over the six changing prompts.

| Run | Recycle at reserve | First s | Fresh tok/s | Median / worst s | GPU 1 fresh slots | Eviction s | Mean upload GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| nativeLtfull/wide | Off | 29.94 | 2,208 | 9.51 / 11.24 | 6,253 | 3.67 | 179.46 |
| mxreuse1 | On | 29.98 | 2,290 | 9.48 / 10.10 | 1,682 | 1.55 | 179.01 |
| mxguardReturn22 | Off | 29.99 | 2,209 | 9.51 / 11.25 | 6,256 | 3.63 | 179.46 |
| mxguardQual22 | On | 29.98 | 2,289 | 9.50 / 10.07 | 1,682 | 1.52 | 179.02 |

All four rotations agreed on predictions, final logit hashes and
per-device assignment counts across seven prompts. No swap at
prompt boundaries. No process storage reads or major faults on
the six fresh prompts. Both the return control and integrated run
peaked at 90,850 / 89,314 MiB. On TypeScript, GPU 1 needed 272
fresh slots versus 3,844 in the return control. The first two warm
requests account for nearly all the 3.6% pooled gain. The median
changed by just 15 ms. Keep the switch experimental given the
earlier 16K reversal and limited prompt mix. This measures prefill
through first prediction only. No decode or model-quality claim.

### Ordering predicted uploads on the four-component path

The previous prompt's first-use order reaches the router cutoff
with about 18 GiB of unused predictions and 61 GiB still to upload
on demand. A perfect predictor at the same speculative byte volume
could convert at most those 18 GiB into earlier useful transfers.
Even that assumes no changes in residency. Dividing by the measured
107.1 GiB/s aggregate pinned bandwidth gives 168 ms of ideal copy
work. Pageable sources can take longer. Critical-path savings depend
on overlap. See [upload attribution](inkling2-small-profiling.md#upload-attribution).

Starting from d2eb72d, keep the mxguardQual22 setup, with scan
recycling, router cutoff, identical GPU libraries and RAM limits.
Use each trial's run.sh in its own directory. All order changes
were isolated to the test driver. Each policy observes completed
routes only. No prediction participates in numerical selection.

* mxpriorRank22 sorts the prior window's IDs by descending picks
  with first-use tie breaking, building a second Counter.
* mxpriorUnion22 appends IDs from one further window back that
  were absent on the last visit, retaining first-use order.
* mxpriorHist22 uses the pick histogram already needed for cache
  retention to supply both prefetch accounting and frequency order.
* mxpriorHistBase22 supplies the same histogram but keeps first-use
  order. Both histogram pilots still deduplicate for RAM checks.

One first prompt and six changing 21,800-token inputs per process.
GiB per changing input, averaged across requests and summed over GPUs.

| Trial | First s | Fresh tok/s | Median / max s | H2D | Unused | Demand |
|---|---:|---:|---:|---:|---:|---:|
| mxguardQual22 | 29.98 | 2,289 | 9.50 / 10.07 | 179.02 | 17.74 | 60.53 |
| mxpriorRank22 | 30.18 | 2,264 | 9.62 / 10.16 | 177.64 | 16.41 | 59.16 |
| mxpriorUnion22 | 29.96 | 2,289 | 9.60 / 9.98 | 182.22 | 20.94 | 56.29 |
| mxpriorHist22 | 29.89 | 2,320 | 9.39 / 9.89 | 177.63 | 16.40 | 59.14 |
| mxpriorHistBase22 | 30.08 | 2,314 | 9.40 / 9.93 | 179.01 | 17.74 | 60.58 |

Predictions, final logit digests and both GPU assignment counts
matched for every input. No sampled swap, and zero process reads
from storage or major faults on the changing prompts. The union
moved 4.24 GiB off demand while increasing total traffic and leaving
throughput flat. Ranking saved 1.34 GiB of unused transfers against
the histogram control but improved rate by only 0.23% in one trial.
Neither ordering change merits integration. Keep first-use order.

### Reserve source pinning for decode misses · 2026-12-16

First-touch pinning served none of the warm Hungarian decode traffic
in the short MTP panel. A 64-token prompt loaded 104.66 GiB of expert
payloads before the first prediction, more than the entire 61,432 MiB
pin allowance. Most of the pinned backing therefore benefited prefill.
At the measured 53.55 GiB/s per link, 19.37 GiB of serial Hungarian
greedy uploads alone would take at least 362 ms even with all sources
pinned. At 27.54 GiB/s the same division gives 703 ms. This is a
copy model. It excludes submission overhead, cache work and overlap.

**Experiment.** The stage owner disallows new pinned RAM destinations
during prefill. The existing pinned allocation budget is available
again on the first decode step. A RAM hit never changes backing.
Experts already pinned remain available in later prefills and
evictions still release them. The scoped override unwinds even on
a failed asynchronous read window. No prompt identity or future
route is used. GPU LRU, precision, CUDA libraries, model and host
limits are unchanged. This option is restricted to the single-request
qualification driver. It does not change independent batching.

On core-1 use the [grouped verifier setup](inkling2-small-results.md#group-the-two-temporal-target-rows-for-small-mtp)
with checkout 3de2aee plus this change. Set OUT to a separate new
directory per arm and use the generation and verification JSON for
the same process configuration. To run the full control ladder use

```sh
SUITE=held MTP_DRAFT_REUSE=1 MTP_TOKEN_ONLY=1 MTP_GROUPED=1 \
    DECODE_PIN=1 NO_PEER_ACCESS=1 bash tools/benchmark_small_campaign.sh mtp
```

Set DECODE_PIN=0 for first touch. Actual runs used the shortened
mtpPin1 and mtpPinCtrl run.sh / quick.sh scripts in that order.
Each ran greedy and grouped MTP in separate processes with the
same target library 9400a83d3c37 and host 9ddb0a9c8734. The
grouped arm checked the same-policy greedy control. From each
directory run `bash ../mtpPin1/review.sh` to compare with the
previously qualified mtpgroupQual result. All 896 tokens and
committed logit digests matched per arm, as did all 490 MTP
proposal dispositions. Prefix reuse disabled. Each median covers
six warm runs, 64 input and 64 output tokens, 63 useful transitions.

| Prompt / method | Decode tok/s | Pinned decode GiB | Total decode GiB | Prefill s | Request s | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| Hungarian greedy | 23.22 → 28.74 | 0 → 19.35 | 19.37 → 19.35 | 1.917 → 2.528 | 4.630 → 4.722 | 58.14 → 42.12 |
| Hungarian MTP | 21.73 → 28.20 | 0 → 25.20 | 25.23 → 25.20 | 1.962 → 2.613 | 4.864 → 4.848 | 101.44 → 70.04 |
| Math greedy | 27.98 → 30.83 | 0.83 → 8.32 | 10.12 → 10.12 | 2.164 → 2.155 | 4.415 → 4.199 | 45.37 → 37.18 |
| Math MTP | 33.11 → 36.92 | 1.24 → 8.32 | 10.50 → 10.49 | 2.138 → 2.128 | 4.039 → 3.835 | 85.09 → 67.71 |

Arrows show first touch → decode reservation. P95 measures greedy
token intervals or MTP block durations respectively. Median request
time includes prefill through first prediction and all subsequent
decode. Small differences in total payload remain. The measured
Hungarian greedy decode gain exceeds the simple copy-time delta.
No isolated PCIe speedup can be inferred from these wall timings.

The first Hungarian TTFT fell from 18.31 to 11.91 s for greedy
and 18.25 to 11.46 s for MTP. Allocation work moved into decode.
First-request decode took 9.05 → 10.16 s and 9.18 → 11.40 s.
The worst interval on those cold requests rose from 303 to 338 ms
and from 371 to 520 ms respectively. Peak pinned payload fell
from 59.98 GiB to 36.62 / 42.16 GiB. Maximum sampled GPU usage was
89,150 / 89,108 MiB and max RSS 208,483,064 KiB. No swaps. The
control recorded no filesystem inputs. The trial recorded 12,799,816
and 330,888 GNU time filesystem inputs. All warm greedy requests had
zero measured process storage reads. Repetition and differing cold
I/O make this insufficient evidence for a default change.

#### Changing requests · first touch remains the default

Use the same host, CUDA library and held hardware settings with
turn1/turnover/panel linked as turnover/panel. File SHA-256
`6d8b38219fb386658f9c61abc4d5934f31f29df1865bee6a03746d7d04f888b8`.
Raw evidence under mtpPinTurn includes run.sh, review.sh, process
timings, GPU samples and both reports. The comparison rejects
configuration changes outside pin placement, mismatched outputs,
repeated prompts and unreconciled transfer counters.

```sh
for arm in 0 1; do
    DECODE_PIN=$arm OUT="$PWD/arm$arm" NO_PEER_ACCESS=1 \
        bash tools/benchmark_small_campaign.sh affinity-reference
done
python3 -B tools/benchmark_small_campaign.py compare-decode-pins \
    arm0/reference/generation.json arm1/reference/generation.json
```

All 28 distinct 128-token inputs matched across arms on 3,584
generated tokens and every committed logit digest. The table
pools requests 2–28, counting 3,429 useful decode transitions.
This is the short FP32 verification campaign's greedy target with
128-row prefill, separate from the long NVFP4x4 prompt benchmarks.

| Measure | First touch | Decode reservation |
|---|---:|---:|
| First request including prefill, s | 40.65 | 45.90 |
| Remaining prefill total, s | 148.73 | 154.73 |
| Remaining decode total, s | 182.19 | 186.28 |
| Remaining requests total, s | 330.92 | 341.01 |
| Decode tok/s | 18.82 | 18.41 |
| Token p95, ms | 86.4 | 95.3 |
| Pinned / total prefill GiB | 545.10 / 2,687.36 | 348.29 / 2,687.33 |
| Pinned / total decode GiB | 344.39 / 1,352.35 | 340.70 / 1,352.20 |
| Process storage reads, GiB | 92.12 | 150.60 |

Sampled GPU peaks were 85,728 / 89,108 MiB and 85,728 / 90,872 MiB.
Peak RSS was 357,866,492 and 364,606,876 KiB. Both processes reported
zero swaps. System-wide swap in use rose by about 2 MiB during the
trial. Peak expert pinning stayed below 60 GiB in both arms.

One process per arm and unequal storage reads limit causal attribution.
In the last 20 requests neither arm spent time allocating pins. Storage
reads were closer at 19.50 / 21.15 GiB. Reserving pins then saved 0.85 s
in decode and lost 3.44 s in prefill. Across the 27 post-startup
requests only six improved end to end. Pinning on the first decode
miss predicts future transfers poorly when prompts change. Keep
DECODE_PIN as a qualification switch for repeat workload studies.
Reject it as a general replacement for first-touch allocation.

### Resetting popularity on independent solo requests · 16 December 2026

Does clearing expert popularity at a request boundary preserve useful
resident weights while limiting pollution from the previous workload?
Reuse first-touch pinning, the same RAM cache and the same GPU slots.
Rebuild frequency queues from the surviving keys, with every score
initially zero. Charge the rebuild to prefill. Count each expert at
most once per 64 prompt rows and break ties by evicting the newest
unprotected entry. The default stays LRU.

First replay the development capture after checking it against the
first-touch control. Use the campaign raw root from the previous
experiment. Sum gpu0 and gpu1 per phase for requests 2–28. Start
empty and process the first request before measuring the remainder.

```bash
PYTHONPATH=test:tools python3 -B tools/replay_small_turnover.py \
    "$RAW/turncap1/result/reference" "$RAW/mtpPinTurn/arm0/reference" --solo
```

| Simulated GPU admission | Prefill GiB | Decode GiB |
|---|---:|---:|
| LRU | 2,630.41 | 1,282.61 |
| Keep scores across requests | 1,693.78 | 2,547.81 |
| Divide scores by four between requests | 1,994.39 | 1,702.17 |
| Reset between requests | 2,459.87 | 1,192.28 |

The payload model in soloCache1/solo.jsonl ignores slot fragmentation,
allocator pressure and transfer timing. Only reset reduced traffic in
both phases. Qualify it against LRU on core-1 using the same short
FP32 greedy target and budgets as the decode pinning trial. These are
independent 128-input, 128-output requests with no prefix reuse. The
native four-component long-prompt results are reported separately
in [prefill](inkling2-small-prefill.md).

```bash
for arm in reset lru; do
    SOLO_ADMISSION=$arm OUT="$PWD/$arm" NO_PEER_ACCESS=1 \
        bash tools/benchmark_small_campaign.sh affinity-reference
done
python3 -B tools/benchmark_small_campaign.py compare-solo-admission \
    lru/reference/generation.json reset/reference/generation.json
```

Development compares mtpPinTurn/arm0 with soloReset1/scored on
turn1/turnover. The second panel uses affinity2/turnover in
soloResetHeld, running reset first, then LRU. Each directory includes
run.sh and the candidate directories include review.sh. The second
panel shuffles different C, CUDA, Python and Markdown inputs.

Both comparisons matched every output token and committed logit digest
(56 requests, 7,168 tokens). Except for the first row, pool requests
2–28 separately by panel with 3,429 decode intervals per arm.

| Measure | Development LRU | Reset | Second LRU | Reset |
|---|---:|---:|---:|---:|
| First request total, s | 40.65 | 47.09 | 48.16 | 46.26 |
| Prefill total, s | 148.73 | 148.03 | 122.97 | 146.40 |
| Decode total, s | 182.19 | 178.86 | 180.81 | 185.93 |
| Combined, s | 330.92 | 326.89 | 303.78 | 332.33 |
| Decode tok/s | 18.82 | 19.17 | 18.96 | 18.44 |
| Token p95, ms | 86.42 | 84.77 | 84.56 | 88.55 |
| Prefill uploads, GiB | 2,687.36 | 2,530.66 | 2,144.14 | 2,194.16 |
| Decode uploads, GiB | 1,352.35 | 1,246.43 | 1,373.28 | 1,275.78 |
| Process storage reads, GiB | 92.12 | 44.02 | 122.81 | 112.93 |

Peak GPU use sampled 85,728 / 89,108 MiB except for development
reset where GPU 1 reached 90,848 MiB. Peak host RSS in table order
was 357,866,492 / 364,663,144 / 357,945,000 / 351,247,516 KiB.
All processes reported zero swaps. Storage reads varied substantially
across the single process per arm, particularly during startup.

Reset won 22 of 27 development requests and saved 1.2% overall after
startup. On request 24 the sum of prefill copy timers rose from 4.63
to 8.80 seconds despite 6.43 GiB fewer uploads. The second panel
lost 9.4% overall, including a 13.99 s outlier. Even over its last
20 requests reset lost 5.45 s and won only five. Lower decode bytes
alone did not predict time saved. Reject reset as the default and
keep the option confined to qualification.

## Four-component prefill to grouped MTP1 · 16 December 2026

The [native MTP qualification](inkling2-small-results.md#four-component-native-prefill-into-mtp1-16-december-2026)
found 922 MiB of expert uploads per committed documentation transition.
How much comes from handing the even/odd prefill stripes to a 24/24
layer-owned decode? Check the first verification, the next three
and the rest separately. Each step commits one or two tokens.
The C prompt commits eight tokens in its first four steps. The
documentation prompt commits four. The latter transfers 18.27 GiB
over those steps, about 16% of its decode traffic. Even eliminating
all four transfers would leave substantial work in the next 75 steps.

These are scratch interventions on ebff448. They reuse the existing
CUDA library, model, 128+128 corpus, unmapped peers and memory budgets.
All trials retain the scalar local tail. The first generation of each
input is excluded from warm medians. A subsequent prompt can benefit
from expert residency, with no reuse of KV or previous outputs.

* Local uses the qualified prefill scan and prioritizes evicting
  off-stage layers at the handoff.
* Stripe preserves prefill placement for two-row verification. Pass
  `striped=True, parallel=True` to the existing pair projection,
  bind the stripe entry point and omit the handoff recency change.
  Refill both GPUs concurrently when both sides miss with RAM backing.
  Scatter contributions into their original slots before the ordered
  reduction. Both positions still advance one convolution history.
* Owner uses local decode. During prompt scan, mark the completed
  layer's expert slots cold on the GPU that will not own it in
  decode. Use the existing scan queue, protecting the active layer.
* Demand uses Stripe with cold priority for slots selected fewer
  than four times in the just-processed layer, regardless of pinning.
  This threshold is specific to the 128-row experiment.

The raw root is `campaign-1797288641400` on core-1. Compare
`tcMtpGroupCorpus`, `tcMtpStripeC1`, `tcMtpOwnerC1` and
`tcMtpRankC1` respectively. The experiment identifiers and edits are
in each experimental directory's `placement` and `run.sh`. The
scratch JSON inherits the control's numerical labels. Use those
directory identifiers to distinguish physical placement. Replay
the accounting from each directory using the checker at 385321c.

```sh
python3 -B "$repo/tools/benchmark_small_campaign.py" compare-mtp \
    verify/greedy/generation.json verify/mtp_grouped/verification.json \
    --separate verify/mtp_token/verification.json >handoffSummary.json
```

Times are warm medians over six runs. Total is the median of each
request's TTFT plus decode. p99 is pooled verification block time
including proposal, target and commit. It measures internal steps,
which can deliver multiple tokens together.

| Prompt | Placement | Prompt GiB | Decode MiB/transition | First 4 steps GiB | TTFT s | Decode tok/s [range] | Total s | p99 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C | Local | 110.55 | 673.66 | 21.19 | 5.351 | 19.837 [19.823–19.858] | 11.751 | 452.5 |
| C | Owner | 110.55 | 665.10 | 20.64 | 5.342 | 20.015 [19.960–20.025] | 11.693 | 448.3 |
| C | Stripe | 63.62 | 758.19 | 27.17 | 2.749 | 18.260 [18.223–18.283] | 9.705 | 505.0 |
| C | Demand | 64.82 | 485.36 | 5.62 | 2.786 | 23.617 [23.600–23.645] | 8.163 | 196.5 |
| Docs | Local | 107.17 | 922.37 | 18.27 | 4.058 | 14.675 [14.654–14.683] | 12.712 | 409.7 |
| Docs | Owner | 107.17 | 914.10 | 17.93 | 4.061 | 14.809 [14.801–14.819] | 12.637 | 388.7 |
| Docs | Stripe | 72.62 | 959.93 | 21.32 | 2.533 | 13.742 [13.731–13.767] | 11.777 | 444.4 |
| Docs | Demand | 72.18 | 678.24 | 5.09 | 2.467 | 16.595 [16.576–16.601] | 10.120 | 213.0 |

Reject Owner. It improved total time by less than 1% in both cases.
Stripe cut the cost of the following prefill, but increased decode
traffic and slowed verification. Demand retained that prefill advantage
and recovered much of the first four steps. Their cumulative target
time fell from 1,201 to 383 ms on C and 1,038 to 389 ms on docs
versus Local. After those steps docs still uploaded 658 MiB per
transition and spent 6.75 seconds in the target. Further handoff
work alone cannot address most of this cost.

All three alternatives reproduced each local run's prefill digest,
per-device TC counts, committed logit digest, tokens, proposals,
acceptances, corrections and discards. Maximum observed VRAM across
the four arms was 89,988 / 89,992 MiB. Maximum process RSS was
278,522,372 KiB. No reported process swaps. The first cold C request
took about 24.9 s locally and 23.5 s with Demand. Warm TTFT savings
depend on expert reuse across requests.

### Integrated candidate

Use the native MTP recipe with `MTP_GROUPED=1 MTP_STRIPED=1`.
The last arm adds `--verify-grouped --verify-striped`. It reuses
the ordered pair reduction for two consecutive target rows,
advances one history and checks the same greedy target as Local.
The `native_target` field identifies the greedy comparison profile.
The verifier's actual placement is `target_experts=temporal-stripe-keep4-v1`.
Remote picks count selected expert slots on the other GPU. Parallel
refills count layer visits with simultaneous RAM-backed refill work.
The checker rejects inconsistent prefill evidence and invalid counts.

Recheck the integrated arm against the saved controls in
`tcMtpKeepDev1` and `tcMtpKeepCorpus1`. Each uses symlinks to the
completed local arms, a new process for the candidate and no prompt
prefix cache. Both used the same binary hashes as native MTP.
Run the command above with `verify/mtp_striped/verification.json`
as candidate. The timings are sequential comparisons on four unique
prompts with alternating repetitions. Only C and docs informed the
selection between these three placement experiments.

| Input | Decode tok/s [range] | vs Local | TTFT s | Total s | p99 ms | Remote picks | Parallel refills |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev A | 23.572 [23.521–23.597] | +24.4% | 3.416 | 8.802 | 230.3 | 23,664 | 441 |
| Dev B | 25.434 [25.286–25.465] | +24.5% | 2.345 | 7.343 | 213.3 | 24,125 | 298 |
| C | 23.583 [23.529–23.605] | +18.9% | 2.781 | 8.168 | 193.4 | 23,795 | 478 |
| Docs | 16.561 [16.554–16.574] | +12.9% | 2.465 | 10.134 | 212.6 | 28,460 | 768 |

The integrated candidate matched 3,584 committed token IDs and
all 28 prefill and continuation digests against same-profile greedy.
Every proposal and disposition matched grouped Local, including
266 discarded positions. Peak sampled GPU usage was 89,508 / 89,386
MiB with maximum process RSS 278,515,696 KiB and no reported swaps.
Docs exceeded greedy's 15.876 tok/s on this panel. That comparison
combines speculation and placement. Local versus Demand holds
speculation fixed. Keep Demand available only for explicit Small
qualification. A 128-row selection threshold needs separate
evaluation at larger widths, on unseen prompts and under concurrent
requests before extending it beyond this driver.

## Does short-prompt retention transfer to concurrent 8K requests?

16 December 2026. Keep two independent histories, the existing
protected paired decode policy and sequential prefill. The
[128-token temporal verifier](#integrated-candidate) encouraged
retaining frequently selected experts regardless of pinned backing.
Here each lane has its own prompt histogram. At the end of each
prefill layer the second prompt can change the priority assigned by
the first. Decode still ranks the surviving slots by combined demand
and protects repeated hits up to 90% of initial resident payload.

### Working set estimate

Use the earlier dense512residency trace only to size candidates. It
has different arithmetic from this live NVFP4x4 run. The replay in
b5c0f8b checks both prompt inventories, uploaded bytes and decode
routes. Count one payload per expert selected at least N times by
either prompt. Measure separately what fraction of each lane's later
decode selections its own frequent set covers. This is potential
reuse. Eviction and misses can still occur.

```sh
PYTHONPATH=test:tools python3 -B tools/replay_small_continuation.py \
  "$RAW/dense512residency/protected/pair8192" --joint --prompt-union \
  --prompt-cutoffs 32 128 192 256
```

| Threshold | C/docs GiB GPU 0 / 1 | C/docs coverage % | Python/CUDA GiB GPU 0 / 1 | Python/CUDA coverage % |
|---|---:|---:|---:|---:|
| 32, prioritize pageable | 103.7 / 103.5 | 79.1 / 78.2 | 97.3 / 96.0 | 79.2 / 78.4 |
| 32, include pinned | 125.1 / 125.7 | 98.2 / 96.7 | 117.1 / 117.1 | 97.9 / 97.1 |
| 128, include pinned | 85.7 / 85.9 | 88.2 / 84.1 | 76.0 / 75.1 | 88.2 / 84.9 |
| 192, include pinned | 67.6 / 69.1 | 80.7 / 76.6 | 58.8 / 58.2 | 80.5 / 76.2 |
| 256, include pinned | 54.7 / 54.5 | 73.7 / 69.6 | 46.5 / 46.3 | 73.5 / 68.8 |

A proportional cutoff of 256 (4 × 8192 / 128) leaves substantial
space under the historical ~141 GiB combined resident payload.
At 128, the combined set for C/docs exceeds both cards' expert
budgets. The 192 case targets the space between these extremes.

### Live qualification

Use the prior core-1 campaign root, source 868c37f, the
`nativeLtpair/nv.so` four-component library and
`dense512pair/layerhost.so`. Each trial takes the same lock,
verifies corpus hashes, and uses an empty process with unmapped
peer transfers, 61,432 MiB pin cap and 8 GiB reserve per card.
The raw run.sh and trial.sh record the exact invocations. After
loading native07/env.sh, setting the two binaries and linking the
verified corpus, the main benchmark settings are

```sh
MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 EXPERT_PINNED_MIB=61432 \
  OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 LENGTH=8192 REPEAT=3 SUITE=dev \
  TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 TC_TURNOVER=corpus TC_PAIR=protected \
  SCAN_KEEP_ROWS="$cutoff" OUT="$PWD/protected" bash tools/benchmark_small_campaign.sh extended
```

The control automatically ranks pinned slots cold. The other
directories include keep.patch to set scan_keep_pinned and pass
the configured cutoff to both device caches. The scratch JSON
records the threshold. The placement file identifies the pin
policy. The checker verifies the exact threshold change against
the 32-row serial oracle before comparing all other settings.

Exclude the initial 8,192 / 8,191 pair from timing. Pool two warm
pairs with 32,768 input tokens, 508 committed transitions and 512
outputs including the first prediction per lane. Prompt throughput
sums the sequential prefill intervals. Decode throughput is aggregate.
Per-lane intervals include lane zero waiting through the second
prompt. Storage reads are process byte counters over measured pairs.

| Raw directory | Cutoff | Prompt GiB | Decode MiB/transition | Prefill tok/s | Decode tok/s | Output/s | ITL p50/p95/p99/max ms |
|---|---|---:|---:|---:|---:|---:|---|
| tcKeepPairA | 32 control | 726.03 | 847.39 | 958.51 | 15.96 | 7.74 | 121/187/259/8837 |
| tcKeepPairB | 32 pinned | 703.12 | 855.99 | 1044.86 | 15.78 | 8.04 | 120/194/260/8125 |
| tcKeepPairC | 256 pinned | 708.18 | 831.11 | 998.49 | 16.01 | 7.92 | 119/189/234/9220 |
| tcKeepPairD | 128 pinned | 705.04 | 797.82 | 1031.45 | 16.31 | 8.12 | 117/183/221/7981 |
| tcKeepPairReturn | 32 control | 726.04 | 847.39 | 1050.25 | 16.11 | 8.15 | 120/184/247/8020 |
| tcKeepPairE | 192 pinned | 706.13 | 817.73 | 1038.76 | 16.13 | 8.11 | 118/185/226/7954 |

The first control read 14,212,218,880 bytes during measured prefill
and 64,241,664 during decode. Every other arm recorded zero for both.
Use the return control for warm comparisons. Its C/docs TTFT was
8.84 / 16.52 s and Python/CUDA TTFT was 7.88 / 14.79 s. At cutoff
128 the corresponding values were 8.91 / 16.67 s and 7.66 / 15.21 s.
The 128 case reduced prompt and decode bytes by 2.9% and 5.8%.
It uploaded only 69.39 GiB of pinned weights during decode versus
93.83 GiB on the return control. Pageable decode traffic was
essentially unchanged at about 326.5 GiB. Most of the bytes saved
were from the cheaper tier.

The handoff is a limited optimization target for this panel. From
the second lane's initial emission to its fifth emission, the return
control spent 5.41% and 6.41% of decode time. At 128 those fractions
fell to 4.30% and 5.02%. Even making the first four steps free would
leave at least 93% of the current decode time. For the other lane,
the roughly eight-second stall is dominated by the second prefill.
A different cache threshold cannot remove that ordering constraint.

All 36 histories matched the six serial controls in
`nativeLtpair/serial/pair8192/generation.json` on 4,608 generated
IDs, prefill and committed logit digests and per-GPU Tensor Core counts.
The paired checks passed prompt and decode accounting, emission order
and zero boundary swap. Sampled peaks across all arms reached
90,874 / 91,264 MiB on the GPUs and 379,965,512 KiB process RSS.
These six runs used the same six histories. Two measured pairs per
arm cannot support production tail or statistical significance claims.

**Decision.** Leave the paired policy unchanged. No trial improved
output per wall second over the return control. The best decode result
was only 1.24% higher and came with a longer combined prefill.
Keep the short MTP result scoped to its own profile. The
[stage overlap experiment](inkling2-small-batching.md#four-component-nvfp4x4-admission-and-decode-scheduling)
remains a stronger lead for throughput.
