# Small prefill at matched lengths

**Decision.** The standalone long-prompt rate reproduced within 1% of
the original. The persistent worker is within 4.1% of standalone on the
tested 8K panel. Prioritize expert transfer overlap before widening batches.
Keep long-prompt qualification open for the persistent worker.

## Scope and controls

The [2,344 tok/s result](../inkling2-small-competitive-assessment.md#matched-native-nvfp4x4-rotation-after-prompt-scan-changes)
used the single-request research driver, one initial request, six different
21,800-token prompts and 14 revisits. The [701 tok/s panel](pair-packed.md)
used two independent requests with either 5,632 or 8,192 total input rows.
Those numbers alone cannot measure a regression.

Use the same dual RTX PRO 6000 Blackwell Max-Q workstation, CUDA 13.5.37,
original Small checkpoint at 885d78bf and accelerated arithmetic. All
measurements start after model initialization and end after the first
prediction. Report the first request separately. For a panel, divide the
sum of input tokens by the sum of elapsed seconds. Reset all sequence
state, disable prefix reuse and allow immutable expert residency to change.
The standalone and persistent processes have different expert-cache
policies, memory budgets and host code. No CPU or GPU clock locking.

1. Rebuild the historical long-prompt configuration with the Small
   sources at `9e39efc4090c8f741252629bbfc1e58a026ec061`. Compare all
   21 predictions, hashes and per-GPU pick counts with the archive.
2. Run the same standalone driver on the first 8,192 tokens of each of
   those seven prompts. Validate token IDs by exact prefix comparison.
3. Feed those exact 8K prompts to the P4 worker, one active lane at a
   time. Reserve the usual two histories. Require the standalone greedy
   ID and full logit digest. The worker's current 8K admission limit
   prevents a direct 21.8K comparison.
4. For three of those prompts, additionally run two independent 4K
   prefixes using the first and second halves of the input. Bracket each
   grouped run with two contiguous 8K forwards. Check each packed output
   against its own isolated half. Contiguous 8K attention sees across
   the split. The second independent half starts at position zero.
   Equal input IDs and row counts do not imply identical attention work,
   routing or outputs across those two layouts.
5. Collect a separate Nsight Systems trace in a new worker. Exclude its
   timings from the benchmark. Measure expert staging from before demand
   grouping through both upload drains. Count device activity as a union
   across GPUs. Stage duration can overlap GPU computation. The reported
   idle intervals cover gaps between recorded kernels and copies.

## Fresh inputs

| Driver | Input | First request | Fresh median / range, s | Fresh tok/s | Mean expert upload, GiB |
|---|---:|---:|---:|---:|---:|
| Archived historical run | 21,800 | 29.72 s | 9.29 / 8.92–9.74 | 2,344 | 179.03 |
| Current sources, long configuration | 21,800 | 31.76 s | 10.52 / 9.29–11.71 | 2,055 | 177.61 |
| Archived binaries, control rerun | 21,800 | 30.82 s | 9.34 / 8.94–10.01 | 2,323 | 178.96 |
| Current sources, control rerun | 21,800 | 30.73 s | 9.34 / 8.97–9.94 | 2,325 | 179.01 |
| Same configuration, exact prefixes | 8,192 | 31.13 s | 7.04 / 5.92–8.30 | 1,147 | 153.43 |
| P4 worker, one active lane | 8,192 | 13.11 s | 7.50 / 6.91–7.77 | 1,100 | 131.59 |

The first long replay matched the original token IDs, complete first-logit
hashes and per-device assignment totals on 21/21 requests. Revisits ran
at 2,265 tok/s versus 2,335 historically. The fresh pass had 3.43 GiB of
process storage reads versus zero historically. These counters do not
identify a unique cause of the timing difference.

Back-to-back controls ran the archived build first and the current build
second in fresh processes. Each replayed the initial prompt and six fresh
prompts. Both matched all seven archived predictions, logit hashes and
per-device assignment totals. Both recorded zero fresh process storage
reads and zero prompt swap. Throughput differed by 0.1%. The initial
12.3% slowdown did not repeat. One ordered comparison cannot establish
a speedup or rule out sensitivity to system load.

The 8K prefixes retain 86% of standalone expert upload volume with only
38% of the tokens. Using the first long replay, fresh rates differ by 44% on the same driver
when shortening the prompt. The extra 13,608 tokens cost 3.47 seconds
on average. That difference includes changes in routing and attention.
It is not a general marginal token cost.

All seven 8K P4 first tokens and full logit digests matched standalone.
The fresh rate was 4.1% lower. P4 took longer on three prompts, less on
three. Standalone averaged 48.76 GiB of pinned uploads per fresh prefix
under its 61,432 MiB pin budget. P4 uses the mapped checkpoint directly
for prefill, with a 16 MiB explicit pinned buffer budget. Its process
read-byte and major-fault counts were stable in samples across the six
fresh inputs. Standalone recorded 1.80 GiB of fresh process reads.
These runs compare two configurations, with no causal isolation of pinning.
They do not establish a general four-percent regression or parity margin.

## Same token IDs, different sequence boundaries

The three fixtures use the second through fourth prompts of the 8K run.
Each input was processed as one 8K prompt, as two independent 4K requests
one at a time, and as those same two requests in a shared pass. The serial
time sums the two isolated calls. The contiguous result averages the calls
immediately before and after the shared pass.

| Fixture | One context, s | Two packed, s | Two serial, s | One / packed / serial expert GiB |
|---|---:|---:|---:|---:|
| 1 | 7.24 | 8.06 | 12.02 | 125.8 / 136.1 / 235.6 |
| 2 | 7.05 | 7.80 | 12.29 | 120.2 / 129.6 / 242.2 |
| 3 | 7.36 | 8.01 | 12.16 | 128.6 / 134.8 / 239.0 |
| Pooled input tok/s | 1,135 | 1,030 | 674 | |

Two packed requests achieved 52.9% higher aggregate prefill throughput
than the same two independent requests processed serially. All six packed
first predictions and logit hashes matched the independent halves. All six
contiguous controls matched the standalone reference. The packed layout
was 9.2% below the one-context throughput. Changed causal histories and
expert demand confound the cost of packing itself.

This comparison generated only one prediction per context. The first
serial caller received output after about six seconds, earlier than either
packed caller. The prior 701 tok/s workload includes shorter total lengths
and transitions across unrelated inputs. These three fixtures reuse the
same underlying token IDs in adjacent trials. Neither panel measures HTTP,
decode throughput or arbitrary long-prompt admission.

## Nsight Systems attribution

A new process repeated fixture 1 with profiling enabled only for the
contiguous and packed forwards. Both passed the same output checks.
The first four timing rows partition wall time. GPU activity covers
the union of recorded kernels and memory copies on the named device.
Expert bytes were reconciled separately on each GPU with the C counters.

| Measured quantity | One 8K | Two 4K packed |
|---|---:|---:|
| Kernel only, s | 1.887 | 2.188 |
| Copy only, s | 3.980 | 4.512 |
| Kernel and copy overlap, s | 0.767 | 0.770 |
| Neither GPU recorded compute or copy, s | 0.739 | 0.697 |
| Total traced wall time, s | 7.373 | 8.167 |
| GPU 0 / GPU 1 active, s | 5.047 / 4.948 | 5.620 / 5.525 |
| Both GPUs active, s | 3.359 | 3.675 |
| Kernel launches | 175,111 | 182,125 |
| Host staging spans, 48 layers, s | 4.886 | 5.302 |
| Expert payload, GiB | 124.30 | 135.24 |
| Expert upload with no kernel on either GPU, s | 3.820 | 4.243 |
| Expert upload overlapping a kernel, s | 0.765 | 0.768 |
| Aggregate expert GiB/s during upload intervals | 27.11 | 26.99 |

The main measured cost was moving experts. Both layouts spent about
52% of traced wall time copying expert data without simultaneous kernels.
Only 15–17% of expert DMA time overlapped compute. Nsight classified
all matching expert banks as pageable. The upload rate divides bytes
by the union of expert-copy intervals, counting concurrent copies once.
It excludes gaps in staging. No isolated pinning A/B was performed.

The packed trace took 793 ms longer. Copy-only time rose by 532 ms,
kernel-only time by 300 ms, overlap by 3 ms, and idle time fell by 41 ms.
Expert uploads without compute accounted for 423 ms of the copy-only
increase. Some of these intervals can include concurrent non-expert DMA.
The extra 10.94 GiB of expert uploads alone represents about 405 ms
at the observed rate. Copy and staging rows overlap and must not be added.

**Next experiment.** Hold route IDs and initial residency fixed. Compare
the existing prefill upload path with bounded double-buffered pinned
staging per GPU. Track host packing time, actual overlap, upload volume,
pinned footprint, first-token latency and unchanged logits. Reducing
the packed exposed expert interval by 25% with no other cost would save
1.06 s in this trace. That is a sensitivity estimate. Hiding all of
it would still leave 3.92 s, about 2,088 tok/s on 8K rows with the other
intervals fixed. Do not use the long-prompt rate as an 8K acceptance gate.

## Reproduction and evidence

The comparison harness is at `d6840b3e936e09114ae02a44312b43d85d00f800`.
No production engine changes. Use an exclusive [worker reservation](persistent-worker.md)
with the original checkpoint, GPU UUIDs and shared lock. On core-1
(driver 620.70.10), the evidence root is
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Use a fresh output directory for each run. Keep the original data intact.

The standalone runs used the archived development panel environment from
`win22a/env.sh`, seven prompts and one output token. Build commands and
environment overrides are in `p4-parity/long.sh` and `short.sh`. With
the environment initialized and CUDA and HOST pointing at the rebuilt
libraries, the two standalone commands in separate reservations were

```bash
export SUITE=dev REPEAT=7 TC_OUTPUTS=1
export EXPERT_PINNED_MIB=61432 INKLEBERRY_TEST_GUARD_STDERR=1
export MAYA_TC=native-nvfp4x4-f32-v1 SCAN_RECYCLE=1
TC_TURNOVER=rounds LENGTH=21800 OUT="$PWD/wide" bash tools/benchmark_small_campaign.sh extended
TC_TURNOVER=solo LENGTH=8192 OUT="$PWD/short" bash tools/benchmark_small_campaign.sh extended
```

Release the standalone lock before running the native controls. Each
qualification command acquires the shared lock and checks idle devices.

```bash
bash test/small_persistent/build.sh resident pair
ref=short/long8192/generation.json
bash test/small_persistent/qualify-parity.sh resident "$ref" parity parity
bash test/small_persistent/qualify-parity.sh resident "$ref" timeline timeline
python3 -B tools/analyze_small_parity.py timeline > attribution.json
```

Under `p4-parity/`, see `wide/long21800/generation.json` and the short
reference above, `resident/SHA256SUMS`, `native.csv`, `io.log`, the
`results`, `summary` and `inputs.sha256` files in both run directories,
and `timeline/trace.sqlite`. The unprofiled results have SHA-256
`9bea36b22eefe55993c0ceeb2bf9dd612f693a9c900a4f40861ad01cf0593c3f`.
The historical run is in `mxcountRotation22/wide/long21800/`.
`p4-parity/rerun.sh` checks archived binary and driver hashes before
running the seven-request controls in `p4-parity-archive/` and
`p4-parity-return/`, each under `wide/long21800/`.
