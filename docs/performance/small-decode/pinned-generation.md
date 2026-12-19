# Small persistent prefill through generation

## What the qualification covers

The [pinned transfer experiment](prefill-parity.md#parallel-pinned-prefill-experiment)
measured the first prediction. These runs exercise the handoff from parallel
pinned prefill into ordinary greedy decode and back to prefill on one
loaded native worker. No prefix reuse or speculation. The pinned switch
only affects prefill misses. Decode continues to use its original staging
team and borrowing rules.

Each generation panel starts two independent histories A and B in
isolation, then repeats AB and BA with both lanes active. Each request
consumes the full 512-output budget. The driver checks every token ID
and the SHA-256 of all FP32 logits against the archived scalar run for
both solo requests. In each lane order it checks every paired prediction
and individual logit digest against the corresponding isolated step.
Each panel checks 3,072 outputs before the cancellation and refill drill.

The aggregate decode rate divides 511 or 1,022 useful tokens by the sum of
511 timed advances. Both requests advance per paired step. Validation,
prefill and the first prediction are excluded. The paired step percentiles
are also the per-lane decode intervals within this measurement boundary.
Each order runs once. These timings describe the workload and do not
establish a change in decode speed.

## 8K histories

A uses held-out row 0. B uses repository-code row 1. Both use 8,192
prompt tokens. The full generation tests admit paired prompts serially.
Separate packed tests exercise simultaneous prefill.

| Run | Aggregate tok/s | Step p50 / p95 / p99, ms | Expert uploads during decode, GiB |
|---|---:|---:|---:|
| A | 43.13 | 22.52 / 28.70 / 31.33 | 62.95 |
| B | 31.56 | 28.91 / 50.02 / 61.34 | 250.89 |
| AB | 32.67 | 58.86 / 85.88 / 104.49 | 800.51 |
| BA | 32.54 | 59.82 / 83.30 / 92.35 | 793.08 |

The pair spent 35.0–35.3 ms per advance in expert staging, more than
half the step. The two lanes each received about 16.3 tok/s. The observed
transfer amplification merits separate investigation before enabling this
schedule for throughput-sensitive callers.

### Cancellation, retirement and refill

After generation the driver cancels one active lane, keeps the survivor
decoding, refills the retired slot, rejects its old ticket and checks
both histories through completion. At 8K the blocking refill delayed
the survivor by 5.64 s.

The [interleaved flow](pair-flow.md) also passed six trials across both
slot orientations, including cancellation posted from a second thread
during peer prefill, replacement, backpressure and draining. Posted
cancellation to retirement took 116–130 ms. Replacement first output came
11.89–12.31 s after retirement. Early staging reduced the delay to start
replacement work but did not improve its first-token latency. The owner
still processes cancellation at a completed layer boundary.

### Packed inputs with unequal completion

The [mixed packed panel](pair-packed.md) passed 540 output checks after
six isolated references. Three prompt pairs ran in both orders, each
with serial, packed and serial prefill. The 13- and 17-token budgets
exercise four scalar steps after the first lane detaches.

| Median over six orders | Serial before | Packed | Serial after | Median paired change |
|---|---:|---:|---:|---:|
| First caller TTFT | 4.580 s | 6.188 s | 4.522 s | +37.7% |
| Both first tokens available | 9.101 s | 6.188 s | 8.933 s | −28.2% |
| Mean first-token wait | 6.748 s | 6.188 s | 6.788 s | −7.6% |
| Aggregate prefill | 667 tok/s | 939 tok/s | 654 tok/s | +39.1% |
| Expert uploads | 292.85 GiB | 179.48 GiB | 284.09 GiB | −37.1% |

Paired changes use the average of each fixture's two neighboring controls.
The first caller pays for the shared pass. Keep this policy optional.

## 21,800-token profile

The separate experimental `wide` executable retains both histories.
Each lane can accept 21,800 prompt tokens and reserve 512 outputs. The
22,016-row expert window, 512-row attention tiles, arithmetic profile
and device libraries are unchanged. Wide mode supports the rotation and
full-generation fixtures. It does not expose a longer public provider
context or claim that two long prompts fit in one packed forward.

The admission plan charges two KV caches, convolution histories and
attention workspaces. Relative to 8K, the two histories require about
5,741 MiB more per GPU, and the five- and nine-depth frame banks add
1,196 and 2,153 MiB respectively. Keep the 1 GiB vendor reserve per GPU.
The fixed host allowance increases from 8 to 9 GiB within the 10 GiB
limit, with a separate 144 MiB pinned allowance charged to both budgets.
Mapped checkpoint pages are accounted separately. The worker tests
rejection of one extra input or output token before the first admission.

| Profile | GPU 0 NVFP4 / MXFP8 slots | GPU 1 NVFP4 / MXFP8 slots |
|---|---:|---:|
| Default 8K | 3,400 / 560 | 3,400 / 640 |
| Wide | 3,100 / 504 | 3,100 / 552 |

The smaller expert pool is a cost of holding two long histories. The
standalone 2,325 tok/s control uses a different memory layout and pin
budget. For a meaningful staging comparison both wide arms keep the
same geometry. The proposed 2,500–3,000 tok/s range requires a mean
8.72–7.27 seconds per fresh prompt.

### Fresh prefill on two RTX PRO 6000 Max-Q GPUs

The first plan with 568 MXFP8 slots on GPU 1 failed admission. It
required 96,788 MiB with only 96,718 MiB available. Removing 16 slots
brought that budget down to 96,287 MiB. GPU 0 required 95,874 MiB.
Both retained the full window and reserve.

Each process ran one cold-cache request and six distinct fresh prompts
with prefix reuse disabled. Times start after model initialization.
Rate divides 130,800 by the six elapsed times summed.

| Transfer | Cold TTFT | Fresh tok/s | Fresh latency median [min, max] |
|---|---:|---:|---:|
| Direct | 16.94 s | 1,868 | 11.74 [11.11, 11.95] s |
| Parallel pinned | 12.38 s | 2,381 | 9.21 [8.87, 9.27] s |
| Return to direct | 17.16 s | 1,869 | 11.75 [11.12, 11.95] s |

Pinned staging raised throughput by 27.4% over the bracketing controls.
The median per-prompt time reduction was 21.41% (20.23–22.87%).
Each arm matched all seven archived first predictions and logit hashes.
All three used identical input IDs and uploaded identical expert bytes
per GPU, averaging 156.91 GiB total per fresh request. The advantage
comes from moving the same bytes faster. Packing cost averaged 2.93
and 3.10 s per device. Those timers can overlap other work.

Sampled device usage peaked at 94,000 and 95,296 MiB. Host RSS including
mapped weights peaked at 373,282 MiB direct and 373,410 MiB pinned.
Process counters showed no disk reads, major faults or swap during
these runs. This measures a warm OS page cache even on the first request.

### Long-context generation

A and B use the first two long-document prompts from the seven-prompt
rotation. Both matched all 512 archived IDs and the full logit digest.
AB and BA reproduced both complete histories in either slot order.

| Run | Aggregate tok/s | Step p50 / p95 / p99, ms | Expert uploads during decode, GiB |
|---|---:|---:|---:|
| A | 33.96 | 28.19 / 38.86 / 45.32 | 129.88 |
| B | 37.68 | 25.71 / 34.12 / 38.67 | 85.81 |
| AB | 34.29 | 57.18 / 72.28 / 85.60 | 605.79 |
| BA | 33.43 | 58.23 / 77.33 / 85.26 | 646.42 |

Pairing transferred 2.81–3.00 times as many bytes as A and B combined.
Expert staging took 27.92–29.44 ms per paired step. Each lane received
16.71–17.15 tok/s. The blocking refill paused the surviving request for
9.43 s. Cancellation, replacement, stale ticket rejection and survivor
replay all passed. Peak sampled host RSS was 373,413 MiB, including
mapped pages. Device peaks matched the prefill runs.

Across the two full generation panels the driver validated 6,144 output
positions. The offline report parser rejected eight corruptions per
panel, covering active width, completion, refill size, useful token
count, group count, input length, pause duration and device identity.
See `p4-wide/negative.py` for the mutations.

### Rejected experiment with streaming stores

The pinned run needs to save another 0.44 s per fresh prompt to reach
2,500 tok/s. We tested whether avoiding CPU cache allocation on large
writes could close that gap. The isolated `p4-wide/nt/build.sh` built
the existing AVX2 streaming copy with `-mavx2 -DIFN_LINK_NT` and enabled
it only within `ifn_stage_pack` for four aligned component lengths when
`INKLEBERRY_TEST_NT` was set. Each helper fences its stores. The three
runs used the same wide executable and staging library (SHA-256
`3225cebfc67ed4340c9e85c6052aa678b44755ade4f0974a195b1eebfee1ce18`).
The switch exists only in this lab build.

| Pinned transfer | Fresh tok/s | Median latency | Mean packing GPU 0 / 1 |
|---|---:|---:|---:|
| Ordinary copy | 2,392 | 9.18 s | 2.88 / 3.06 s |
| Streaming stores | 2,238 | 9.74 s | 3.68 / 3.65 s |
| Ordinary copy restored | 2,316 | 9.40 s | 3.27 / 3.20 s |

The controls drifted by 3.2%. Streaming stores were slower than both,
with identical request hashes, transfer volumes, first tokens and first
logit hashes. Device peaks and RSS stayed unchanged to the nearest MiB.
Reject the change for this configuration. No decode qualification was
performed for the rejected variant. Neither approach met 2,500 tok/s.

## Reproduction

The native test harness is at `f2bbb0c9f92b90b5c5657835a49d7ce47c931831`.
The long run used that exact test source. The 8K measurements preceded
the wide build switch and the additional out-of-bounds admission checks.
The experiment changes no installed API, checkpoint, CUDA kernel, Mini
path or HTTP service. It exercises only the experimental native Small
driver. No new sanitizer or hosted CI result is claimed.

Raw evidence on core-1 lives under
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`
in `p4-full` and `p4-wide`. Each has a local `env.sh`, binary and
library hashes, input files, raw results, summaries, device telemetry
and process counters. The initial rejected plan is under `p4-wide/refused`.
These are local scratch artifacts. Use unique output names for reruns.

| Input or executable | SHA-256 |
|---|---|
| 8K pair | `35e374d95433b114f38292d724c63f788a0e586ab541a53da35623acdf32f0e3` |
| 8K held | `7aa3ef588a2079ffef90d28ea0ec182e41cdb0e8bc416a5c966bacb0eabd0fbe` |
| 8K code | `59624a26d9980539895324a7d5622846f84e518d349f971c64088c78a0e06e58` |
| Wide worker | `22c32d096907fc3ba02043c405a6c17494d6840891a0b5336c73aa795ede2b68` |
| Wide first predictions | `bd1ac16c3a9bb5873b91816b77f6828b0f774eb324f2908cdb4df63af907ed22` |
| Wide continuations | `20d43afd9d8f5e1c444bb12fff458a83ab32be16d6e0cf7b79e249eab75831c5` |

Reserve both devices exclusively. Set `GPU0` and `GPU1` to their UUIDs,
`GPU_LOCK` to the shared lock, `CUDA_ROOT` to the CUDA 13.5 toolkit,
`MODEL` to the original Small checkpoint at
`885d78bfca61a7e9a498e33cfa7ad35850533b8c` and `ROOT` to the campaign
directory. From a separate checkout with the native build prerequisites, run the following commands.

```bash
set -euo pipefail
export HELD="$ROOT/p0-replay/Held-plain/long8192/generation.json"
export CODE="$ROOT/pr159-check/Code-plain/long8192/generation.json"
bash test/small_persistent/build.sh resident pair
for mode in generation flow packed; do
    bash test/small_persistent/qualify-pair.sh resident "$mode" "$mode" --pinned
done

export HELD="$ROOT/p4-parity-return/wide/long21800/generation.json"
export CODE="$ROOT/dec18WidthCritical/Long-plain/long21800/generation.json"
bash test/small_persistent/build.sh resident wide
probe=test/small_persistent/qualify-parity.sh
bash "$probe" resident "$HELD" direct wide
bash "$probe" resident "$HELD" staged wide --pinned
bash "$probe" resident "$HELD" return wide
python3 -B test/small_persistent/parity.py "$HELD" --wide --compare direct staged return
bash test/small_persistent/qualify-pair.sh resident wide-generation wide --pinned
```

See [paired cache and admission interference](pair-interference.md) for controlled retention and interleaving measurements.
