# Small singleton expert retention experiments

**Decision** — Keep the default policy. The [S-V8 replication](#s-v8-result)
found a chart decode regression. [S-V9](#s-v9-decode-displacement)
traced the extra transfers to prefill. [S-V10](#s-v10-cap-on-inherited-scores)
tested a partial fix that still missed the decode gate. [S-V11](#s-v11-results)
reproduced the native cache behavior offline and screened three alternatives.
[S-V12](#s-v12-native-zero-cap) confirmed that zero inherited credit for
absent experts improved pair time but slowed decode on both flagged charts.
[S-V13](#s-v13-selective-inheritance) selected a four-use minimum for
native testing based on offline transfer estimates.
[S-V14](#s-v14-results) improved all median pair times.
[S-V15](#s-v15-results) replicated the pair gains with a small
full-window decode cost. [S-V16](#s-v16-mixed-workload-and-answer-quality)
found shared answer-format failures. [S-V17](#s-v17-image-answer-channels)
traced the extra content to ordinary model text sections.
[S-V18](#s-v18-task-specific-follow-up) passed three synthetic tasks
with task-specific prompts. [S-V19](#s-v19-results) found identical
failures on padded photo prompts across both policies.
[S-V20](#s-v20-photo-answer-budget) recovered ten answers but missed
the direct timing and strict answer gates. The experiment is closed.
Four uses remains diagnostic.

## S-V7 question and decision rule

Can the singleton retain frequently reused experts through a 540-token
prefill at fixed capacity, improve the following request and reduce their
combined time? Use the [S-V6 observations](small-vision-contract.md#s-v6-expert-retention)
as the starting point. The pilot scheduler, device kernels, precision,
slot counts and production defaults stay fixed.

Test a single change. At the start of each layer of a prefill of at least
128 positions, save half the current score, rounded down, for each resident
expert. Use zero for absent experts. When the layer finishes, use the larger
of this value and the incoming prompt seed, with the original cap of 28.
The current layer remains ineligible for eviction during its own scan.
The prior score decays and grants no permanent reservation. Short prompts
and decode keep the original scoring. The diagnostic build uses a temporary
384-byte array and the same 3,400 NVFP4 slots per device and 560/640
MXFP8 slots. Only the test linker enables the switch.

The primary metric is the sum of worker calls in the preceding request and
the follow-up. Compare identical trial positions against both neighboring
controls. Check each request's prefill and decode, the preparatory probe,
traffic and unrelated follow-ups separately. Require a win against both
controls without regressions above roughly 3% elsewhere. A promising
result still needs replication and wider quality and stability testing.
This is a lossless experiment. Reject a difference in greedy IDs, expert
sets or returned choices.

## Limits before the change

The [S-V6 probe](small-vision-contract.md#s-v6-expert-retention) ran in
2,477 ms after the logo and 874 ms on immediate replay. Removing all
reload costs would at best recover about 1.60 s on this probe under the
same conditions. The 51.45 GiB of expert uploads alone would take at
least 480 ms at the historical concurrent pinned-copy calibration of
107.1 GiB/s. Pageable staging, skew and overlap change the observed cost.
This policy can also evict weights needed by the preceding request.

Using [same-card calibration](inkling2-small.md#device-bandwidth-reference)
and [Small arithmetic](inkling2-small-prefill.md#roofline-assumptions),
a 540-position prompt requires about 18.6 TFLOP before image encoding,
or 50 ms at 375 BF16 TFLOP/s with perfect square-GEMM utilization. The
decode weight estimate is 9.60 GB dense and router matrices, 1.84 GB head,
and 7.83 GB across 320 NVFP4 and 64 MXFP8 expert selections per step.
Reading FP32 K and V once at 540 positions adds about 0.21 GB across
48 layers. At 1,470 GB/s device copy bandwidth, sequential dense and head
reads plus perfectly split expert reads give an optimistic 10.6 ms per
step including KV. These are historical calibrations and idealized bounds.
The practical control is the warm replay. No kernel changes are in scope.

## Workload

Three fresh processes run in sequence under one exclusive reservation.
Both controls load the same diagnostic library. Each starts with two
warmups and then runs all six permutations of the following three cases.
Every trial starts with the S-V6 number-list probe, 25 input and 32 output
tokens, to establish a known recent workload.

| Case | Preceding request | Follow-up |
| --- | --- | --- |
| Logo | Public logo name question | Repeat the number list |
| Routes | Length-matched text route list | Repeat the number list |
| Unrelated | Public logo name question | A new essay topic in each block |

The preceding request always has 540 input and eight output tokens. Each
follow-up generates 32 tokens. The six essay topics use different prompts
and are paired by topic across builds. The first worker call includes
first-token selection. Decode sums the remaining seven or 31 calls.
Request logging, snapshot capture and retirement are outside these sums.
HTTP responses, cleanup status, expert-use masks and tokens are checked
independently. Measurements use synthetic inputs and the public logo.
Keep raw logs private. They contain generated IDs and routing information.

## Reproduction and safeguards

Use a clean Linux tree and the [S-V6 reservation and CUDA environment](small-vision-contract.md#s-v6-expert-retention)
on the approved host. Set `DEVICES` to the verified S-V3 device build
and `SERVER` to the S-V4 host. Choose fresh external installation and run
directories. The server and all four libraries must remain immutable.
The harness checks 300 W power limits on both reserved cards, samples
GPU clocks, temperature, utilization, VRAM and host memory, and requests
a graceful stop of its own child if the sampled budget or ownership
checks fail. The sampled guard uses a 97,000 MiB per-device cutoff, a
410 GiB process RSS cutoff, at least 16 GiB available host memory and
zero swap for the worker. Sampling does not bound transient peaks.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$CONTROL" --retention
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$HOT" --retain-hot
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$RUN" --hot-study "$SERVER" "$HOT"
python3 -B test/small_persistent/hot_report.py "$RUN" > "$RUN/report.json"
```

The same exclusive lock covers all three processes. Both UUIDs must
pass the idle guard before and after each process. The report requires
successful exit, unchanged service state, matching control libraries,
complete trial order and the same output and routing signatures for
corresponding requests. Review the resource samples alongside the report.
Each three-element summary gives the median, minimum and maximum. The
paired percentage is 100 × (candidate / control − 1) per trial.

## Native evidence

The 25 December 2026 run on rtx-85b4 used the S-V4 server, pinned Small
checkpoint, original S-V3 device objects and GCC with CUDA 13.5. Both
RTX PRO 6000 Blackwell Max-Q cards used driver 620.70.10, the existing
300 W limits and automatic clocks. The context was 8,704 tokens with
512 cells. The isolated provider builds used `a122530`, the trial harness
used `4834b36` and the offline comparison used `fbe9da6`.

The first attempt reserved a name already used by the guard snapshot.
It failed before model loading. The second stopped during startup after
a check exposed Python's decimal integer conversion limit for the routing
mask. Hexadecimal serialization preserves the full mask. Neither attempt
contributed measurements. The complete bracket uses fresh directories in
`/data/scratch/ifn-sv7.xaBgmJGu/runc` on rtx-85b4.

| Artifact | SHA-256 |
| --- | --- |
| Server | `d9c409ff3b8d3eaa1211d301001e4308078c0997cfb66304fdae287ae67838e5` |
| Both control providers | `7e939b3b30bdfed5612e1bb8bec55bf1861675b00d32823391f3fbbd325ebd8e` |
| Candidate provider | `f6f62f9bf3dc52df50a0808663d9875e877c0c3b38d91a42f7af25b30add8b33` |
| Comparison report | `a3f030f82b3b8d1e8ccd7f37eec1f455fd7c1eac1a41298c6983d3f0832e4fc5` |

### Result

Keep the candidate for independent qualification. All 18 paired sums
improved against each control. All 168 requests retired cleanly with
matching choices, token IDs and per-step expert sets across the three
runs. The sampled VRAM maxima were 93,482 and 93,250 MiB in every run.
Peak sampled RSS stayed below 366 GiB including mappings. The worker
had no sampled swap. Both devices returned to 2 and 26 MiB with no
compute processes. The four service states matched at teardown.

Times are medians in milliseconds over six trials per case. The last
two columns give median paired changes and their observed ranges.
A negative change means faster execution.

| Combined worker time | Control 1 | Candidate | Control 2 | Change vs 1 | Change vs 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logo then repeated probe | 8,913 | 8,419 | 8,865 | −5.52% [−6.25, −5.12] | −5.21% [−5.81, −4.48] |
| Routes then repeated probe | 6,617 | 6,379 | 6,563 | −3.50% [−4.19, −3.05] | −2.90% [−3.27, −2.42] |
| Logo then unrelated prompt | 9,358 | 9,062 | 9,288 | −3.32% [−3.52, −2.68] | −2.32% [−2.77, −2.22] |

| Phase in ms | Control 1 | Candidate | Control 2 |
| --- | ---: | ---: | ---: |
| Logo prefill before repeated probe | 6,056 | 6,053 | 6,026 |
| Logo decode before repeated probe | 371 | 312 | 356 |
| Repeated probe prefill after logo | 1,363 | 1,038 | 1,366 |
| Repeated probe decode after logo | 1,124 | 1,017 | 1,111 |
| Routes prefill | 4,200 | 4,198 | 4,190 |
| Routes decode | 285 | 267 | 273 |
| Repeated probe prefill after routes | 1,094 | 918 | 1,091 |
| Repeated probe decode after routes | 1,034 | 1,009 | 1,009 |
| Logo prefill before unrelated prompt | 6,135 | 6,115 | 6,097 |
| Logo decode before unrelated prompt | 368 | 310 | 357 |
| Unrelated prefill | 1,528 | 1,356 | 1,512 |
| Unrelated decode | 1,333 | 1,300 | 1,327 |

The post-logo probe found 4,552 of 5,543 experts resident, up from
3,260. Its payload fell from 51.45 to 38.76 GiB. Median time fell from
2,490 and 2,478 ms to 2,053 ms. This recovers about 27% of the measured
gap to the S-V6 warm replay. The remaining gap is substantial. The
matched route probe used 33.73 GiB versus 39.44 GiB. The unrelated
follow-ups used a median 60.02 GiB versus 64.75 GiB.

The largest median regression among individual worker phases was 0.8%
for preparatory prefill. Individual samples varied more. One unrelated
decode took 3.3% longer than the second control, and one preparatory
decode took 3.7% longer than the first. The route and unrelated combined
gains are small enough to warrant replication. The six cases per workload
share a single worker per build and give no population confidence bound.

These results justified the S-V8 comparison below. No pilot or package
setting changed. The standard vision, throughput and
interactive worker translation units matched S-V6 after GCC preprocessing.

## S-V8 held-out replication

Repeat the S-V7 decision rule with the same binaries, model, budgets,
guard and process order. Use a new directory and fresh workers. The
primary measurement is the paired sum of chart and follow-up worker
times. Check preparatory work separately. The second warmup gives a
reference for immediate essay replay. Only one topic has this control,
so its gap cannot predict savings for every topic. At the historical
375 TFLOP/s ceiling, the 1,024-position decoder prefill alone would
need about 94 ms for 35.3 TFLOP before image encoding, transfers or
dispatch. Retention can only address a portion of the transfer cost.

Each process starts with two identical 96-token essay generations.
Six blocks use six previously unseen 1,280 × 640 RGB charts. The
tallest bar appears in each position twice and each color wins twice.
Each block contains two trials in alternating order. Both begin with
the same essay primer for that block, then the same chart with a
1,024-token rendered prompt, then a 96-token essay. One trial repeats
the primer and the other uses a new topic. Score the color after
trimming whitespace and folding case, requiring a normal stop.
The six chart pairs share a worker and each pair shares an image.

Keep the final four requests separate from the paired timing sample.
Retrieve an exact code from the middle of synthetic records at 4,096
and 8,192 text tokens. Then request 512 tokens from an 8,192-token
image prompt and replay the initial essay. Long generations must
reach the requested length with at least 16 distinct whitespace
tokens. This checks basic output diversity. Assessing prose quality
requires separate evidence. Compare all returned choices, greedy IDs
and per-step expert sets including the final replay.

Use the S-V7 environment and installed diagnostic builds above.

```sh
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$RUN" --holdout "$SERVER" "$HOT"
python3 -B test/small_persistent/http_holdout.py --report "$RUN" > "$RUN/report.json"
```

Check the report's `failures` lists even if report generation succeeds.
A wrong answer shared by every build still fails the task. Review the
resource samples and the separate single observations in `stress`.

### S-V8 result

**Keep the default policy.** The candidate failed the phase regression
gate. It saved work on the next prompt at the cost of the chart's own
decode. Across six trials per arm the median upload count for the four
chart decode calls rose from 313.5 to 434. Chart traffic for the entire
request rose from 145.05 to 148.68 GiB. Median follow-up traffic fell
from 100.59 to 83.55 GiB for repeated topics and from 102.14 to 89.38
GiB for new topics. All figures below use S-V7 timing definitions.

| Worker median (ms) | Control 1 | Candidate | Control 2 | Paired vs 1 | Paired vs 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chart and repeat | 11,892 | 11,309 | 11,536 | −4.12% | −1.59% |
| Chart prefill | 6,385 | 6,339 | 6,251 | +0.05% | +1.72% |
| Chart decode | 219 | 276 | 208 | +27.16% | +32.60% |
| Repeat prefill | 1,781 | 1,404 | 1,753 | −21.34% | −19.92% |
| Repeat decode | 3,427 | 3,271 | 3,243 | −5.43% | −1.34% |
| Chart and new topic | 11,727 | 11,430 | 11,471 | −2.81% | −0.25% |
| Chart prefill | 6,267 | 6,373 | 6,249 | +1.21% | +2.36% |
| Chart decode | 235 | 269 | 208 | +18.12% | +32.35% |
| New topic prefill | 1,768 | 1,483 | 1,755 | −16.38% | −16.08% |
| New topic decode | 3,475 | 3,359 | 3,296 | −5.05% | +1.01% |

Against control 2 the new-topic pair ranged from −1.89% to +1.93%.
Including the primer gave a +0.52% median. The repeat primer's decode
also regressed 3.36% against that control. A single worker per build
limits conclusions about small differences. Before testing a revised
policy, examine which experts needed immediately after prefill were
displaced and retain the chart decode gate.

All 126 requests retired cleanly with matching choices, greedy IDs and
expert sets over 3,176 calls per worker. Every chart and retrieval answer
passed. Each worker reached 8,192 + 512 and reproduced the initial essay.
For that window the three prefill times were 8,301 / 7,628 / 8,362 ms and
decode times were 17,645 / 17,627 / 17,402 ms in table order. The 4,096
retrieval decode took 248 / 255 / 224 ms. These are individual observations.
A sustained soak and broader real-image quality evaluation remain open.

On 25 December 2026 the S-V7 binaries above ran on the same host and
configuration using harness `8648073` and reporter `70808bc`. Sampled
VRAM peaked at 93,482 and 93,250 MiB in each process, RSS stayed below
365.70 GiB and worker swap was zero. Both cards returned to idle
(2 and 26 MiB) and monitored service states matched. Evidence lives
under `/data/scratch/ifn-sv8.Gm7D3qr5/runa` on rtx-85b4.

| Artifact | SHA-256 |
| --- | --- |
| Common input manifest | `c5e5e00c093ae68cff9de417cf4989a983662dad688f2520d125a5a1b73dd789` |
| Comparison report | `8505979e00aa3df15046651349de40cf18cbe4aff78d60ec8ae218068b358d07` |

## S-V9 decode displacement

**Keep the default.** The extra chart decode work was largely determined
by the cache contents at the end of prefill. The saved S-V7 and S-V8
traces allow exact accounting at forward-call boundaries. No new GPU
timing, model changes or inference runs were needed.

### Method

On 25 December 2026, reporter `6b102d5` on rtx-85b4 rechecked the two
completed brackets above. Set `SV7` and `SV8` to their respective run
directories and write the result outside both. Use Python 3.11 or later.

```sh
CUDA_VISIBLE_DEVICES="" python3 -B test/small_persistent/displacement.py \
    "$SV7" "$SV8" > "$OUT/displacement.json"
```

The reporter verifies both original comparison reports, holdout outcomes,
sample and trace agreement, and matching token IDs and expert demands.
The two controls agreed on per-call residency, upload counts and bytes.
Each control pair therefore contributes one baseline. The report hashes
the six logs. Repeated analysis produced byte-identical output at
`/data/scratch/ifn-sv9.2OtWcmYw/reuse.json` with SHA-256
`a3dd7a6e31e24ef40820d76f6597b3bd29428a4bbb77999d918209d6c4a48fad`.

Count one expert by layer and expert ID per request. Decode begins after
the prefill call that chose the first token. Split uploads three ways.

1. **Initial** counts distinct decode experts missing when prefill ended.
2. **Later** counts other misses visible at decode call entry, including
   previously resident experts evicted before first use and repeat loads.
3. **Within** counts the remaining uploads beyond each call's entry misses.
   A layer is protected during its own scan. An earlier layer can evict
   a later layer's expert in the same call. Snapshots give the count of
   such uploads but cannot identify each victim or its exact eviction time.

### Results

Totals cover the preceding request only. Each of six charts occurs twice.
The S-V7 logo and route rows repeat fixed prompts. These observations
share workers and histories.

| Workload | Requests | Policy | Initial | Later | Within | Total uploads |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| S-V7 logo | 12 | Default | 5,436 | 216 | 96 | 5,748 |
| S-V7 logo | 12 | Half score | 4,296 | 108 | 48 | 4,452 |
| S-V7 routes | 6 | Default | 1,668 | 36 | 18 | 1,722 |
| S-V7 routes | 6 | Half score | 1,338 | 54 | 18 | 1,410 |
| S-V8 chart | 12 | Default | 3,652 | 60 | 48 | 3,760 |
| S-V8 chart | 12 | Half score | 4,982 | 132 | 96 | 5,210 |

For charts, 1,330 of 1,450 extra uploads (91.7%) came from initial
misses. Mean additional payload was 2.32 GiB per chart, including
2.10 GiB from that initial deficit. At the historical 107.1 GiB/s link
calibration, the latter represents about 20 ms of ideal transfer time.
Staging and overlap prevent direct conversion into wall-clock savings.
The four successive decode calls added 628, 328, 48 and 446 uploads
across the 12 trials. The deficit persisted beyond the first call.

| Chart | Extra uploads per presentation | Extra initial misses | Lost | Saved |
| --- | ---: | ---: | ---: | ---: |
| 0 | 116 | 105 | 200 | 95 |
| 1 | 141 | 135 | 211 | 76 |
| 2 | 105 | 94 | 186 | 92 |
| 3 | 149 | 138 | 207 | 69 |
| 4 | 117 | 105 | 189 | 84 |
| 5 | 97 | 88 | 189 | 101 |

Lost and saved refer to experts needed by decode and present at prefill
exit only in the control or only in the candidate, respectively. All
2,364 lost chart entries were used by the chart prompt. Of these, 1,400
were absent from the primer's demand. The candidate saved 1,034 decode
entries, including 748 in layers 0–13. All 2,014 lost NVFP4 entries
were in layers 14–38. The logo instead saved 2,280 and lost 1,140.
The two workloads differ in primer, prompt, routing and length. The
comparison cannot isolate image content or sequence length as the cause.

### Cost of discarding prior text history

Of the entries resident only in the candidate after chart prefill, 19,460
were used by the primer and absent from the chart prompt. Chart decode
used just 238 of these (1.2%). The remainder had substantial later value.

| Follow-up | Unused during chart decode | Still resident at follow-up | Needed by follow-up | Mean needed payload |
| --- | ---: | ---: | ---: | ---: |
| Repeated topic | 9,611 | 9,559 | 9,559 | 28.48 GiB |
| New topic | 9,611 | 9,559 | 7,938 | 23.72 GiB |

These figures measure demand overlap. Some entries may be evicted before
use. The payload is an upper bound on direct first-use savings for this
subset. A blanket reset risks discarding most of the follow-up benefit.

For a next diagnostic comparison, test a lower cap on inherited scores
for experts absent from the current prompt. Keep capacity and the current
prompt seed fixed. Compare against both existing policies on both workloads.
Require chart decode recovery, preserved follow-up gains, matching outputs
and routing, the existing phase limits and full-window checks. Future
demand is available only to offline analysis.

## S-V10 cap on inherited scores

**Keep the default policy.** Capping inherited scores recovered only
178 of the 1,450 excess chart decode uploads identified in S-V9.

### Hypothesis and controls

For experts absent from the current prompt, limit the inherited half
score to 3. The first nonzero score from current prompt use is 4.
A capped expert can still outrank a zero-score expert. The diagnostic
uses the same 128-position threshold, slot pools, victim selection and
decode updates. The production builds leave both test switches off.
At the S-V9 workload ceiling the initial deficit accounted for 2.10 GiB
of additional traffic per chart, about 20 ms of ideal copy time at
107.1 GiB/s. The cap targets this portion of the chart decode time.
Keep the S-V7 phase limit and require preserved follow-up gains.

Use the S-V7 environment, verified device objects and original control
and half-score installations. Use fresh external directories. Each
invocation reserves both GPUs throughout five independent processes
starting with half score, then default, capped, default and half score. Each
comparison pairs six trial positions per arm against both measurements
of the same policy. The two comparisons share the same capped worker.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$CAP" --retain-cap
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$CHARTS" --holdout "$SERVER" "$HOT" "$CAP"
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$SHORT" --hot-study "$SERVER" "$HOT" "$CAP"
python3 -B test/small_persistent/cap_report.py "$CHARTS" "$SHORT" > "$OUT/all.json"
```

The reporter requires Python 3.11 or later. It checks worker identities,
order, exit status, service snapshots, output signatures, prompt counts,
routing and replay of control residency. Inspect resource samples and
compare build checksums separately. `default` compares the cap with
the original policy. `half` compares the cap with S-V7's uncapped score.

### S-V10 results

On 25 December 2026, rtx-85b4 ran both brackets with the S-V7 server,
control binaries, device objects, checkpoint and hardware settings.
The candidate used `ddace7d` with the harness at `c8dcc05` and the
reporter at `4d517c7`. All 490 requests retired cleanly with matching
choices, token IDs and routing sets across builds. All five chart workers
passed both retrieval checks and full-window replay. Per worker, the
charts took 3,176 forward calls and the shorter suite took 1,360.
Sampled VRAM peaked at 93,482 and 93,250 MiB. Peak sampled RSS was
365.70 GiB with zero worker swap. Both guards passed at teardown with
2 and 26 MiB idle and unchanged service states. GCC preprocessing of
the ordinary vision, throughput and interactive workers matched S-V8.

Each row shows the candidate median in milliseconds and median paired
time changes against the first and second worker of each policy. The
pair includes the preceding request and follow-up. Negative is faster.

| Pair | Cap ms | vs default 1 / 2 | vs half score 1 / 2 |
| --- | ---: | ---: | ---: |
| Chart and repeat | 11,069 | −3.74% / −3.94% | −0.33% / −0.39% |
| Chart and new topic | 11,143 | −2.88% / −2.73% | −0.46% / −0.37% |
| Logo and repeat | 8,452 | −4.86% / −4.94% | +0.18% / +0.18% |
| Routes and repeat | 6,389 | −3.03% / −3.02% | +0.35% / +0.04% |
| Logo and new topic | 9,132 | −1.87% / −2.14% | +0.36% / +0.40% |

| Phase | Cap ms | vs default 1 / 2 | vs half score 1 / 2 |
| --- | ---: | ---: | ---: |
| Chart prefill before repeat | 6,281 | +0.51% / +0.41% | −0.50% / −0.54% |
| Chart decode before repeat | 252 | +18.75% / +18.72% | −2.81% / −3.91% |
| Repeat prefill | 1,385 | −20.70% / −20.64% | +0.35% / −0.20% |
| Repeat decode | 3,115 | −4.06% / −4.68% | −0.25% / +0.55% |
| Chart prefill before new topic | 6,269 | +0.25% / +0.19% | −0.54% / −0.49% |
| Chart decode before new topic | 249 | +19.13% / +18.01% | −3.75% / −3.15% |
| New topic prefill | 1,437 | −16.55% / −17.16% | −1.05% / −0.89% |
| New topic decode | 3,202 | −2.82% / −1.53% | +0.37% / +0.56% |

Every paired chart decode was slower than default, ranging from +10.71%
to +30.23%. The combined chart pairs improved by 1.81–4.85% across
individual comparisons. Differences below 0.5% between combined times
for the two experimental builds are too small to support promotion.
The 8,192 + 512 window took 7,623 ms prefill and 17,400 ms decode
versus 8,364 / 17,394 and 8,365 / 17,585 ms for the defaults. The
4,096 retrieval decode took 252 ms versus 232 ms in both defaults.
These stress timings are single observations per worker.

| Chart decode uploads | Initial | Later | Within | Total |
| --- | ---: | ---: | ---: | ---: |
| Default | 3,652 | 60 | 48 | 3,760 |
| Half score | 4,982 | 132 | 96 | 5,210 |
| Cap at 3 | 4,816 | 124 | 92 | 5,032 |

The cap recovered 166 chart decode experts missing at prefill exit.
Compared with default, 18,318 additional primer-only entries still
survived prefill without any use by chart decode, down from 19,222.
The following essays needed 16,626 of those entries at request start.
Logo and route decode upload totals matched half score exactly.

Before another GPU trial, replay the score and victim decisions offline.
Check how often a score of 3 still displaces prompt experts with scores
of zero. Validate replay against the recorded upload counts and resident
sets before using it to select another policy. The masks alone omit
ordered picks and per-expert frequencies.

The isolated evidence directory on rtx-85b4 is
`/data/scratch/ifn-sv10.c8ZLbbZF`. The two run directories are
`charts` and `short`. The common input manifest matches S-V8.

| Artifact | SHA-256 |
| --- | --- |
| Capped diagnostic provider | `0c70ce931cf68f1799bfc0778cdbc4890b74cea1403b66a2c6902ed531520b5b` |
| Combined report | `601c2620393b7d30bc5557e0999be9cebf6d85469747f4a9e8a12e1ab99fe183` |

## S-V11 offline singleton replay

The S-V10 masks identify experts used in a forward call. A faithful
cache replay also needs the order of first use and the number of times
each expert was selected per layer. Capture those picks once on the
default singleton. Use the existing S-V10 runs to check replay before
interpreting any alternatives.

### Reproduction

Use the S-V7 toolchain and reservation setup, the same checkpoint and
the verified S-V3 device objects. Set `SV10` to the parent of the two
S-V10 brackets. Choose fresh private directories for `PICKS` and `OUT`.
Use Python 3.11 or later. Each native invocation holds the two GPUs
exclusively for one workload. The last command needs only the evidence
directories and a CPU.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$PICKS" --capture-picks
bash test/small_persistent/qualify-vision.sh "$PICKS" "$OUT/charts" --capture-charts "$SERVER"
bash test/small_persistent/qualify-vision.sh "$PICKS" "$OUT/short" --capture-short "$SERVER"
CUDA_VISIBLE_DEVICES="" python3 -B test/small_persistent/vision_replay.py \
    "$OUT" "$SV10" > "$OUT/replay.json"
```

The test provider writes ordered picks to the private server log. Keep
the logs on the lab host. Logging runs inside the forward call and
invalidates timing comparisons. The ordinary builds have no capture hook
enabled. Never deploy a capture provider.

### Replay rules

- Start each workload with empty pools. Replay the worker's two-position
  startup probe and one decode step before the first HTTP request.
  Reset sequence history between requests while keeping the expert pools.
- Validate all 48 layers in order, eight distinct experts per position,
  and the 384-expert range. Count repeats while retaining first occurrence
  order. Split each layer by expert parity and keep the NVFP4 and MXFP8
  pools separate. Each device has 3,400 NVFP4 slots. The MXFP8 capacities
  are 560 and 640.
- Evict the lowest score, breaking ties by oldest touch outside the
  current layer. A layer cannot evict itself, so the simulator can apply
  its final prompt seed before visiting the layer. The native temporary
  scan score cannot affect another layer before that seed is applied.
  Preserve the 128-position threshold, the live-only inherited half score,
  and the decode increment of four with saturation at 31.
- Check every forward's demand, token, exact resident set, upload count
  and payload bytes against the native references. Compare the captured
  input and answer manifests on the held-out workload. Reject drift and
  incomplete runs. Report prefill and decode separately, using the same
  first-token convention as S-V7.

The report's `policies` entries give the inherited score limits for
experts absent from and present in the prompt, respectively. A limit of
15 leaves any halved decode score unchanged. Each request stores traffic
in the order listed by `columns`. The two warmups and the four held-out
stress requests remain outside the six-trial summaries.

### S-V11 results

On 25 December 2026 the guarded capture on rtx-85b4 used `f3186db`
with the S-V10 server, companion libraries, checkpoint, and both RTX
PRO 6000 Blackwell Max-Q devices. Both workers passed their guards,
completed 42 and 56 requests respectively and left service states
unchanged. Peak sampled GPU usage was 93,482 and 93,250 MiB. Peak
worker RSS was 365.70 GiB with zero worker swap. Both GPUs returned
to idle at 2 and 26 MiB.

An initial parser assumed the first record belonged to HTTP and rejected
the startup probe. Including the two preparation calls fixed alignment
without dropping records. Replay matched all 3,176 chart-suite and
1,360 short-suite HTTP forward calls for each of the three native
policies. This checks resident sets at call boundaries. Native traces
do not record each individual victim or intermediate score. A separate
CPU regression compares the heap with a linear victim scan after each
layer on small pools.

During the 12 chart prefills the capped replay recorded 51,248 evictions
of zero-score experts used earlier in that prompt. In every case the
same pool still held at least one eligible score-3 expert from an earlier
layer that this prompt had skipped. This counts eviction opportunities.
Changing a rank can change all later victims, so the count cannot be
read as a number of avoidable uploads.

| Inherited score limit | Chart decode uploads | Chart and repeat GiB | Chart and new topic GiB |
| --- | ---: | ---: | ---: |
| Default, no inheritance | 3,760 | 1,479.30 | 1,486.61 |
| Half score | 5,210 | 1,398.08 | 1,434.97 |
| Absent cap 3 | 5,032 | 1,390.80 | 1,426.37 |
| Absent cap 1 | 4,678 | 1,384.59 | 1,417.85 |
| Absent cap 0 | 3,798 | 1,417.29 | 1,431.79 |
| Cap 3 for all | 5,000 | 1,387.50 | 1,422.85 |

Each GiB column sums the expert payload of six pairs, excluding primers.
The upload column sums chart decode only across both arms. The last three
policies have offline estimates only. Absent cap 1 minimized aggregate
chart-pair traffic but added 918 chart decode uploads versus default.
Absent cap 0 added 38. It allows inherited credit only for experts used
by the current prompt. Unused experts can remain resident at score zero.

The report's `summary` gives median, minimum and maximum paired percentage
changes in bytes relative to default. For absent cap 0 the table shows these changes.

| Workload | Pair payload change | Preceding decode payload change |
| --- | ---: | ---: |
| Chart and repeat | −4.15% [−4.52, −3.79] | +0.30% [−4.55, +7.05] |
| Chart and new topic | −3.72% [−4.31, −3.18] | +0.30% [−4.55, +7.05] |
| Logo and repeat | −4.13% [−4.19, −4.08] | −20.92% [−20.92, −20.92] |
| Routes and repeat | −3.97% [−4.05, −3.91] | −11.65% [−11.65, −11.65] |
| Logo and new topic | −3.22% [−3.73, −3.13] | −20.92% [−20.92, −20.92] |

S-V11 selected absent cap 0 for native timing with special attention
to chart1 (+5.15% decode traffic), chart3 (+7.05%) and the full window. The apparent benefit depends on fixed
routing. The replay has no timing model for DMA overlap, device skew,
kernel execution or contention. It cannot establish a latency win,
numerical agreement for a new build or production suitability.

Two CPU replays agreed on every request. The final reporter at `d32500d`
added the paired summaries. Evidence lives in
`/data/scratch/ifn-sv11.LGGn89L7` on rtx-85b4, with `SV10` pointing
to the original S-V10 evidence directory above.

| Artifact | SHA-256 |
| --- | --- |
| Capture diagnostic provider | `5692373c8e861db4e22f76ea0420e4e26a328c0dc7d84bd6d5e00252354b8e16` |
| Chart capture log | `ab4e6c7879ef3612db3c2efc5f2a89b1fb8ea7adc4bc903103045b0c1b7ccbf3` |
| Short capture log | `ef7c871375bf677784b32ddce0ed068f8caa1fededfbc9e68d792009d9e06e9b` |
| Final replay report (`final.json`) | `0e6db2bfa1599758dafdf54efae381c114e27302d0aee0b5de44d640b8d1b977` |

## S-V12 native zero cap

The diagnostic worker at `af82d28` keeps half the previous score only
for resident experts used by the current prompt. An absent expert can
stay resident with zero inherited credit. The 128-position threshold,
victim selection, protection during the layer and slot counts are
unchanged. Ordinary builds omit the experiment.

S-V11 predicted 62.01 and 54.82 GiB less traffic over six pairs for
repeat and new-topic charts respectively. At the historical 107.1 GiB/s
that corresponds to about 96 and 85 ms of transfer per pair. This
estimate excludes staging and overlap. The decision still requires
improvement against both controls and no material phase regression
(roughly 3%), including the two charts flagged by replay.

On rtx-85b4 each workload ran default, candidate, default in three
fresh singleton processes using the S-V7 control, S-V4 HTTP host and
byte-identical companion libraries. Both RTX PRO 6000 Blackwell Max-Q
GPUs used driver 620.70.10 and CUDA 13.5. The Small checkpoint
`885d78bfca61` ran with an 8,704-token context and a 512-cell image
limit. The chart run preserved the first
42 requests including retrieval, the 8,192 + 512 window and warm replay.
It then alternated chart 1 and chart 3 in six more blocks. Each chart
had three same-topic and three new-topic follow-ups. The short run kept
the original 56 requests. The extra blocks measure repeated fixtures
after stress and do not expand independent task coverage.

Use the S-V7 environment, approved idle devices, exclusive reservation
and fresh output paths. Set `SV11` to the frozen replay directory above.
Run from the source root with the reporter at `4f055f1`.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$OUT/zero" --retain-zero
for task in charts short; do
    bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/$task" \
        "--zero-$task" "$SERVER" "$OUT/zero" || exit 1
done
python3 -B test/small_persistent/zero_report.py "$OUT" "$SV11" >"$OUT/report.json"
```

### S-V12 results

All 402 requests retired cleanly. The 6,900 forward calls per policy
run matched on token IDs and expert sets, with identical response
signatures across builds. Both controls agreed on residency. For the
4,536 calls covered by S-V11, native residency, uploads and bytes
matched replay for each policy. The 12 original chart decodes required
3,798 uploads versus 3,760 on each control. All chart, logo, retrieval
and long-generation checks passed. These checks cover fixed greedy
fixtures only.

Each row gives six trials. Times are medians of worker forward calls
summed per phase. Percentages are medians of paired changes against
control 1 / control 2. Negative means faster. Pair time excludes the
primer and includes the prefix and follow-up. Prefill includes the
first output token. The routes prefix is text only.

| Prefix and follow-up | Pair ms, cap 0 | Pair change | Prefix prefill % | Prefix decode % | Follow-up prefill % | Follow-up decode % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chart and repeat | 11,162 | −2.95% / −2.84% | +0.39 / +0.31 | +2.62 / +4.02 | −19.41 / −19.44 | −1.24 / −0.93 |
| Chart and new topic | 11,144 | −2.65% / −2.70% | +0.55 / +0.51 | +5.11 / +1.21 | −17.93 / −17.77 | −1.20 / −1.75 |
| Chart 1 extra | 11,120 | −3.11% / −3.20% | +0.58 / +0.70 | +6.12 / +3.97 | −19.26 / −19.14 | −1.70 / −2.41 |
| Chart 3 extra | 11,423 | −2.51% / −2.39% | +0.03 / −0.04 | +6.84 / +9.57 | −17.38 / −17.17 | −0.55 / −0.18 |
| Logo and repeat | 8,606 | −3.45% / −3.02% | −0.08 / +0.07 | −13.35 / −13.06 | −16.76 / −16.83 | −2.25 / −0.40 |
| Routes and repeat | 6,387 | −3.22% / −3.20% | −0.07 / −0.10 | −6.05 / −4.07 | −17.41 / −17.40 | −0.77 / +0.09 |
| Logo and new topic | 9,078 | −2.68% / −2.91% | +0.01 / +0.04 | −12.91 / −11.88 | −12.61 / −12.58 | −0.58 / −1.43 |

**Keep the default.** Every pair improved, including the two flagged
charts, but both charts decoded more slowly in all six extra trials
against each control. Chart 1 took 212.0 ms versus 201.4 and 203.8 ms
(+0.85% to +9.09% across paired comparisons). Chart 3 took 218.3 ms
versus 205.0 and 204.3 ms (+0.44% to +13.66%). Across the six extra
trials cap 0 added 90 and 96 decode uploads respectively. Before
testing another variant, use the saved ordered picks to identify which
prompt-used experts displace the first decode working set on each chart.

Single stress observations below are prefill / decode in milliseconds.
The half-window decode also exceeded the first control by about 7%.
One observation cannot establish a stable speed change.

| Request | Control 1 | Cap 0 | Control 2 |
| --- | ---: | ---: | ---: |
| 4,096 retrieval | 6,727 / 228 | 6,763 / 243 | 6,728 / 241 |
| 8,192 retrieval | 7,264 / 248 | 5,946 / 176 | 7,264 / 238 |
| 8,192 + 512 | 8,319 / 17,614 | 7,655 / 17,598 | 8,379 / 17,406 |
| Warm replay | 1,662 / 2,973 | 1,662 / 2,939 | 1,653 / 2,946 |

Peak sampled GPU use was 93,482 / 93,250 MiB for all six workers.
Peak process RSS reached 365.70 GiB with zero swap. Both guarded
runs ended with no compute processes, 2 / 26 MiB idle and unchanged
service states. Ordinary vision, throughput and interactive worker
preprocessing matched S-V11 byte for byte with the same GCC flags.

Evidence is under `/data/scratch/ifn-sv12.jU7sK2Jj` on rtx-85b4.

| Artifact | SHA-256 |
| --- | --- |
| Cap 0 diagnostic provider | `d481803172d0c304f7dce929526af52f1aa14d7039c4974421b68dbcd0cea636` |
| Chart inputs | `c5e5e00c093ae68cff9de417cf4989a983662dad688f2520d125a5a1b73dd789` |
| Comparison (`report.json`) | `543d6ebafe015e06cc19fcc29b2041700fd094a98014ba8ff8b1327076c11992` |

## S-V13 selective inheritance

**Keep the default.** Screen a four-use minimum next in a guarded native
comparison. The result below measures simulated expert transfers under
fixed routing. It establishes neither latency nor numerical equivalence
for a new worker. No worker, model settings or GPU services changed.

The CPU replay on rtx-85b4 consumed the S-V11 ordered picks and the
corresponding first 42 chart and 56 short requests from S-V12. It
included the startup probe, preserved request order and excluded the
36 additional S-V12 requests without ordered picks. It verified the
frozen report and capture hashes, token and routing agreement, and
native residency, upload counts and bytes for default and cap 0 on all
4,536 HTTP forward calls per policy. The two chart arms reuse each
chart. They do not provide independent images.

### Where cap 0 displaced decode experts

For each chart, clone the complete cap 0 cache just before prefill and
disable inherited credit in the clone. Compare the first decode demand
against the two post-prefill resident sets. Then compare actual misses
at each decode step, including evictions during the step. On charts 1
and 3 the same-entry comparison and the independent default replay
agreed on all recorded differences in both arms.

| Per presentation | Chart 1 | Chart 3 |
| --- | ---: | ---: |
| Extra residents after prefill | 1,494 | 1,374 |
| Of those, used just 1–3 times in the prompt | 815 | 760 |
| First-step demand lost / gained at prefill exit | 36 / 28 | 33 / 26 |
| First-step uploads added / saved | 38 / 28 | 34 / 26 |
| All four decode steps, uploads added / saved | 117 / 102 | 104 / 88 |

Every extra resident had inherited credit and a zero prompt seed
(1–15 uses). Of the extra residents used just 1–3 times, only six on
chart 1 and eight on chart 3 were needed at the first step. The raw
report records expert IDs as `384 * layer + expert`. The `inherited`
rows contain ID, prompt count, seed, inherited value and first-step
demand. The `ticks` arrays identify added and saved uploads. Pool
differences do not establish a unique pairing of a survivor and a victim.

### Offline screen

The first pass at `a246c92` tested three changes independently against
cap 0. Limit inherited credit to 3, require a positive prompt seed
(at least 16 picks), or apply credit only to residents surviving prefill.
The second pass at `fe68c50` added a minimum of four picks based on
the low-use population above. It reproduced every earlier record and
summary exactly after removing the new policy. The four-use result is
exploratory because the same charts informed and evaluated that choice.

All variants keep the 128-position threshold, live-only half score,
pool capacities, layer protection and victim selection. The four-use
rule allows inherited credit for a resident with at least four picks
in its layer on the current prompt. Otherwise use the ordinary prompt
seed. No future decode information enters the decision.

| Rule | Chart decode uploads, 12 trials | Chart 1 decode bytes | Chart 3 decode bytes | Repeat pair bytes | New-topic pair bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 3,760 | — | — | — | — |
| Cap 0 | 3,798 | +5.15% | +7.05% | −4.15% | −3.72% |
| Used cap 3 | 3,764 | +3.61% | +6.02% | −4.44% | −4.03% |
| Positive seed | 3,760 | 0% | 0% | 0% | 0% |
| After prefill | 3,752 | +0.28% | −0.56% | −0.58% | −0.61% |
| Four uses | 3,404 | −5.95% | −2.61% | −2.00% | −2.02% |

Pair changes are medians of six matched payload differences in percent
relative to default, excluding primers. Four uses reduced decode bytes
on all six charts and saved an average 5.073 / 4.970 GiB per repeat /
new-topic chart pair. At the historical 107.1 GiB/s that is about
47 / 46 ms of transfer before staging and overlap. Short pair medians
were −2.40% for logo and repeat, −2.01% for text routes and repeat,
and −1.90% for logo and new topic. Across all requests the largest
prefill increase was 0.04% on the warm essay. The largest decode
increase was 1.17% on the 8,192 + 512 window. Time that window and
the two flagged charts explicitly, and include unseen images before
considering promotion.

Run with Python 3.12 from the repository root using the private evidence
directories above. Keep the output private with the source traces.

```sh
umask 077
CUDA_VISIBLE_DEVICES="" python3 -B test/small_persistent/vision_screen.py \
    "$SV11" "$SV12" >"$OUT/final.json"
```

Evidence on rtx-85b4 is under `/data/scratch/ifn-sv13.1htVjJ2K`.

| Artifact | SHA-256 |
| --- | --- |
| First pass (`screen.json`) | `9221489e19cbcf1ca7810110586c4d99cf36d59ca216586f988884852d5974be` |
| Second pass (`final.json`) | `6cd32b1b1a549963cd604fb22e66c283103160ce00d62568bc775abd4d528f71` |

## S-V14 native four-use minimum

The diagnostic build at `cf1678d` inherits half the resident score
only for experts selected at least four times in the current layer of
a prefill of at least 128 positions. The ordinary prompt seed remains
a lower bound. Cache capacity, protection, victim selection and the
production worker are unchanged. S-V13 estimated about 47 / 46 ms of
link traffic saved per repeat / new-topic chart pair before staging
and overlap. Use the S-V7 timing gate against both controls.

The test kept the S-V12 chart schedule intact, then appended six
primer / image / follow-up trials. Charts 6–11 use new heights and a
different winner for each color permutation. Each color and position
wins twice. Three follow-ups repeat the primer and three change topic.
Each new image appears once per worker. They test generalization within
the same synthetic chart task. The short schedule is unchanged.

On rtx-85b4 the default, candidate and default ran in fresh singleton
processes for each workload. The S-V4 HTTP host and S-V7 control used
the pinned Small checkpoint `885d78bfca61`, context 8,704 and image
limit 512 cells. The candidate used GCC 13.3, CUDA 13.5 and the same
three companion binaries on two RTX PRO 6000 Blackwell Max-Q GPUs.

Use the S-V7 environment and reservation guards, a fresh output directory
and the private S-V11 capture and S-V13 replay directories above.
The reporter is at `801798a`.

```sh
bash test/small_persistent/build-vision-trace.sh "$DEVICES" "$OUT/four" --retain-four
for task in charts short; do
    bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/$task" \
        "--four-$task" "$SERVER" "$OUT/four" || exit 1
done
python3 -B test/small_persistent/four_report.py "$OUT" "$SV11" "$SV13" >"$OUT/report.json"
```

### S-V14 results

**Keep four uses diagnostic pending replication.** All eight median
pair times improved against both controls. No measured phase median
regressed by more than 1.32%, including primers. The controls moved
enough to affect the size of the gain. For example, chart 3 median
decode was 200.2 and 220.3 ms on the two controls and 200.2 ms on the
candidate. Individual trials still include slowdowns.

All 456 requests retired cleanly with identical greedy choices, token
IDs and expert sets across builds. Both controls agreed on residency
across 8,082 HTTP forward calls per build. The 4,536 calls with ordered
picks matched replay on residency, uploads and bytes. The original 12
chart decodes took 3,404 uploads versus 3,760 on each control. All
chart, logo, retrieval and generation checks passed for these fixtures.

Each row contains six matched trials. Pair time excludes the primer
and sums the prefix and follow-up worker calls. Prefill includes the
first output token. Percentages are median paired changes against
control 1 / control 2. Negative means faster.

| Prefix and follow-up | Pair ms, four uses | Pair change | Prefix prefill % | Prefix decode % | Follow-up prefill % | Follow-up decode % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chart and repeat | 11,341 | −1.70% / −1.41% | −0.01 / 0.00 | −4.97 / −5.02 | −9.93 / −8.83 | +0.46 / 0.00 |
| Chart and new topic | 11,278 | −1.62% / −2.19% | −0.14 / −0.14 | −5.41 / −8.90 | −9.09 / −9.85 | +0.09 / −1.16 |
| Chart 1 extra | 11,380 | −0.93% / −3.00% | +0.04 / −0.83 | −2.47 / −6.57 | −8.72 / −10.30 | +1.32 / −3.94 |
| Chart 3 extra | 11,626 | −1.17% / −3.09% | −0.05 / −0.53 | −1.00 / −6.33 | −8.10 / −8.32 | +0.43 / −4.66 |
| Unseen charts | 11,370 | −1.61% / −1.14% | −0.10 / +0.06 | −2.70 / −3.19 | −9.17 / −9.16 | −0.26 / +0.75 |
| Logo and repeat | 8,736 | −4.36% / −1.65% | −1.98 / +0.10 | −11.48 / −8.83 | −10.31 / −9.14 | −5.52 / +0.17 |
| Routes and repeat | 6,477 | −4.01% / −1.51% | −1.63 / −0.04 | −5.51 / +0.09 | −10.74 / −9.58 | −4.90 / +0.63 |
| Logo and new topic | 9,182 | −3.18% / −1.46% | −1.08 / 0.00 | −13.10 / −6.54 | −8.07 / −7.04 | −6.74 / +0.78 |

Unseen chart pairs improved in every trial. Their decode uploads fell
from 1,860 to 1,676. Chart 6 took 217.4 ms to decode versus 216.1 and
207.3 ms (+0.59% / +4.89%) despite 28 fewer uploads. Chart 7 changed
by +2.71% / −3.08%. Charts 8–11 decoded faster against both controls.
The six chart 3 repetitions ranged from −14.57% to +8.71% across
comparisons. Replicate with fresh controls, repeat charts 3 and 6
individually and repeat the full window before changing any default.

Single stress observations are prefill / decode in milliseconds.

| Request | Control 1 | Four uses | Control 2 |
| --- | ---: | ---: | ---: |
| 4,096 retrieval | 6,749 / 226 | 6,763 / 230 | 6,714 / 228 |
| 8,192 retrieval | 7,257 / 251 | 6,628 / 209 | 7,152 / 254 |
| 8,192 + 512 | 8,415 / 17,396 | 7,902 / 17,419 | 8,390 / 18,378 |
| Warm replay | 1,654 / 2,991 | 1,580 / 2,936 | 1,672 / 3,225 |

Driver 620.70.10 reported 300 W limits. Peak sampled GPU usage was
93,482 / 93,250 MiB on every worker, peak RSS 365.70 GiB and swap
zero. Both guarded runs ended with 2 / 26 MiB idle, no compute
processes and unchanged monitored services. Ordinary vision, throughput
and interactive worker preprocessing matched S-V12 byte for byte.

Evidence on rtx-85b4 is under `/data/scratch/ifn-sv14.gb33ucbz`.

| Artifact | SHA-256 |
| --- | --- |
| Four-use diagnostic provider | `ce80ba9c2b6671b1dcfb422df8ca8320cce7de45b53f4ba406a1a8506629abc7` |
| Chart inputs | `9b534301314139387c716f406a80fcf60b69ff70f20738a6d832caa4235f6bae` |
| Comparison (`report.json`) | `a2ea024a8d78428b63aea58834d5dc7b1a7aacb232a74a405fb096ccfd158bd2` |

## S-V15 replication protocol

Use the S-V14 binaries and unchanged four-use policy. The primary
comparison repeats all eight S-V14 workloads in fresh default,
candidate and default processes. The S-V14 median pair improvements
were 0.93–4.36% against individual controls. The S-V13 transfer
estimates still apply. Keep the S-V7 decision rule and report both
controls separately. Check chart 3 variability, chart 6's one-off
slowdown and full-window decode explicitly.

After the original 96 chart requests, append six blocks of three
trials using every permutation of the following order once.

| Arm | Primer | Prefix | Follow-up |
| --- | --- | --- | --- |
| replica3 | Essay 3 | Chart 3 | Essay 3 or 9 |
| replica6 | Essay 0 | Chart 6 | Essay 0 or 6 |
| context | 8,192-token retrieval | 8,192-token image prompt + 512 outputs | Essay 0 |

Alternate repeated and unrelated chart follow-ups. Each arm appears
twice per position. The new blocks measure sensitivity to request
history on familiar inputs. They do not add independent images.
Keep the separate 56-request short workload. Compare each worker's
original schedule against its S-V14 counterpart, including token IDs,
expert demand, residency, upload counts and bytes at every forward.
Check the added trials across workers, including the 512-token budget
and warm replay. Never pool these trials with the original measurements.

Use the S-V7 environment, exclusive reservation, fresh output directory
and the S-V11, S-V13 and S-V14 evidence paths above. From the source
root at `c2f0b04`, set `FOUR` to the verified S-V14 candidate prefix.

```sh
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/charts" \
    --four-replica "$SERVER" "$FOUR" || exit 1
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/short" \
    --four-short "$SERVER" "$FOUR" || exit 1
python3 -B test/small_persistent/replica_report.py \
    "$OUT" "$SV11" "$SV13" "$SV14" >"$OUT/report.json"
```

### S-V15 results

**The pair improvement replicated.** Four uses shortened all 66 matched
pairs against both controls. The eight original workload medians improved
by 1.12–2.05%. Across all eleven arms the largest phase median slowdown
was 2.08% for the primer decode before charts 6–11. The diagnostic
passes the S-V7 timing screen on these fixtures. Keep the production
default pending broader image quality and sustained stability evidence.

The 25–26 December 2026 run on rtx-85b4 used the verified S-V14 binaries,
checkpoint, host, two RTX PRO 6000 Blackwell Max-Q GPUs and driver
620.70.10. All 618 requests retired cleanly with matching choices,
token IDs and expert sets. The two controls agreed on residency for
14,130 forward calls across the two workloads. Each worker matched
its S-V14 counterpart on the original schedule (8,082 calls across both
workloads), including residency, upload counts and bytes. All 4,536
calls covered by ordered picks matched the replay. Retrieval, logo,
chart answers, the full output budget and warm replay passed.

Each row covers six trials. Values are median paired percent changes
against control 1 / control 2. Negative means faster. Pair time sums
the prefix and follow-up forward calls, excluding the primer. Prefill
includes the first output token. The last three rows come from the
additional blocks.

| Workload | Pair % | Prefix prefill % | Prefix decode % | Follow-up prefill % | Follow-up decode % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chart and repeat | −1.24 / −1.18 | +0.12 / +0.13 | −6.16 / −4.83 | −9.31 / −9.45 | +0.37 / +0.06 |
| Chart and new topic | −1.39 / −1.56 | −0.01 / +0.09 | −4.40 / −5.80 | −9.06 / −8.97 | +0.37 / −0.62 |
| Chart 1 extra | −1.54 / −1.46 | −0.07 / +0.03 | −5.55 / −4.33 | −9.59 / −9.61 | +0.40 / +0.39 |
| Chart 3 extra | −1.34 / −1.20 | +0.04 / +0.04 | +0.48 / −1.25 | −8.27 / −8.03 | +0.08 / −0.39 |
| Charts 6–11 | −1.76 / −1.82 | 0.00 / −0.06 | −3.41 / −8.46 | −9.68 / −9.71 | −0.95 / −0.79 |
| Logo and repeat | −1.39 / −2.05 | +0.07 / −0.05 | −5.97 / −8.09 | −9.29 / −9.17 | +0.16 / −2.35 |
| Routes and repeat | −1.53 / −1.78 | +0.06 / +0.09 | −1.17 / −2.29 | −9.33 / −9.25 | −0.24 / −2.32 |
| Logo and new topic | −1.12 / −1.21 | −0.10 / +0.01 | −9.55 / −12.82 | −6.77 / −6.68 | +0.12 / +1.75 |
| Chart 3 replication | −1.23 / −1.20 | −0.01 / +0.07 | −6.27 / −1.92 | −7.99 / −7.82 | +0.26 / −0.32 |
| Chart 6 replication | −1.43 / −1.38 | +0.04 / +0.06 | −5.47 / −3.82 | −8.44 / −8.67 | −0.46 / −0.49 |
| Full window and replay | −1.44 / −1.85 | −6.46 / −6.66 | +0.56 / +0.19 | −0.05 / +0.01 | −1.05 / −0.56 |

Chart 6 decoded faster in all six additional trials. Chart 3 remained
variable, with individual decode changes from −11.01% to +4.14%.
The full window took 17,522 ms median decode versus 17,433 and
17,493 ms. Its individual changes ranged from −0.39% to +1.57%.
The original single 4,096-token retrieval decoded in 242 ms versus
227 and 243 ms. That isolated slowdown against one control warrants
repetition before claiming a benefit at half context.

Peak sampled GPU use was 93,482 / 93,250 MiB on all six workers.
Peak process RSS reached 365.70 GiB with zero swap. Both guarded
runs ended at 2 / 26 MiB idle with no compute processes and identical
before and after service states. Evidence is under
`/data/scratch/ifn-sv15.lLLDo2nl` on rtx-85b4. The chart input
manifest matched S-V14. The SHA-256 of `report.json` is
`c737c0d7e45d3c14f0a32275622b1bac150396139ea4ac494e420fefef0e985f`.

## S-V16 mixed workload and answer quality

**Keep the default.** The timing and stability checks were encouraging
but the strict image-answer gate failed on both policies. S-V15 had
one slower 4,096-token decode against one control. Here twelve matched
trials per worker showed a smaller 0.66–1.01% median increase. S-V13's
historical transfer estimate applies to the chart pairs it studied.
There was no ordered-pick forecast for the new pictures.

The 26 December 2026 run on rtx-85b4 reused the S-V14 binaries, pinned
Small checkpoint and two RTX PRO 6000 Blackwell Max-Q GPUs with driver
620.70.10. Three fresh singleton workers ran default, four uses,
default under the S-V7 guards. Each received two warm-ups and two
identical passes of six ten-request cycles without a worker restart.
Each cycle asked about the leftmost disk color, a shape and a disk
count, then ran essay 5, chart 5, essay 5, 4,096 and 8,192 retrieval,
the 8,192 + 512 image window and essay 0. Each new task had six
distinct synthetic pictures and three balanced target words. The
padded prompts had 1,024 tokens and a 16-token answer limit.

All 366 requests retired cleanly. The 10,330 forward calls per worker
matched on token IDs and expert demand. The controls matched on
residency and transfers. Reused fixtures matched S-V15 output
signatures. Both passes on all three workers returned exact answers
on 6/6 position, 5/6 shape and 0/6 count pictures. The remaining
seven responses hit the token limit. The strict gate therefore
reports 14 failures per worker. Retrieval, chart, long-generation
and warm replay checks passed.

| Worker forward time | Four uses, median ms | Paired change vs control 1 / 2 |
| --- | ---: | ---: |
| 4,096 retrieval prefill | 6,718 | 0.00% / +0.02% |
| 4,096 retrieval decode | 232 | +1.01% / +0.66% |
| 8,192 retrieval prefill | 6,611 | −8.80% / −8.85% |
| 8,192 retrieval decode | 211 | −10.55% / −12.00% |
| Full image window prefill | 7,919 | −5.37% / −5.37% |
| Full image window decode | 17,516 | −0.01% / +0.07% |
| Chart and repeat | 11,261 | −2.39% / −2.09% |
| Full window and replay | 30,043 | −1.54% / −1.43% |
| Ten-request cycle | 78,052 | −3.63% / −3.51% |

The cycle includes the failed visual answers. Percentages are medians
of matched changes over twelve cycles. The second pass changed cycle
time by −0.21%, −0.09% and −0.02% respectively against the first pass
at matching positions. Worker observation lasted 1,078 / 1,046 / 1,076
seconds including startup. In samples from 25–33% and 67–75% of each
run, median GPU memory stayed at 93,482 / 93,250 MiB. Median process
RSS increased by at most 3 MiB between those intervals. Peak RSS was
365.70 GiB with zero swap. This bounded run cannot establish long-term
stability under production load.

### S-V16 answer diagnostic

After the first default worker hit the output limit, a separate
default / four uses / default comparison repeated all 18 padded
pictures with a 256-token limit and added the same pictures and
questions without archive padding or the instruction to ignore it.
The direct requests used 541–544 prompt tokens. No answer in this
comparison reached the new limit. The original padded output prefixes
matched exactly, including expert demand and greedy IDs. All three
workers agreed on the 36 responses and 862 forward calls each.

| Exact answers per policy | Padded, 16 tokens | Padded, 256 tokens | Direct, 256 tokens |
| --- | ---: | ---: | ---: |
| Leftmost color | 6/6 | 6/6 | 6/6 |
| Shape | 5/6 | 5/6 | 0/6 |
| Count | 0/6 | 0/6 | 5/6 |

More output tokens alone did not improve exact answers. The padded
misses and direct shape misses included additional text. The direct
count miss returned the correct quantity as `2` instead of `two`.
These are strict response-contract failures. They do not establish
seven visual recognition errors. Both report commands write evidence
and return failure on this gate. Keep the scores and inspect the
provider's answer formatting and final-answer handling before changing
policy. The second comparison tests quality only.

Both guarded runs verified identical service states and ended with
no compute processes and 2 / 26 MiB idle. Use the S-V15 environment,
verified S-V14 binaries, reservation guards and fresh output paths.
The original schedule ran at `c74ed2e`, the follow-up and both
reporters at `56d6e85`.

```sh
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/charts" \
    --four-stability "$SERVER" "$FOUR" || exit 1
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/answers" \
    --four-answers "$SERVER" "$FOUR" || exit 1
python3 -B test/small_persistent/stability_report.py "$OUT/charts" "$SV15" >"$OUT/charts.json"
python3 -B test/small_persistent/answers_report.py "$OUT/answers" "$OUT/charts" >"$OUT/answers.json"
```

Evidence on rtx-85b4 is under `/data/scratch/ifn-sv16.GiuHIND4`.

| Artifact | SHA-256 |
| --- | --- |
| Stability (`charts.json`) | `c4049f84ea59b057821e021074e159734658c21af3d7876b376b39418c168883` |
| Diagnostic (`answers.json`) | `735fa98108ba092b21251149082ca01c5302497a0d57aedf0c4eb1b3fef233e6` |

## S-V17 image answer channels

**Preserve the adapter and strict scores.** The extra text came from
model-generated text sections. No sampled visual response in S-V16
contained a thinking marker. The template permits multiple text parts,
so discarding every part except the last could remove valid content.
The last-section results below are an offline diagnostic only.

On 26 December 2026 the CPU audit on rtx-85b4 checked 216 recorded
visual responses across both S-V16 comparisons. They cover 54 distinct
fixture and budget combinations. Identical repetitions were checked
against the same token IDs and stored answer. The 36 extended and
direct cases reuse the original 18 pictures.

| Case | Strict exact | Last text at EOS | Multiple text sections | Incomplete |
| --- | ---: | ---: | ---: | ---: |
| Padded, 16 tokens | 11/18 | 11/18 | 0 | 7 |
| Padded, 256 tokens | 11/18 | 18/18 | 7 | 0 |
| Direct, 256 tokens | 11/18 | 17/18 | 6 | 0 |

All 13 multi-section responses ended with the expected word. The
single-section direct count miss returned the numeral `2`. A token
limit alone does not establish a final answer. The diagnostic requires
the end-of-sampling marker and keeps the original word targets.

### Checks and limits

- Small image serving requests raw generated IDs. The image adapter
  in `src/serving/tools/inkling.c` renders the prompt and handles both
  streamed deltas and the buffered message. The provider text-chat
  renderer is a separate path.
- Rebuilt input hashes matched the frozen manifests. Native prompt
  tokens matched the checkpoint Jinja template with
  `reasoning_effort='none'`, including expansion of the image slot to
  512 cells. The driver uses the pinned tokenizer.
- An independent marker scan distinguished text (200004), thinking
  (200008), section end (200010) and sampling end (200006). Each
  distinct generation was replayed twice through the C adapter, with
  reasoning delivery disabled and enabled. Concatenated deltas and
  buffered content matched the decoded sections and the saved HTTP
  answer after the original whitespace trimming. Synthetic tests
  separately exercise explicit thinking, multiple text sections and
  truncation because the saved generations never emitted thinking.
- No new GPU inference or live network streaming was needed. This
  test does not determine why the model emitted multiple text parts
  or whether other prompts will behave the same way.

Use the S-V16 private evidence root as `SV16` and the S-V2 offline
Transformers environment with the pinned Small checkpoint. Build
the driver at `585ac2f` or later and run the audit at `b7c083c`.

```sh
umask 077
make .build/tools-driver
CUDA_VISIBLE_DEVICES="" python3 -B test/small_persistent/vision_channels.py \
    "$SV16" "$MODEL" .build/tools-driver >"$OUT/channels.json"
```

The aggregate report on rtx-85b4 is
`/data/scratch/ifn-sv17.dHu1hWMW/channels.json`. Its SHA-256 is
`bae60bbd51d117e9d0826aa40f1510528f114006c65d314c723e0b97b80c5d67`.

## S-V18 prompt comparison

The first comparison used all 18 S-V16 scenes at temperature zero,
with a 16-token limit. Each of three formulations ran directly and
with archive padding to 1,024 tokens. The original reproduced S-V16.
The brief questions requested an answer by category without listing
options. The label format requested one lowercase word, then gave
the category and choices on a new line. See
`test/small_persistent/http_prompts.py` for the exact text. Each
task saw every condition once per round, with all ordered transitions
between conditions represented across the six images. Two warm-ups
preceded 108 measured requests per worker.

All three workers agreed on all 972 generated IDs and expert sets
per worker. Every original input hash and output prefix matched
the corresponding S-V16 diagnostic. Scoring required a stop and the
entire whitespace-trimmed, lowercased response to equal the target
word. No partial responses, final-section substitutions or numeral
aliases received credit. Each task column is out of six.

| Context and wording | Position | Shape | Count | Total / 18 | Hit limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct original | 6 | 0 | 5 | 11 | 6 |
| Direct brief | 4 | 6 | 6 | 16 | 2 |
| Direct label | 4 | 6 | 6 | 16 | 2 |
| Padded original | 6 | 5 | 0 | 11 | 7 |
| Padded brief | 6 | 6 | 3 | 15 | 3 |
| Padded label | 0 | 0 | 0 | 0 | 18 |

The strict 36-case gate failed for all three formulations. Brief
wording improved the combined score to 31/36 from 22/36. It still
missed two direct position cases and three padded counts. Every
padded label response exhausted its budget.

### Timing on the original scenes

Medians in milliseconds exclude warm-ups. Prefill includes the first
output token. Each percentage compares total worker forward time on
matched images against original wording in the same context and
worker. Different generated lengths, direct prompt sizes and prior
cache history all affect these measurements.

| Context and wording | Four uses prefill | Four uses decode | Total ms, default / four uses / default | Total change %, same order |
| --- | ---: | ---: | ---: | ---: |
| Direct original | 4,002 | 178 | 4,799 / 4,314 / 4,807 | — |
| Direct brief | 3,954 | 179 | 4,460 / 4,137 / 4,466 | −6.53 / −3.95 / −6.50 |
| Direct label | 4,544 | 178 | 5,342 / 4,737 / 5,367 | +6.54 / +6.96 / +7.30 |
| Padded original | 6,226 | 184 | 7,159 / 6,443 / 7,178 | — |
| Padded brief | 6,180 | 174 | 7,161 / 6,350 / 7,171 | −0.06 / −1.75 / −0.26 |
| Padded label | 5,684 | 747 | 6,877 / 6,417 / 6,923 | −3.65 / +1.55 / −3.47 |

### S-V18 task-specific follow-up

After seeing the first control's misses, we fixed the following
questions at `8eed1f9` before running the follow-up. This is exploratory
on the original 18 pictures. The 18 new pictures use smaller shapes,
shift the vertical center and reverse the color order. They test new
layouts within the same three tasks. Each task still has three targets
with two examples each. Both sets use identical wording per task.

| Task | Exact question |
| --- | --- |
| Position | Which color is the leftmost disk? Answer only red, green or blue. |
| Shape | What shape is in the image? Answer with only the shape name. |
| Count | How many disks are in the image? Answer with only the number word. |

Padded prompts prefix the question with “Ignore the records.” after
the archive. All three workers passed all 72 scored requests, including
the 36 direct and padded cases on new layouts. No output reached the
16-token limit. The strict comparison uses the whole response as in
the first run. All 378 forward calls per worker agreed on generated
IDs and expert sets, including two warm-up requests.

| Context and layout | Total ms, default / four uses / default | Four uses vs controls, prefill % | Decode % | Total % |
| --- | ---: | ---: | ---: | ---: |
| Direct original | 4,834 / 4,372 / 4,821 | −9.38 / −9.19 | −8.69 / −6.41 | −9.21 / −8.83 |
| Direct new | 5,340 / 4,800 / 5,348 | −9.23 / −8.48 | −5.89 / −5.75 | −9.04 / −8.38 |
| Padded original | 6,992 / 6,302 / 6,992 | −6.89 / −6.62 | −17.14 / −13.51 | −7.38 / −6.96 |
| Padded new | 6,213 / 5,787 / 6,225 | −8.43 / −8.06 | −17.27 / −16.28 | −8.59 / −8.20 |

Each percentage is a median of 18 paired changes against the first
and second controls respectively. Timing covers worker forwards only.
The images and cache histories differ between comparisons, so these
figures cannot isolate a speed gain from the new wording itself.
Keep the production default. This workload used repeatable synthetic
images and does not qualify unrestricted user prompts or other models.
Do not rewrite user questions or discard earlier text sections.

### S-V18 reproduction

The two runs on 26 December 2026 used the S-V14 binaries, pinned Small
checkpoint, 8,704-token context and 512 cells on rtx-85b4. Both used
fresh default / four uses / default singleton processes on two RTX PRO
6000 Blackwell Max-Q GPUs, driver 620.70.10. Peak sampled GPU usage
was 93,482 / 93,250 MiB on every worker, with no swap. Both guarded
runs ended at 2 / 26 MiB idle without compute processes or changes in
monitored services. All 552 requests retired cleanly, including the
first comparison's strict answer failures.

Use the S-V7 environment, exclusive reservation and fresh output
paths. Set `SV16` to the evidence root above and `FOUR` to the S-V14
diagnostic prefix. The first run used `99a0ab6`. The final reporter
at `2ba929f` reproduced the first report byte for byte. Its `prompts`
invocation returns nonzero after writing the first report because
none of the three original formulations met the gate.

```sh
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/charts" \
    --four-prompts "$SERVER" "$FOUR" || exit 1
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/alternate" \
    --four-transfer "$SERVER" "$FOUR" || exit 1
python3 -B test/small_persistent/prompts_report.py "$OUT/alternate" "$SV16" transfer >"$OUT/alternate.json"
python3 -B test/small_persistent/prompts_report.py "$OUT/charts" "$SV16" prompts >"$OUT/charts.json"
```

Evidence on rtx-85b4 is under `/data/scratch/ifn-sv18.wzAiE0rM`.

| Artifact | SHA-256 |
| --- | --- |
| First comparison (`charts.json`) | `1a74ba1b1c6aa3b1814a4d1fdd6701faa867068176f30f2ca91ebda0fc94fef5` |
| Task-specific comparison (`alternate.json`) | `00536fa9c9c8edbf87f89d110b48fbad2085a87d5d1ca24b7614e4dd44fd0c6e` |

## S-V19 real-photo protocol

S-V18 used related synthetic layouts. This comparison uses external
[Imagenette 320](https://github.com/fastai/imagenette#imagenette)
validation photographs and their original ten class labels. Keep the
[archive](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz),
sample and generated evidence outside the checkout and distribution.
The complete archive passed gzip verification with SHA-256
`569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c`.
This is a stratified diagnostic on 60 photographs. The sample is too
small for a general benchmark claim, and training overlap is unknown.

### Sample and scoring

Use validation rows with the unmodified label column
`noisy_labels_0`. Within each class rank paths by ascending SHA-256
of UTF-8 `S-V19/` followed by the CSV path. Select the first six RGB
JPEGs. Before inference, exclude the grayscale file
`val/n03394916/n03394916_60810.JPEG` and take the next ranked file
in that class. Preserve the published image bytes and dimensions.
The staged manifest binds every filename and JPEG digest. Its SHA-256
is `ec9cde209a4a836e25a1634ca9f26fabcbb0e349b7cbf2b615a8a7244a070396`.
The original label file hash and ten fixed answer strings are in
`test/small_persistent/photo_sample.py`.

All 60 files passed local native JPEG preparation and decoding with
64–176 cells. This used a temporary copy of the test driver with a
128 KiB body buffer and the image decode call enabled. The ordinary
64 KiB test driver could not hold the largest Base64 request. Production
limits are unchanged. This check covers the codec only.

Use one question for every photo. Ask for one category from the same
ten labels, without providing the filename or class ID. Require EOS
within 16 greedy outputs and an exact match to the whole stripped,
lowercased label. No aliases, last-section selection or partial credit.
Report correct and truncated counts per class and context. Retain every
miss. The reporter writes its evidence and returns failure for any
miss. Evaluate agreement between cache policies independently.

### Matched transitions

Use the S-V14 binaries, S-V7 exclusive reservation and watchdog,
fresh output paths and a prepared 8,704-token singleton. Each worker
starts with two 96-token text warm-ups. Each photo appears once
directly and once with a 1,024-token padded input. The first pass
assigns three images per class to each context and the second reverses
the assignment. Separate presentations by 60 trial positions. Follow
every image with the same 96-token essay. This yields 242 requests per
worker, or 726 across default / four uses / default.

Compare prefill and decode separately for each image and follow-up
against both controls. The primary metric sums worker forward time
for the image and follow-up. Apply the S-V7 timing gate separately
to each context, including the roughly 3% phase limit. Check identical
choices, expert sets and token IDs, control residency, both GPU budgets
and service state. Record whether direct prompts reach the 128-position
inheritance threshold.

```sh
umask 077
export INKLEBERRY_TEST_PHOTOS="$OUT/rgb"
python3 -B test/small_persistent/photo_sample.py "$ARCHIVE" "$INKLEBERRY_TEST_PHOTOS"
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/photos" \
    --four-photos "$SERVER" "$FOUR" || exit 1
python3 -B test/small_persistent/photos_report.py "$OUT/photos" \
    "$INKLEBERRY_TEST_PHOTOS" >"$OUT/photos.json"
```

### S-V19 results

On 2026-12-26 the three workers completed all 726 HTTP requests on
`rtx-85b4` with two RTX PRO 6000 Blackwell Max-Q GPUs, driver 620.70.10,
CUDA 13.5 and Small revision `885d78bfca61`. Each worker made 12,564
forward calls. Greedy choices, token IDs and expert sets matched across
workers. Both controls reproduced the same cache residency. Direct inputs
spanned 129–241 positions, so every photo reached the inheritance threshold.

**The exact-label gate failed on all three workers.** Each scored 60/60
direct and 47/60 padded. Twelve padded responses reached the 16-token
limit without EOS. The remaining miss completed with “chainsaw” for a
tench. The reporter wrote the results and returned failure as intended.
The truncated responses cannot establish which class the model would
have supplied with a larger budget.

| Class (six photos each) | Padded exact | Padded without EOS |
| --- | ---: | ---: |
| tench | 3 | 2 |
| English springer | 4 | 2 |
| cassette player | 5 | 1 |
| chainsaw | 5 | 1 |
| church | 4 | 2 |
| French horn | 6 | 0 |
| garbage truck | 4 | 2 |
| gas pump | 4 | 2 |
| golf ball | 6 | 0 |
| parachute | 6 | 0 |

Worker forward times include every miss. Each time is a median in ms.
Changes are medians of 60 per-photo percentage changes against each
control. Negative values mean faster execution.

| Input and phase | Default 1 | Four uses | Default 2 | Change vs 1 / 2 |
| --- | ---: | ---: | ---: | ---: |
| Direct image prefill | 4300.89 | 4271.67 | 4279.07 | −1.06% / −0.04% |
| Direct image decode | 225.56 | 213.74 | 222.52 | −5.27% / −2.22% |
| Direct follow-up prefill | 1518.71 | 1448.01 | 1523.84 | −5.12% / −4.71% |
| Direct follow-up decode | 3232.74 | 3175.21 | 3191.25 | −2.40% / −0.92% |
| **Direct pair** | 9328.96 | 9102.52 | 9214.72 | **−2.27% / −1.06%** |
| Padded image prefill | 6118.33 | 6085.70 | 6095.25 | −0.43% / −0.05% |
| Padded image decode | 277.23 | 244.11 | 265.54 | −10.40% / −6.89% |
| Padded follow-up prefill | 1823.84 | 1530.16 | 1808.15 | −15.46% / −15.01% |
| Padded follow-up decode | 3267.23 | 3198.98 | 3208.92 | −2.33% / −0.27% |
| **Padded pair** | 11516.62 | 11095.15 | 11428.31 | **−3.85% / −2.63%** |

Four uses passed the median timing gate in both contexts. The largest
padded saving came from prefill of the subsequent essay. Individual
pairs could still slow down. Sampled GPU memory peaked at 93,482 and
93,250 MiB. Both devices returned to idle at 2 and 26 MiB with no
compute processes. Service state matched the initial snapshot.

Keep the default. Next, repeat the same photo prompts with a larger
output budget, check the original token prefixes and score the entire
response under the same exact-label rule. Separate truncation, extra
text and completed wrong labels.

| Artifact | SHA-256 |
| --- | --- |
| Shared `inputs.json` | `2668a57682b280e0b88023208ebfc70f9f0c91f11a11a79a261af8fa82604518` |
| `photos.json` | `c354a56574650debdca532f2ea7253a18bfc3befdfd27ceacb245ba15abaec83` |

## S-V20 photo answer budget

Repeat the [S-V19 schedule](#matched-transitions) with the same binaries,
images, questions and text requests. Raise only the photo output limit
from 16 to 256 greedy tokens. Use the same exclusive reservation and
watchdog. Keep the S-V19 evidence directory intact and use a fresh OUT.

```sh
umask 077
export INKLEBERRY_TEST_PHOTOS="$SV19/rgb"
bash test/small_persistent/qualify-vision.sh "$CONTROL" "$OUT/photos" \
    --four-photo-budget "$SERVER" "$FOUR" || exit 1
python3 -B test/small_persistent/photos_report.py "$OUT/photos" \
    "$INKLEBERRY_TEST_PHOTOS" "$SV19" >"$OUT/photos.json"
```

The reporter verifies the S-V19 report and input digests and provider
identities. It compares tokens and selected expert sets through the
original cutoff or EOS, including every text replay. It checks all three
new workers through the full generation. A correct answer requires EOS
and the exact label across the entire returned content after trimming
and lowercasing. The report distinguishes a missing EOS, an incorrect
listed label and other text. Any miss still produces a nonzero exit
after the report is written.

### S-V20 results and decision

On 2026-12-26 all three fresh workers completed 242 requests each on
the same two GPUs on `rtx-85b4` as S-V19. All original prefixes matched.
The three workers agreed on choices, tokens and expert sets across
13,635 forward calls each. Both controls reproduced cache residency.

| Input | Exact at 16 | Exact at 256 | Still limited | Other text | Wrong label |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 60/60 | 60/60 | 0 | 0 | 0 |
| Padded | 47/60 | 57/60 | 1 | 1 | 1 |

Ten of the twelve previously truncated answers passed at 59–155 tokens.
One gas pump response used all 256 tokens without EOS. One tench
response completed after 119 tokens with two ordinary text sections.
Another tench still returned “chainsaw” after six tokens. The strict
reporter returned failure as intended. No previously correct case failed.

Each time below is the four-use median in ms. Changes are medians of
60 paired percentage changes against the first and second defaults.
Negative changes mean faster execution. All failures are included.

| Phase | Direct ms | Direct change vs 1 / 2 | Padded ms | Padded change vs 1 / 2 |
| --- | ---: | ---: | ---: | ---: |
| Image prefill | 4439.57 | −2.77% / +1.22% | 6327.91 | −2.56% / +1.42% |
| Image decode | 233.08 | −1.13% / −0.22% | 260.91 | −4.36% / −5.33% |
| Follow-up prefill | 1499.89 | −6.80% / −3.72% | 1582.59 | −16.39% / −13.16% |
| Follow-up decode | 3344.82 | −0.71% / +1.79% | 3367.67 | −1.19% / +0.54% |
| **Pair** | **9530.29** | **−2.96% / +0.04%** | **11587.54** | **−3.95% / −1.10%** |

The largest phase slowdown was 1.79%, within the roughly 3% limit.
Direct pairs effectively tied the second control, missing the requirement
to improve against both. Padded pairs improved against both. Peak sampled
GPU memory stayed at 93,482 and 93,250 MiB. No worker swapped. Both
devices returned to idle at 2 and 26 MiB with no compute processes.
Service state was unchanged.

**Close the retention experiment and keep the standard build.** The
direct speed gain did not replicate consistently. The remaining answer
failures were identical across policies. Applications requiring a single
label must still validate the full response. A larger budget alone cannot
correct a completed wrong label.

The external S-V20 `photos.json` SHA-256 is
`2ee4703745ad8c1f3173eabef04b826b1c120b92f93cfec802ac6800d25f07e0`.
