# Does expert scoring still predict reuse after 512 outputs?

Small's native two-request experiment on core-1 follows the
[interference study](pair-interference.md). It retains the original
two RTX PRO 6000 Max-Q GPUs, checkpoint, arithmetic, sequence budgets,
pinned prefill and cache layouts. The installed provider, Mini and
the default eviction policy stay unchanged.

## Measure saturation first

A prompt gives each expert four points per complete group of four in
the square root of its selection count, up to 28. Each decode step
adds four per distinct selected expert, up to 31. The lowest score
loses its slot, with oldest use breaking ties. The active layer is
protected. If every resident hits 31, only age distinguishes victims.
Scores also persist for evicted experts within a request.

Two isolated 512-output captures at each length record every layer's
ordered picks. Offline replay concatenates lane A then B (and B then A)
before deduplication. No future routes enter the cache policy. Against
the earlier native interference runs, all 16 panels matched both prompt
and decode upload bytes exactly. The capture executable writes files,
so its timing is excluded.

The table reports percentages of resident slots at the maximum,
counting each slot once. Step zero uses the prompt cap of 28. Later
snapshots use 31. Ranges span the two lane orders.

| Prompt | Seed policy | After prefill | 128 steps | 256 steps | 384 steps |
|---|---|---:|---:|---:|---:|
| 8K | Last prompt | 9.2–11.8 | 65.0–70.2 | 95.3–97.9 | 99.6–99.9 |
| 8K | Capped sum | 36.7 | 86.4 | 99.3 | 99.9 |
| 21.8K | Last prompt | 39.5–40.0 | 79.0–79.7 | 97.3–99.6 | 99.99–100 |
| 21.8K | Capped sum | 81.8–83.2 | 99.93 | 99.97 | 100 |

High scores initially predict demand. In the 21.8K AB control, 99.93%
of capped residents were needed in the next 128 steps versus 86.23%
of other residents. By step 384 every resident was capped and 98.37%
were reused in the remaining 127 steps. The cap no longer distinguishes
them. This binary reuse measure does not tell us how soon or how often
a key will be needed. The two workloads differ in content and capacity.

## Policy selection by replay

Each candidate starts after the same two solo and two paired controls.
The figures are GiB of expert uploads during 511 paired advances.
They exclude prefill. Both workload families informed selection.

| Seed and halving interval | 8K AB | 8K BA | 21.8K AB | 21.8K BA |
|---|---:|---:|---:|---:|
| Last prompt | 800.57 | 793.08 | 605.35 | 646.42 |
| Capped sum | 750.88 | 751.20 | 675.32 | 677.51 |
| Mean | 747.92 | 747.30 | 575.10 | 576.82 |
| Last prompt, 32 | 809.51 | 776.29 | 682.17 | 692.28 |
| Last prompt, 128 | 768.57 | 750.17 | 550.50 | 571.01 |
| Capped sum, 128 | 702.36 | 702.71 | 540.88 | 542.67 |
| Mean, 128 | 713.32 | 712.67 | 513.40 | 515.02 |

The mean with a 128-step interval reduced replayed traffic across
all four cases. The capped sum saved another 10–11 GiB on 8K and
cost 27–28 GiB more on 21.8K. Halving every 32 steps with the last
prompt alone regressed three cases. Widening the score cap alone
from 31 to 255 in an exploratory 8K replay moved AB from 800.51 to
799.82 GiB and BA from 793.08 to 782.31 GiB. Keep the existing cap.

The experimental native arm averages two individually capped seeds
using integer division. Before paired advances 129, 257 and 385 it
halves every score on its owning device stripe, including nonresidents.
The timed call includes the CPU loop. It needs no new device buffers,
synchronization or changes to kernel execution. It applies only to
the middle arm of the dedicated test, with ordinary controls before
and after it. The later cancellation and refill drills use the original
policy. They do not qualify aging across dynamic membership changes.

On the previous return controls the measured staging component was
37–41 ms of 63–68 ms per 8K step and 28–29 ms of 59 ms at 21.8K.
If staging time scaled directly with payload, the replayed reductions
would save about 4–6 ms per step. Fixed overhead and imbalance between
devices limit how much of that benefit can reach the caller.

## Native evaluation

Each worker does A and B in isolation, then AB and BA in control,
candidate and control order. Both histories remain independent.
Rates count 1,022 useful tokens per 511 advances across two requests,
excluding prefill, validation and the first prediction per lane.
Each lane receives half the aggregate rate. Total time adds both prompt
calls. Controls are averaged per order. This first pass has one candidate
observation per order. These data are exploratory, with no held-out set.

### Initial 8,192-token pass

| Order | Policy | Decode GiB | Aggregate tok/s | Step p99 ms | Prompt + decode s |
|---|---|---:|---:|---:|---:|
| AB | Control | 800.51 | 24.83 | 140.40 | 55.31 |
| AB | Mean + aging | 713.32 | 25.86 | 127.89 | 54.41 |
| AB | Return | 800.57 | 25.21 | 141.10 | 58.32 |
| BA | Control | 793.08 | 24.16 | 129.61 | 57.43 |
| BA | Mean + aging | 712.67 | 25.60 | 145.48 | 54.79 |
| BA | Return | 793.08 | 27.20 | 117.69 | 52.05 |

Uploads dropped 10.89% and 10.14%. Against the two neighboring
controls, rate changed +3.34% and −0.33%, p99 changed −9.14% and
+17.65%. The BA controls differed by 12.6% in rate. Even the initial
control had higher staging times than the earlier study despite
identical expert payloads. Treat the observed byte savings as stronger
evidence than these timing changes.

The six slowest BA candidate calls were all in steps 489–511. Their
median replayed transfer was 1.304 GiB against 1.310 GiB for the
whole run. None coincided with the six largest uploads. The three
halving calls took 61.32, 85.08 and 65.92 ms, well below p99.
In AB four of the six slowest calls coincided with the largest six
uploads. The BA outliers remain unexplained. Step payloads are replay
estimates validated against native totals at panel granularity.

## Three repeated sessions per prompt length

Each process ran AB and BA after isolated generation, giving six warm
observations per arm at each length. The two directions share prompts
and a process. For each direction and session, compare the candidate
to the mean of its two neighboring controls before taking the median
of the six percentages. This differs from dividing pooled medians.
The ranges below resample whole sessions with both directions kept
together, using all 27 ordered draws. They are descriptive ranges
over three sessions, with no population confidence claim.

| Input | Control before tok/s | Candidate tok/s | Control after tok/s | Paired rate change [resampled range] | Faster than both |
|---|---:|---:|---:|---:|---:|
| 8K | 26.48 [24.16–32.58] | 29.33 [25.60–33.64] | 29.88 [25.21–32.05] | +3.17% [+1.51, +4.06] | 3/6 |
| 21.8K | 31.99 [26.62–33.05] | 35.70 [29.94–36.69] | 32.09 [29.97–34.70] | +6.72% [+5.84, +11.08] | 5/6 |

| Input | Candidate per lane | Median p95 / p99 | Paired p95 / p99 change | Decode uploads | Prompt time | Total time |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 14.66 tok/s | 93.39 / 109.91 ms | −5.76% / −6.37% | −10.52% | −2.02% | −3.66% |
| 21.8K | 17.85 tok/s | 71.33 / 80.38 ms | −8.75% / −12.56% | −17.77% | +0.74% | −3.71% |

At 8K, p99 changed by −8.53% to +4.26% across resamples. At 21.8K
the range was −15.37% to −10.13%. Native upload bytes matched replay
for all 48 timed panels including the return controls. In all 12
paired comparisons the candidate moved fewer bytes than both controls.
The six processes checked 43,008 output positions across the solo and
paired panels, plus cancellation, refill and interleaving drills.
The first two capture processes separately checked 2,048 positions.

**Decision.** Keep mean scoring with 128-step aging experimental.
The traffic reduction is repeatable. Long-document timing is promising,
but the 8K tail regression and variable control rates rule out a general
default change. Test previously unseen combinations of documents,
code and agent prompts before deciding whether to promote this policy.
That should include unequal completion and slot replacement while
aging is active.

The GPU monitors sampled peaks of 94,000 and 95,296 MiB. The four repeat
processes had at least 415 GiB available host RAM at sampled points.
The host monitor saw only the test clients using the GPUs. Its system
locked-page counter does not measure CUDA pinned memory reliably.
The 144 MiB pinned allowance was unchanged. No service was restarted.

## Reproduction and limits

The source is `f333d37d723cd78e78c47742673064335f44f808`. The first
capture build used a staging directory missing VERSION, which emitted
a Make warning. VERSION was restored before building timed executables.
The trace binaries were separate from all timed runs. The final analysis
reader returns per-panel metrics for aggregation. It was reapplied to
the saved output. No installed API, model kernel or precision changes.

Use the same [environment, archives and GPU reservation](pinned-generation.md#reproduction).
The earlier `interference` and `wide-interference` outputs are required.
Run from a fresh checkout with CUDA 13.5. The example uses campaign
paths for the recorded inputs. Request files must agree byte for byte.

```bash
set -euo pipefail
p=test/small_persistent
python3 -B -m unittest discover -s "$p"
for bin in capture wide-capture pair wide; do
    bash "$p/build.sh" resident "$bin"
done
for prefix in '' wide-; do
    binary=resident/pair
    opts=()
    export HELD="$ROOT/p0-replay/Held-plain/long8192/generation.json"
    export CODE="$ROOT/pr159-check/Code-plain/long8192/generation.json"
    if [[ -n "$prefix" ]]; then
        binary=resident/wide
        opts+=(--wide)
        export HELD="$ROOT/p4-parity-return/wide/long21800/generation.json"
        export CODE="$ROOT/dec18WidthCritical/Long-plain/long21800/generation.json"
    fi
    routes="${prefix}routes"
    mode="${prefix}aging"
    ref="$ROOT/p4-interference/${prefix}interference/results"
    bash "$p/qualify-pair.sh" resident "$routes" "$routes" --pinned
    python3 -B "$p/scores.py" "$routes/picks.bin" "$ref" "${opts[@]}"
    for out in "$mode" "$mode-2" "$mode-3"; do
        bash "$p/qualify-pair.sh" resident "$out" "$mode" --pinned
        python3 -B "$p/scores.py" "$routes/picks.bin" "$ref" "${opts[@]}" --candidate "$out/results"
    done
    python3 -B "$p/score_repeats.py" "$binary" "$mode" "$mode-2" "$mode-3" "${opts[@]}"
done
```

Actual sessions alternated 8K and 21.8K within each repetition. Local
evidence on core-1 is under `$ROOT/p4-scores`. See `capture.sh`,
`aging.sh`, `repeat.sh`, `capture.csv`, `native.csv`, `repeat.csv`,
`host.log`, `resident/SHA256SUMS`, `resolution.py`, the mode directories
and their `inputs.sha256`, `results` and `summary` files. The GPU clock
and power settings were left alone. Host load varied. Treat timings as
descriptive workstation measurements. The observed traffic is more
reproducible than the elapsed time.

| Artifact | SHA-256 |
|---|---|
| 8K capture | `584804f660ea626632f28dd8242a1f959250e0f53030c3dc7e48118ec983506b` |
| 21.8K capture | `c218b6918879d99f02ac0bc5a159be53a07fe29db54713ebc4e2b4af079d1b9b` |
| 8K timed binary | `0ad8b47f3dbab46e515f1f3345dc78cebf49b44bafa3212fb7b7843621a78889` |
| 21.8K timed binary | `23c31f3b5795705f3a122c335c02aa84b945f6be04bce0a3293fe4a4b586b0d3` |

Local check, Small admission, install, install-contract, audit, lint,
ShellCheck, Ruff and the five offline tests passed. The report reader
rejected 26 deliberate corruptions across the first two sessions.
The final summary reader checked matching binary and request digests,
distinct results and identical traffic across repeats. No fresh sanitizer,
hosted CI, public provider or HTTP qualification was performed.

See [aging during cancellation and slot replacement](dynamic-aging.md) for the held-out 8K schedules.
