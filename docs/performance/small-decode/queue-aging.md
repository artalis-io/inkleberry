# Small expert scoring across four consecutive slot replacements

## What changed

The [one-replacement experiment](dynamic-aging.md) found a throughput
gain from retaining and aging expert scores. This test asks whether the
gain survives longer queues and different run orders. It reuses the same
nine 8K prompts, isolated references, pinned buffers and dual-GPU budgets.
These are repeat workloads. No new holdout is claimed.

Each group runs in its own process. Each process runs both slot orders
in each arm. Expert residency persists across arms. The control seeds
scores from the last prompt. The candidate averages prior scores with
the incoming seed when a peer is active and halves scores before every
129th, 257th, ... paired advance within one membership. An admission
resets the interval counter. No kernel or allocation change is involved.

| Group | Scalar archive rows A, B, C | Arm sequence |
|---|---|---|
| 0 | H1, C0, H3 | Aging, control, control |
| 1 | C4, H5, C3 | Control, aging, control |
| 2 | H6, C6, C5 | Control, control, aging |

H and C denote zero-based Held-plain and Code-plain rows. Each row is
first checked in isolation for 512 output IDs and the full logit digest.
The queue then checks each delivered token and its logit digest against
the corresponding isolated step. Prompt reuse requires a retired ticket.
The executor must reject a stale cancellation after slot reuse.

| Starting slot | FIFO order | Slots | Cancel after delivery |
|---|---|---|---|
| 0 | A B C B C A | 0 1 1 1 1 0 | Second request, 130 of 512 |
| 1 | A C B C B A | 1 0 0 0 0 1 | Third request, 131 of 512 |

Both schedules deliver 512, 130, 131, 41, 384 and 256 tokens respectively.
Each includes six first tokens, 235 peer steps during admissions, 578
two-request advances and 57 solo tail steps. The five memberships last
129, 130, 40, 24 and 255 paired advances. Only three trigger aging.
The last refill replaces the original survivor in the opposite slot.

Paired rate counts 1,156 tokens over the timed two-request advances.
Delivered rate counts 1,454 over the entire schedule including prefill,
validation and logging. Refill latency is the slowest of four admissions
until first token, excluding prior FIFO wait. Survivor gap covers request
one after first token. Uploads count staged expert bytes.

Each change compares aging with the mean of both controls for the same
group and starting slot. Report the median of six changes and the range
across all 27 ordered resamples of three whole groups. This measures
sensitivity to group choice. Workload and rotation remain confounded,
and the two schedules in a worker share cache history.

## Results on core-1

**Keep aging opt-in.** It reduced expert transfers in every comparison.
The throughput and survivor latency gains depend on the workload and run
order. In group 0, the second control beat aging in both slot orders on
paired and delivered rate despite transferring more bytes. The paired
rate of the controls in slot order 0 alone moved from 36.98 to 40.29
tok/s around an aging result of 39.09 tok/s. A default change would need
repeat measurements within each group with balanced ordering.

| Metric | Aging median [min, max] | Matched change % [resampled range] | Better than both controls |
|---|---:|---:|---:|
| Aggregate paired tok/s | 36.61 [34.55, 40.64] | +3.60 [−0.68, +17.55] | 4/6 |
| Delivered tok/s | 17.67 [16.99, 19.00] | +4.25 [−2.59, +16.86] | 4/6 |
| Paired p95 ms | 75.42 [66.69, 76.30] | −8.28 [−16.55, −1.56] | 5/6 |
| Paired p99 ms | 86.79 [79.29, 89.19] | −8.52 [−15.04, −2.51] | 4/6 |
| Slowest refill s | 8.39 [7.63, 8.83] | −7.22 [−16.21, +1.53] | 4/6 |
| Survivor maximum gap ms | 301 [275, 329] | −10.59 [−13.32, +5.23] | 3/6 |
| Paired uploads GiB | 594.67 [415.04, 688.31] | −8.56 [−11.62, −5.08] | 6/6 |
| All uploads GiB | 1,695.93 [1,379.21, 1,804.46] | −8.85 [−10.31, −5.65] | 6/6 |
| Schedule time s | 82.27 [76.55, 85.59] | −4.07 [−14.52, +2.57] | 4/6 |

The control medians for paired rate were 35.93 and 36.38 tok/s.
Each active lane received 18.30 tok/s at the candidate median during
paired steps. Refill still costs seconds. The paired p99 excludes
prefill and cannot characterize user-visible streaming gaps by itself.

All 18 schedules passed, covering 26,172 queued positions, 72 slot
replacements with stale cancellation checks and 18 injected cancellations.
The nine isolated runs checked 4,608 additional positions. The independent
reader rejected 63 mutated reports. Previous 8K and 21.8K fixed-pair
summaries and the previous single-replacement summary reproduced byte
for byte. This qualifies the experimental native harness only. Mini,
the installed provider and HTTP behavior are unchanged.

## Reproduction

Signed source `9a2ba606e32abf5f612bd621212920e0b3a27741`. Follow the
[8K setup](pinned-generation.md#reproduction) with the original checkpoint,
CUDA 13.5, six OpenMP threads, both RTX PRO 6000 Max-Q GPUs reserved and
the 8K HELD and CODE variables exported. Start with a fresh build directory.

```bash
set -euo pipefail
p=test/small_persistent
bash "$p/build.sh" resident pair
for mode in queue-0 queue-1 queue-2; do
    bash "$p/qualify-pair.sh" resident "$mode" "$mode" --pinned
done
python3 -B "$p/test_dynamic.py" queue-{0,1,2}
python3 -B "$p/score_repeats.py" --queue resident/pair queue-{0,1,2}
```

Core-1 scratch evidence is in `$ROOT/p4-queues` under the same campaign.
See each queue's requests, inputs.sha256 and results, plus aggregate.log,
session.log, host.log and native.csv. Sampled GPU peaks were 93,940 and
95,282 MiB. Minimum available host memory was 415 GiB. Only the test
process appeared in GPU compute samples. Both devices returned to idle
and service states were unchanged.

| Artifact | SHA-256 |
|---|---|
| resident/pair | `14ba2335dbc0194d43b3fc226e5852e63fd21b455654819fda4052f8d18b3b98` |
| queue-0/results | `c0484c2ab93a29bd6bcd75f66ee88a164174a6b4b24866bcf649d58dc0fd8405` |
| queue-1/results | `c87ce5754d81ba8ff4ab1efa39ee5de4608ffb74e0afe99fb79f8dbbaf4075b9` |
| queue-2/results | `0e24e7a0af5d798d4340a481ac16c2c47e4b18d493bab4476604c436416b2fc8` |

Local check, Small admission, install, install-contract, audit, lint,
ShellCheck, Ruff and five offline unit tests passed. Hosted CI and
fresh sanitizer runs were outside this experiment.

See the [installed Small batch and refill qualification](provider-refill.md) for the optional two-request provider builds.
