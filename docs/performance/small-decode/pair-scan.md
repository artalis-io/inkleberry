# Small P4 prefill eviction on independent pairs

Signed test client `2b6bc9f819a0825d521ebae5e18a97cc34ed27ea`.
This follows the [peer retention experiment](pair-retention.md).
The scope is the native qualification driver. Small remains experimental.

## Question and prediction

Combined retention preserved useful experts across two prompts but sometimes
increased prompt traffic. The cache currently serves two objectives with the
same score. Prefill will visit every remaining layer in order. Decode will
return to frequently routed experts. Evicting a future layer during prefill
can force a second transfer just before use.

The candidate prefers evicting experts from layers already consumed in
the current scan. The active layer remains protected. A temporary 32-point
credit puts future layers ahead of all consumed layers on a 0–31 scale.
Within either class the existing score and age decide. No score, residency
mapping or buffer is copied to implement the credit. Switching to decode
clears the scan flag. Both arms use the same capped sum of prompt scores.
There is no change to GPU allocation, numerical profile or model kernels.

The original 8K template/code trace predicted the following on replay
after the same preceding panels. These rows were excluded from GPU testing.

| Order | Combined prompt GiB | Scan prompt GiB | Combined decode GiB | Scan decode GiB |
|---|---:|---:|---:|---:|
| AB | 362.88 | 311.41 | 196.86 | 196.72 |
| BA | 367.09 | 323.54 | 196.02 | 197.08 |

At the historical 107.1 GiB/s aggregate pinned copy rate the avoided bytes
represent about 0.41–0.48 seconds of ideal transfer time. Actual staging
also includes host access, routing table updates, synchronization and device
imbalance. The loose ceiling if prompt time fell in direct proportion to
bytes at unchanged decode cost was about 8–10% of total elapsed time on the
development pair. No overlap or clock behavior is assumed by the replay.

## Method

One process kept the mapped checkpoint, both devices and expert cache live.
Each pair started with isolated A and B, then ran AB and BA using combined
retention, scan protection, and combined retention again. The cache carried
over between panels. This measures transitions, including order effects.
It does not reproduce an identical initial cache snapshot on every arm.

| Pair | A | B | Shared 16-token sequences, Jaccard |
|---|---|---|---:|
| 0 | Held 2 | Code 3 | 0% |
| 1 | Held 4 | Code 5 | 0% |
| 2 | Code 2 | Code 6 | 1.66% |

Indices are zero-based in the pinned 8K oracle files. All six prompt token
sequences are distinct from each other and from both development inputs.
There are three underlying pairs and six ordered observations per arm.
The arms share those pairs. The reader reports median paired changes against
the mean of both neighbouring controls. It resamples the three pairs as
units, preserving both orders and all arms. The reported range covers all
27 resamples. This small panel cannot establish population confidence.

Each order includes two full 8,192-token prefills without prefix reuse and
128 two-request ticks. Rate counts 256 useful tokens after first predictions.
Each lane receives half the aggregate rate. Prompt plus decode excludes load,
validation, logging and retirement. The p95 is nearest rank within a panel.
The timers measure native work, not HTTP latency.

## Results on core-1

All six ordered pairs finished sooner than both controls. Columns two
through four show medians across six ordered pairs. The percentage column
uses the matched changes described above, so it need not equal a ratio
of column medians.

| Measure | Before | Scan | After | Paired median change | Resampled range |
|---|---:|---:|---:|---:|---:|
| Prompt uploads GiB | 380.18 | 323.45 | 373.20 | −13.27% | −14.26 to −13.27% |
| Prompt seconds | 19.338 | 17.197 | 19.084 | −9.88% | −10.46 to −9.88% |
| Decode uploads GiB | 109.58 | 111.26 | 109.58 | +1.21% | +0.64 to +1.54% |
| Decode tok/s | 41.35 | 40.99 | 41.97 | −0.94% | −1.60 to +0.10% |
| Tick p95 ms | 66.41 | 66.43 | 64.18 | +2.23% | +1.58 to +4.03% |
| Prompt + decode seconds | 26.184 | 24.231 | 26.021 | −7.21% | −7.76 to −7.21% |

| Pair and order | Total seconds before / scan / after | Scan tok/s aggregate / lane | p95 ms before / scan / after |
|---|---|---|---|
| 0 AB | 24.765 / 22.030 / 24.063 | 43.03 / 21.51 | 65.82 / 66.63 / 64.01 |
| 0 BA | 23.886 / 22.454 / 23.763 | 42.78 / 21.39 | 67.01 / 66.23 / 64.36 |
| 1 AB | 26.712 / 24.109 / 26.121 | 36.30 / 18.15 | 71.38 / 74.11 / 69.58 |
| 1 BA | 25.914 / 24.353 / 25.920 | 36.49 / 18.24 | 70.54 / 72.26 / 69.90 |
| 2 AB | 26.454 / 24.521 / 26.313 | 40.90 / 20.45 | 63.31 / 63.05 / 61.11 |
| 2 BA | 26.463 / 24.508 / 26.443 | 41.09 / 20.54 | 62.74 / 62.03 / 59.10 |

For pair 2, the isolated calls took 3.772 and 4.044 seconds to decode 256
tokens in total, about 32.75 tok/s. All grouped arms exceeded 40 tok/s.
This particular gain is due to grouping. The scan primarily helps prefill.
Pair 1 AB regressed about 5.2% on p95 against the neighbouring mean,
exceeding the 3% guardrail. Keep the candidate opt-in. Before considering
interactive use, measure a separate end-of-prompt cache restoration step
and charge its full cost to the incoming request. Check longer generations
and the survivor gaps during prefill separately.

## Qualification and reproduction

All 24 panels completed. The 18 paired panels matched 4,644 isolated
predictions and full FP32 logit hashes, including first predictions.
The first four IDs of every request matched the external fixture. Both
device snapshots stayed at 91.74 and 93.05 GiB after each panel. These
are post-panel observations. Both idle checks passed and final usage was
2 and 26 MiB. No inference service was changed.

Use the same [environment and reservation](persistent-worker.md) and
verified resident libraries as the [previous study](pair-retention.md).
On core-1 the lab directory is `$campaign/p4-scan`. The output directory
must be new. The optional replay uses the previous private capture.

```bash
python3 -B test/small_persistent/replay.py ../p4-retain/picks.bin
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident study scan
python3 -B test/small_persistent/pair_report.py study/results scan
```

| Artifact | SHA-256 |
|---|---|
| resident/pair | `6fb53259e50152fe376f69f236f7e5046db9a634466529856937a51e35ec1794` |
| study/requests | `36398bbd250e2dadca2e7635fa0cabca0babb402dfe60064b43fd75a3acf5cb6` |
| study/results | `7ab4455c9c8762d8de5a47d3ad8a31c1119e51faa2ce6a1f06a3269519505ffe` |

The regenerated summary matched byte for byte. Missing headers, relabelled
arms and a truncated final panel were rejected. Both prior eight-panel
traffic replays still match. Local check, admission, install-contract,
audit and lint targets passed. No hosted CI or serving qualification ran.

The [restoration trial](pair-restore.md) measures the full admission cost of proactive uploads.
