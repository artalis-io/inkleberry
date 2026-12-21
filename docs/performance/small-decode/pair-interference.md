# Small paired decode and admission interference

The [pinned generation study](pinned-generation.md) found large expert
uploads during independent decode and long pauses when refilling one
slot. The generation fixture used scan protection but discarded the
first prompt's expert scores during the second prompt. This follow-up
tests [combined retention](pair-retention.md) with full 512-token
generations and tests [layer-boundary interleaving](pair-turnover.md)
on the same long inputs. These are native experiments. The installed
provider and Mini have no changes.

## How much transfer could a better cache policy avoid?

The earlier 8K capture has 128 decode ticks per panel. It is separate
from the 511-tick measurements below. Each expert belongs to one fixed
device and encoding pool. On replay, record each pool's resident set
immediately after the prompts. Count unique bytes demanded across
decode and the subset absent from those starting sets. Repeated fills
of a previously used expert add to the latter cost.

For each layer visit, keep all demanded experts resident simultaneously
and replace the eligible expert whose next use is farthest away. This
offline oracle knows future routes and may evict unneeded entries of the
active layer. Those relaxations give an optimistic lower bound on
traffic for that starting state. They give no throughput guarantee.
The small-pool test compares this algorithm against exhaustive eviction
choices on 17,831 sequences with initial states, including empty and
simultaneous demands.

| Simulated panel | Distinct GiB | Initially absent GiB | Lower bound GiB | Replayed GiB |
|---|---:|---:|---:|---:|
| A isolated | 133.65 | 16.13 | 16.13 | 19.36 |
| B isolated | 164.06 | 49.10 | 49.10 | 69.64 |
| AB last prompt | 229.96 | 101.60 | 123.21 | 254.14 |
| BA last prompt | 229.96 | 98.81 | 111.09 | 230.20 |
| AB combined | 229.96 | 91.11 | 104.00 | 196.72 |
| BA combined | 229.96 | 89.73 | 103.15 | 197.08 |

The pair has real capacity pressure. Its 230 GiB working set exceeds
the four pools' combined capacity. Even so, a large share of transfers
comes from reloading previously used experts. With combined scoring,
the gap to perfect foresight is 93–94 GiB. A practical policy will
recover only a fraction of that headroom.

## Native experiment

Each process loads one model, qualifies the two isolated histories,
then runs AB and BA with last-prompt scoring, combined scoring and
last-prompt scoring again. Both policies protect future layers during
prefill and use the same pinned staging buffers. Cache contents evolve
across runs, so controls bracket the candidate. One observation per
order and policy is exploratory. The two controls measure drift.
The prompt inputs and archived logit hashes are those of the pinned
generation study. A and B here identify independent requests.

Each panel checks all 512 token IDs and logit hashes for every lane.
The decode rate covers 1,022 useful tokens in 511 paired calls, excluding
prefill, first predictions and validation. Each lane receives half the
aggregate rate. Total time adds the two serial prompt calls. Uploads
count expert payload. Per-token latency is measured between calls to
the native execution clock around each paired advance.

### 8,192 tokens per request

| Order | Policy | Decode GiB | Aggregate tok/s | Step p99 ms | Prompt + decode s |
|---|---|---:|---:|---:|---:|
| AB | Control | 800.51 | 32.57 | 102.82 | 43.32 |
| AB | Combined | 750.88 | 33.70 | 90.27 | 41.98 |
| AB | Return | 800.57 | 29.47 | 126.88 | 46.72 |
| BA | Control | 793.08 | 32.76 | 91.25 | 42.96 |
| BA | Combined | 751.20 | 32.13 | 106.58 | 43.33 |
| BA | Return | 793.08 | 31.68 | 95.33 | 44.64 |

The isolated requests uploaded 62.95 and 250.89 GiB. Against the mean
controls, combined retention cut paired decode traffic by 6.20% in AB
and 5.28% in BA. Throughput changed by +8.64% and −0.27%. AB controls
themselves varied by 9.5% and BA p99 worsened by 14.25% under combined
scoring. Traffic savings alone do not justify enabling this by default.

### 21,800 tokens per request

| Order | Policy | Decode GiB | Aggregate tok/s | Step p99 ms | Prompt + decode s |
|---|---|---:|---:|---:|---:|
| AB | Control | 605.79 | 34.46 | 83.75 | 48.24 |
| AB | Combined | 675.32 | 33.04 | 81.40 | 49.47 |
| AB | Return | 605.35 | 34.19 | 83.84 | 48.53 |
| BA | Control | 646.42 | 33.66 | 82.76 | 48.95 |
| BA | Combined | 677.51 | 33.21 | 80.97 | 49.33 |
| BA | Return | 646.42 | 33.90 | 82.75 | 48.63 |

The isolated requests uploaded 129.88 and 85.81 GiB. Against the mean
controls, combined retention increased paired decode traffic by 11.52%
and 4.81%, reducing rates by 3.75% and 1.69%. Keep the original policy.
The two lengths differ in prompt content and cache allocation. They
cannot establish that length alone caused the reversal. A useful next
test would measure how often adding scores hits the cap of 28 and
whether rankings still predict reuse late in generation.

## Keeping the active request moving

The blocking drill cancels one lane, refills it, rejects the stale
ticket and times the pause until the survivor advances. The separate
mixed drill admits an incoming prompt while its peer is active. The
owner advances the peer once at each of 47 prompt layer boundaries.
It suspends scan protection for each borrowed decode and restores it
before returning to prefill. Both histories then take two paired steps.
The peer's 48 intervals include the final transition to paired decode.
The first letter identifies the incoming prompt. All runs in this
section use last-prompt scoring.

| Prompt | Blocking pause | Mixed order | Incoming prompt | Peer gap p50 / p95 / max |
|---|---:|---|---:|---:|
| 8,192 | 5.69 s | AB | 8.16 s | 159 / 255 / 292 ms |
| 8,192 | — | BA | 8.58 s | 165 / 274 / 288 ms |
| 21,800 | 9.34 s | AB | 12.72 s | 233 / 441 / 621 ms |
| 21,800 | — | BA | 12.62 s | 239 / 417 / 596 ms |

The blocking trial runs only in AB, with cancellation and a different
peer position. The mixed trial starts with one active history. The
comparison illustrates the trade-off between responsiveness and prompt
latency. There is no guaranteed maximum gap. Keep layer-boundary
interleaving available for experiments and measure a matched refill
with identical cancellation and peer position before changing defaults.

## Evidence and reproduction

Native sources at `50814d8e073445362cc20b3df572ea2502b9e39f` on
core-1 with the two RTX PRO 6000 Max-Q GPUs and CUDA 13.5. The final
report reader was reapplied to both raw results after adding percentage
summaries. The native code and requests were unchanged. Across two
lengths, two isolated and twelve paired lane histories per length passed
14,336 output checks, plus the refill and mixed checks. Sampled device
peaks were 94,000 and 95,296 MiB. Both devices returned to idle.
No inference services changed.

The lab directory is `$ROOT/p4-interference` under the campaign in
[pinned generation](pinned-generation.md#reproduction). It contains
`session.log`, `native.csv`, `resident/SHA256SUMS`, `floor.log`, and the
two mode directories with `requests`, `results` and `final`. These files
are local to core-1. From a separate checkout with the same exclusive
reservation, environment and 8K input variables, run the following.

```bash
set -euo pipefail
p=test/small_persistent
python3 -B "$p/test_interference.py"
python3 -B "$p/replay.py" "$ROOT/p4-retain/picks.bin" "$ROOT/p4-retain/keep.log"
python3 -B "$p/interference.py" "$ROOT/p4-retain/picks.bin"
bash "$p/build.sh" resident pair
bash "$p/build.sh" resident wide
bash "$p/qualify-pair.sh" resident interference interference --pinned
export HELD="$ROOT/p4-parity-return/wide/long21800/generation.json"
export CODE="$ROOT/dec18WidthCritical/Long-plain/long21800/generation.json"
bash "$p/qualify-pair.sh" resident wide-interference wide-interference --pinned
```

| Artifact | SHA-256 |
|---|---|
| 128-step capture | `3934572bcb90d64d3d20b3c6326284caa843811d9c7ddfccdfccc2294df98cf9` |
| 8K binary | `00cfb7bf5878ea6b2650c34540f80118e71b012118c8526dbacd6e0071f06dd3` |
| Wide binary | `4d71a5c09219223bf5c08135158c9ad1167e77ec60c3f8dc3b0a09331c347c1c` |
| 8K results | `9f58b57a458dc312c51424a3286e1e4974a8367a36c09e8050475f0214bdbec3` |
| Wide results | `9858d2dd5673993897ac5d0656ca37f67d9fb5d0e44c28d77d30d5c6edf503c5` |

The previous eight-panel replay still matched native byte totals.
Ten archived summaries parsed successfully and the final reader rejected
13 corruptions per length (`negative.py` in the lab). Local check,
admission, install, install-contract, audit, lint, Ruff and ShellCheck
passed. No new sanitizer, hosted CI or HTTP qualification is claimed.

See [expert score saturation and aging](expert-scores.md) for the full-route replay and repeated two-GPU experiments.
