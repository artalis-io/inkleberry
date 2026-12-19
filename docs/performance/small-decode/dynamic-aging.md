# Small expert scores when the second request changes

Can [score aging](expert-scores.md) still save transfers when a running
request receives a new peer? This test keeps the original dual-GPU
worker, checkpoint, pinning and expert budgets. It exercises only the
experimental native harness. The installed provider, Mini and CUDA
kernels are unchanged.

## Workload and correctness

Nine 8,192-token prompts were held out of the score-policy sweep. Some
have appeared in other tests. H and C are zero-based rows of the archived
Held-plain and Code-plain scalar runs. Each group uses a separate process.

| Group | Survivor | First peer | Replacement |
|---|---|---|---|
| 0 | H1 | C0 | H3 |
| 1 | C4 | H5 | C3 |
| 2 | H6 | C6 | C5 |

Each worker first generates 512 tokens for each request in isolation,
checking every ID and the digest of all logits against the archived
reference. It then executes two schedules for each of three arms in
order, with last-prompt scoring before and after the candidate.

1. Slot 0 survives. Its peer finishes at its 177-token budget. The
   replacement uses the vacated slot and delivers 256 tokens.
2. Slot 1 survives. The two peers exchange roles. Cancel the first
   after 177 of 512 requested tokens. Admit the other for 256 tokens.

Every schedule delivers 945 tokens including those issued before
cancellation. At each replacement, the retired ticket must fail to cancel
the new generation. Every token and logit vector digest must match the
correct isolated step. Slot, peer identity and termination cause change
together, so the two schedules do not isolate the cost of cancellation.

The survivor takes 47 steps while each peer prefills. This leaves 176
paired advances before replacement and 241 after, then 14 solo steps
for the replacement. The candidate uses the mean of the resident
score and incoming prompt seed, and halves scores on paired advance
129 of each membership. Only the interval counter resets on replacement.
Shared residency and score history persist, including past peer effects.
The last prompt alone seeds the controls. Both arms share the same
layer-boundary interleaving and perform the same validation.

## Measurement

Paired rate divides 834 tokens by the timed duration of 417 two-lane
advances. Each active lane receives half that rate. Delivered rate
divides 945 by the full schedule time, including three prompt admissions,
borrowed steps, scalar tail, resets, validation and event logging.
Replacement latency starts at admission to the free slot. The survivor
gap excludes its own first-token wait. Neither includes HTTP transport.

The six observations per arm come from three prompt groups. Each
candidate is compared with the mean of its neighboring controls for
the same group and schedule. Report the median of those six changes.
Resampling keeps both schedules from a process together and enumerates
all 27 ordered draws. The range describes sensitivity to group choice.
There are no independent repeats within a group.

## Results on core-1

All three groups passed. The nine isolated references checked 4,608
positions against archived IDs and logit hashes. The 18 schedules
checked 17,010 additional positions against the isolated executions.
All 18 stale-ticket cancellation attempts were rejected. The independent
reader verified that the two score updates per candidate occurred at
the correct advances across replacement. It rejected 45 corrupted
reports, including missed retirement, incorrect pair age and token reuse.

| Metric | Candidate median [min, max] | Paired median change [resampled range] | Better than both |
|---|---:|---:|---:|
| Aggregate paired tok/s | 34.80 [33.49, 38.40] | +4.59% [+2.87, +5.41] | 6/6 |
| Delivered tok/s | 19.34 [18.76, 20.48] | +5.15% [+3.80, +7.43] | 6/6 |
| Paired p95 ms | 77.25 [71.60, 84.50] | −6.92% [−7.49, −6.22] | 6/6 |
| Paired p99 ms | 87.85 [83.06, 98.31] | −6.41% [−8.69, −4.60] | 5/6 |
| Replacement first token s | 8.20 [7.66, 8.32] | −9.49% [−11.20, −6.65] | 6/6 |
| Survivor maximum gap ms | 311 [291, 343] | −4.27% [−6.07, +1.01] | 4/6 |
| Paired uploads GiB | 455.09 [352.35, 482.61] | −3.45% [−3.99, −1.33] | 5/6 |
| All uploads GiB | 988.94 [827.92, 1,006.87] | −6.12% [−6.82, −3.13] | 6/6 |
| Schedule time s | 48.86 [46.15, 50.37] | −4.98% [−7.14, −3.66] | 6/6 |

Per lane during paired advances the median was 17.40 tok/s. The lower
overall delivered rate includes time spent admitting three 8K prompts.
The two control medians for paired rate were 34.41 and 33.27 tok/s.
Percentage changes compare matched schedules, so they differ from ratios
of those pooled medians. Group 1 with normal completion uploaded 437.88
GiB during paired advances against 433.55 and 433.51 GiB for controls.
Its total uploads still fell to 981.21 GiB from 999.73 and 1,004.28 GiB.

**Keep aging opt-in.** The direction of throughput and replacement
latency is encouraging across these held-out combinations. The longest
survivor gap is less consistent and a replacement still waits about
eight seconds. Test longer queues with multiple consecutive replacements
and rotated arm order before a default change. The installed single-request
provider, HTTP streaming, multi-client fairness and 21.8K dynamic
membership remain outside this test.

See the [four-replacement follow-up](queue-aging.md) for rotated arm
order and longer queues.

## Reproduction

Source revision `d2bc0528f2ba4a52846dc57dbc234c0b44990c01`.
Use the [8K reservation and environment](pinned-generation.md#reproduction)
with the original checkpoint, CUDA 13.5, six OpenMP threads and both
RTX PRO 6000 Max-Q GPUs exclusively reserved. Start in a fresh directory
with the repository built and the 8K HELD and CODE variables exported.

```bash
set -euo pipefail
p=test/small_persistent
bash "$p/build.sh" resident pair
for mode in dynamic-0 dynamic-1 dynamic-2; do
    bash "$p/qualify-pair.sh" resident "$mode" "$mode" --pinned
done
python3 -B "$p/test_dynamic.py" dynamic-{0,1,2}
python3 -B "$p/score_repeats.py" --dynamic resident/pair dynamic-{0,1,2}
```

Local scratch evidence lives in `$ROOT/p4-dynamic` on core-1 under
the same campaign as the pinned study. Each directory includes
`inputs.sha256`, `requests` and `results`. The final analysis reader
adds delivered rate and rechecked the saved outputs in `aggregate.log`.
The original fixed-pair aggregate summaries reproduced byte for byte.
See `native.csv`, `host.log`, `run.sh` and `session.log` for telemetry.
Sampled GPU peaks were 93,940 and 95,282 MiB, minimum available host
RAM was 416 GiB and only the lab client was seen on the GPUs. Both
returned to idle. Service state was unchanged.

| Artifact | SHA-256 |
|---|---|
| resident/pair | `f6a7a8d12ace1cf5fe124ff5582870b0303f1ee169245a8ec957b1f639de1896` |
| dynamic-0/results | `b0b639ac6e52f0b5e3ce67842a96833a1dd7c00ac499500640fd27edbd560223` |
| dynamic-1/results | `ad6ecd25d1aad934902944ab67bc2230d8f7e5dd079dd503b79a70895dc63d51` |
| dynamic-2/results | `17f3f23ae7d6c344e141b2d00e090d3b93aa218f9522f9ed768d11b3e01d274c` |

Local check, Small admission, install, install-contract, audit, lint,
ShellCheck, Ruff and offline unit checks passed. No hosted CI or fresh
sanitizer run is claimed.
