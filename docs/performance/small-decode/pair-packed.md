# Small P4 shared prefill for two waiting requests

## Decision metric

The [earlier handoff experiment](pair-flow.md) moved work earlier but saved
no work. This experiment targets the case where two requests are already
waiting and both slots are free. It measures the first token of each request
from the same start. The serial control returns the first token as soon as
the first forward finishes. The packed trial releases both together.

For a pair of identical expert sets with the same initial misses and no
inter-pass retention, one scan could halve transfer volume. If fraction
*f* of serial time scales with scan count, the corresponding time model
is *T* × (1 − *f*/2). Actual residency and eviction can differ. The
attention rows, convolution rows and two heads still require work. For a
control producing first tokens at *a* and *b*, the packed time must beat
(*a* + *b*) / 2 to improve mean wait, and *a* to improve both waits.
A shorter time to finish both prompts alone cannot establish that.

## Implementation

- Reuse the prepared 8,192-row bank. The first length must be a positive
  multiple of 512 so no attention tile crosses the split. Require at least
  two tokens on the second side. Reject out-of-budget pairs before launch.
- Use one resident forward. Route all rows together and call the existing
  expert staging path once per layer. Its per-device demand table deduplicates
  expert IDs before upload. Preserve the existing expert summation order.
- Select the independent sequence state and local position at each attention
  tile. Split the post-expert convolution at the same boundary. Each half
  writes to its own history on the existing stream.
- Read the first request's terminal row from the transposed device frame
  after the forward. Apply the existing scalar depth mix, normalization,
  head and softcap. The ordinary final-row path supplies the other output.
  Keep both tickets unpublished until both heads succeed. A partial failure
  poisons the owner. Reset the two cursors to their actual independent
  lengths before paired decode.
- The code lives in the experimental native client. No Mini, installed
  provider, numerical profile, CUDA kernel or HTTP policy change.

## Panel

Use the [scan fixtures](pair-scan.md) truncated to the following lengths.
Each row runs in both orders. Output budgets follow the prompt identity.
The final four tokens of the longer generation exercise the scalar path
after the shorter generation retires.

| First input | Second input | Prompt tokens | Output tokens |
|---|---|---:|---:|
| Held 2 | Code 3 | 4,096 + 4,096 | 13 + 17 |
| Held 4 | Code 5 | 2,048 + 3,584 | 13 + 17 |
| Code 2 | Code 6 | 3,584 + 2,048 | 13 + 17 |

First record six isolated oracles. Then run serial, packed, serial in each
order. Keep the same loaded model, scan policy and evolving expert cache
throughout. Retire each history before reuse. No prefix reuse. Include
both output heads in the prefill timer and exclude subsequent decode.
The byte counter covers expert uploads only. Compare full FP32 logit
hashes and greedy IDs at every output against isolated execution of the
same prefix. The original 8K prediction IDs do not apply to shorter inputs.

## Results on core-1

All 540 scheduled predictions and full logit hashes matched their isolated
oracles, including 180 from packed trials. The table averages each pair
of adjacent controls. Times are seconds from simultaneous arrival. The
packed first output time applies to both requests at this precision.

| Left input | Serial first | Serial both | Packed both | Serial GiB | Packed GiB | Mean wait change |
|---|---:|---:|---:|---:|---:|---:|
| Held 2 | 6.12 | 14.02 | 9.73 | 288.70 | 179.50 | −3.31% |
| Code 3 | 7.57 | 13.92 | 9.72 | 282.26 | 179.46 | −9.49% |
| Held 4 | 5.31 | 13.28 | 9.24 | 281.10 | 181.97 | −0.60% |
| Code 5 | 7.52 | 13.39 | 9.20 | 285.30 | 181.59 | −12.04% |
| Code 2 | 7.59 | 14.47 | 8.83 | 314.27 | 171.34 | −19.98% |
| Code 6 | 6.87 | 14.40 | 8.82 | 311.42 | 171.75 | −17.02% |

Across 38,912 input tokens divided by summed pair times, effective prefill
increased from 466.2 to 700.6 tok/s. Total expert upload fell 39.6%.
Mean wait across the twelve callers fell from 10.37 to 9.26 seconds.
The first caller waited longer in every trial. Median per-order changes
were +28.5% for the first caller and −30.9% for both outputs ready.
The median prefill rate change was +44.7% across orders. All 27 resamples
of three fixture pairs kept both orders together and gave medians from
+43.5% to +63.5%. These are repeated prompts with evolving expert
residency and only three independent pairs. Tiny changes in mean wait
are inconclusive. This panel cannot be compared directly to warm 8K
single-prompt measurements.

**Keep the shared pass experimental for throughput.** Preserve serial
admission for latency-sensitive traffic. The next comparison should
include shortest-first serial service, an explicit first-caller delay
budget and staggered arrivals. Two full 8K prompts exceed this shared
bank. No long-prompt refill or slow-reader benefit has been established.

Both RTX PRO 6000 Blackwell Max-Q cards passed the idle checks and
returned to 2 and 26 MiB. Sampled usage reached 93,940 and 95,282 MiB.
No service state changed. The report replay matched byte for byte,
rejected nine malformed variants and reproduced the prior flow report.
Host checks, installation contracts, audit, lint, ShellCheck and Ruff
passed. A separate lab client (guard.c) passed 16 invalid-admission cases
under GCC ASan/UBSan with GPUs hidden. Hosted CI, CUDA sanitizers, Mini
GPU benchmarking, live HTTP and endurance testing were outside this run.

## Reproduce

Signed test revision `e0b0367484acb77b44aae44935677caf8e8c6aff`.
Use the [reserved device configuration](persistent-worker.md) and
[scan inputs](pair-scan.md) on core-1. Use a fresh build directory because
the test frame library now exports an additional endpoint reader.
Both GPU UUIDs must pass the existing idle guard. Use the same exclusive
lock for all qualification clients.

```bash
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident study packed
python3 -B test/small_persistent/pair_report.py study/results packed
make -j6 check small-admission-check install-contract-check
make audit-check lint
```

Raw data under `$campaign/p4-packed` include `study/results`,
`study/summary`, `study/inputs.sha256`, `resident/SHA256SUMS`
and `resources.log`. The latter samples GPU usage at four-second intervals.
The final client rebuilt byte for byte after a whitespace cleanup.

| Artifact | SHA-256 |
|---|---|
| resident/pair | `4d53b6fe43178a5dfe6c5a88376a4f439c95a52cccdc4dc512a833659492f9ec` |
| resident/frame.so | `0cf69f16e30707540a04b0cbc4c3e686c85ab6a39f9e5211a9ed10aac6700354` |
| resident/persistent.so | `b343a9fd907f621236d8a5a4ee5b9923bf4b8afaaa63728c0b9536fe2b2e0cc8` |
| study/requests | `36398bbd250e2dadca2e7635fa0cabca0babb402dfe60064b43fd75a3acf5cb6` |
| study/results | `373ab8350d15ec8ec73981fcbbc10ab734585dbe0141ac907803bfd1e03f4015` |
