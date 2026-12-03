# Native B=2 feasibility — 3 December 2026

The first B=2 experiment passes isolated-history and exact greedy-token checks on
one RTX PRO 6000. Grouping **only the LM head** improves aggregate decode by
1.28–2.24% across the measured panels. This is below the proposed 10% promotion
gate: keep it experimental, with no public ABI or serving integration.

The released runtime, CUDA kernels, goldens, precision defaults and singleton
forward driver are unchanged. This test is intentionally a small M0/M1 plus
first-operator M2 experiment, not completed general grouped decode.

## Implementation and state inventory

`test/batch2_native.c` owns one loaded NVFP4 model, one eager session and one GPU
executor/stream. `test/batch2_state.h` validates the actual arena layout, rejecting
overlap, unexpected gaps, overflow and unsupported profiles before binding lanes.
It does not clone a session, allocator, graph, stream or atomic object.

| State | Ownership / handling |
| --- | --- |
| Model, schedule, immutable weights | Shared; existing binding and visit policy reused. |
| Global FP8 KV and scales | Private for every global visit in each lane. |
| Local BF16 KV | Private for every local visit in each lane. |
| K/V/attention/MLP convolution rings | All four families private for all 48 visits. |
| Absolute position, pending first/next token, output, EOS state | Private host records per lane. |
| Device position/token inputs, forward activations, controller/MoE scratch | Shared scratch, rewritten under the one executor before use. |
| Prelude, saved/prior values, LoopCD diagnostic buffers | Reconstructed by the existing forward's visit order, not retained across tokens; LoopCD remains disabled. |
| Prefill workspace | Existing sequential prefill; no concurrent-prefill claim. |
| Graphs, MTP, sampling, prefix-cache state | Unsupported by this executable; no silent downgrade. |

Each prefill uses the real released generation entry, stops after its first
prediction, then performs one device-to-device history handoff. Decode rebinds
only the history pointers and position; it never copies full histories per token.
Original arena pointers are restored before public singleton replay and destruction.

The control interleaves two B=1 eager forwards with private histories. The candidate
uses the same forwards without their LM heads, packs two final-normalized rows,
and invokes the unchanged B=2 LM-head MMA kernel once. It keeps two head rows even
when one lane finishes; inactive rows are zeroed, ignored and cannot update history.
This shares one substantial projection without copying the model executor or
reinterpreting temporal rows as independent users. Other matrix work remains serial.

## Executed RTX evidence

GPU 0 on `core-1`: RTX PRO 6000 Blackwell Max-Q, 96 GB, SM120a; driver 620.70.10,
CUDA 13.5.37, 300 W power limit. GPU 1 and unrelated services were untouched.
Baseline runtime source: v0.1.0, `2c79ad335af83dd68e7a3fd365bdadfa65e8a531`.
The [machine-readable receipt](batch2-feasibility-2026-12-03.json) records executed
source/archive/binary identities, raw evidence checksums and scope limitations.
Native test sources were byte-checked against the executed archive.

| Prompt pair | Real prompt tokens | Candidate aggregate decode tok/s, median (min–max) | Paired decode gain, median (min–max) | End-to-end gain, median |
| --- | --- | --- | --- | --- |
| Arithmetic / prose | 27 / 24 | 242.41 (242.29–242.50) | 1.28% (1.23–1.33%) | 1.16% |
| C generation / JSON | 31 / 36 | 242.93 (242.57–243.07) | 2.24% (2.17–2.34%) | 2.08% |
| Python editing / retrieval | 47 / 8,844 | 230.06 (229.99–230.20) | 2.03% (1.98–2.05%) | 0.96% |

These rates count actual generated tokens across both lanes during the shared
decode window. They are **not** per-user rates or comparisons with production
singleton graphs/speculation. Gains compare the candidate against the faster of
its two matched serial controls; all ten measured blocks beat both controls.
Each panel has one warmup control → candidate → control block, then ten measured
blocks. No population-level significance or general model-quality claim is made.

- 105 pair executions passed: 99 ordinary/warmup executions and six logical
  lane-mask probes. Every emitted token matched the independently generated
  singleton sequence, including natural EOS and reversed lane execution order.
- Three subsequent public singleton replays matched after restoring arena pointers.
- Six full-vocabulary head probes compared identical normalized inputs. Argmax
  matched in every row, but logits were **not identical**: maximum absolute
  differences ranged from 0.01085 to 0.01173. The existing B=2 MMA arithmetic
  differs from B=1; this is recorded, not hidden by changing tolerances or goldens.
- Head-only CUDA-event measurements gave roughly 2.65–2.68× throughput against
  two B=1 heads. Other serial work and packing limit the whole-model improvement.
  DRAM traffic/roofline counters were not measured; no bandwidth claim is made.
- 32K reserved context capacity: 775,421,952 bytes (739.5 MiB) private history per
  lane; approximately 2 ms total history handoff for both lanes. Actual longest
  prefill was 8,844 tokens, not 32K context qualification.
- Final run: 117.36 seconds; 217 telemetry samples; sampled peak GPU memory
  18,144 MiB and peak process RSS 18,889,804 KiB (including mapped model pages).
  The experiment checks a 64 GiB owned-arena cap and 8 GiB device headroom before
  lane allocation. Sampled peaks are not allocator-high-water guarantees.
- GPU 0 returned to 2 MiB and GPU 1 remained at 26 MiB after cleanup.

An earlier exploratory execution passed native checks, but its telemetry wrapper
failed during finalization because its source archive had not been retained at
the expected path. It is not the reported measurement run. The corrected final
run completed with exit code zero; no product failure was concealed or retried
into a favorable sample.

## Reproduction and regression checks

On an otherwise idle reserved RTX, build with the existing build system:

```sh
make -j8 CUDA_ARCH=120a .build/batch2-native batch2-state-check
# Select a reserved idle GPU; MODEL is the external Inkling checkpoint directory.
export CUDA_VISIBLE_DEVICES=0
python3 - "$MODEL" <<'PY'
import json, subprocess, sys
with open('run.jsonl', 'x') as out, open('run.stderr', 'x') as err:
    result = subprocess.run(['.build/batch2-native', sys.argv[1]], stdout=out, stderr=err)
with open('run-report.json', 'x') as report:
    json.dump({'exit_code': result.returncode}, report)
raise SystemExit(result.returncode)
PY
python3 tools/qualify_batch2.py run.jsonl run-report.json > summary.json
```

The process must complete successfully: zero exit status also covers singleton
replays and cleanup after the last pair record. The summary rejects incomplete
panels, wrong control order/repetitions, failed logits, altered token accounting,
missing lane-mask probes and failed process completion. Capture hardware, model,
source/binary identities and telemetry alongside a performance report; the minimal
commands above alone do not provide full benchmark provenance or GPU reservation.

CPU CI compiles the native client, executes the actual-layout inventory test and
runs five receipt-validator regression tests. Full local `make check`, lint and
source packaging passed. No public batch extension, HTTP batching, real request
cancellation integration, B=4/B=8, graphs, concurrent prefill or full 28-profile
GPU sweep was executed for this experiment. Lane masking tests peer isolation;
it is not a claim that the public cancellation contract is implemented for batches.

## Next gate

Keep M2 internal. Profile and group the next proven row-independent projection
without duplicating visit policy, then repeat exact-token/logit diagnostics and
paired measurements. Investigate near-tie sensitivity before broader numerical
claims. Do not advance to ABI/serving integration until a representative B=2
workload clears the reviewed correctness and meaningful-throughput gates.
