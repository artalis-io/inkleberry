# B=2 full decode profile — 3 December 2026

The next implementation target is **grouped dense projections**, including their
controller inputs, followed by expert grouping. Full-path profiling supports that
order; it does not support spending the next milestone on further LM-head tuning.
The 10% promotion criterion applies to the combined meaningful grouped execution
path, not to an individually useful operator or merging experimental test tooling.

## Executed measurements

Nsight Systems 2026.5.2 on the same otherwise-idle RTX PRO 6000 GPU 0 as the
[feasibility experiment](batch2-feasibility-2026-12-03.md). CUDA 13.5.37, driver
620.70.10, SM120a, one loaded NVFP4 model, FP8 global/BF16 local KV, eager AR.
The profiler variants are qualification-only builds; no production sources,
interfaces, CUDA bodies, precision defaults, graphs or singleton driver changed.

For each of three real prompt pairs, run a warmup, prefill both lanes, skip 16
decode steps, then capture eight iterations across **all 48 visits**. Complete the
requests after capture and check every generated token against independent
singleton baselines. Both serial and head-grouped profiling processes passed all
six pair checks each. The separate routing diagnostic also passed six pair checks.
Natural EOS remained enabled. Both lanes stayed active throughout the captured
window. Longest actual prompt: 8,844 tokens; reserved capacity: 32K per lane.

Six bounded Nsight traces contain 9,504 serial or 9,488 head-grouped kernel events
each. The difference is the expected reduction from two LM heads to one per step;
the other model operations remain serial. Instrumented rates are not benchmark
results and do not replace the earlier control/candidate/control measurements.

### Serial reference: share of summed kernel durations

| Kernel family | Arithmetic/prose | C/JSON | Editing/retrieval |
| --- | ---: | ---: | ---: |
| MoE up | 17.19% | 17.07% | 16.53% |
| MoE down | 10.36% | 10.34% | 9.90% |
| Controllers | 12.92% | 12.78% | 12.37% |
| Q/K/V/RG projections | 10.31% | 10.23% | 9.85% |
| Other dense projections | 5.18% | 5.13% | 5.74% |
| Attention | 11.64% | 12.43% | 13.76% |
| Stateful post/norm | 14.19% | 14.04% | 13.27% |
| KV/sconv | 5.97% | 5.89% | 5.58% |
| LM head | 4.61% | 4.56% | 4.32% |
| Other | 7.61% | 7.54% | 8.68% |

**PDL overlaps kernel lifetimes.** Summed kernel durations exceed their union by
roughly 23% of that sum. The analyzer computes both union and sum explicitly;
these shares rank candidates, not exclusive execution costs. Do not insert them
directly into an Amdahl prediction, infer bandwidth saturation or sum CPU API time
with GPU time. Hardware DRAM/SM counters were not collected. The installed Nsight
Compute is version 2022.4.1, predating Blackwell; no tooling or driver upgrade was
performed.

### Expert-routing overlap

Route IDs were copied using the existing numerical trace hook in a **separate**
executable. Per-visit synchronization perturbs timing, so this diagnostic is never
linked into the timing variant. Each panel contains 384 paired visits: eight
steps × 48 visits, each selecting eight distinct experts per lane from 128.

| Pair | Mean experts shared between lanes | Selection redundancy |
| --- | ---: | ---: |
| Arithmetic/prose | 2.15 of 8 | 13.43% |
| C/JSON | 1.84 of 8 | 11.52% |
| Editing/retrieval | 1.80 of 8 | 11.25% |

Redundancy is intersection / 16 independent selections; union is 16 minus the
intersection. This is potential selection reuse, **not measured DRAM savings**.
Dense weights are shared independently of routing; MoE reuse depends on actual
expert matches, kernel tiling and existing cache behavior. Merely launching the
current per-token expert grids at B=2 does not establish explicit expert grouping.
The existing prefill route/sort and grouped-expert paths are reuse candidates,
not automatically numerically equivalent decode implementations.

The initial first-eight-step sample showed substantially more overlap, 22–27%
selection redundancy. It included the common generated preamble and was retained
separately rather than used as the steady-window estimate. This contrast is why
future qualification must include multiple output positions and heterogeneous
prompts, not only the first generated tokens.

An initial routing diagnostic armed its reader before prefill and rejected temporal
prefill rows. The collection guard was corrected to start only at the actual
capture window. That failed diagnostic and its stderr remain in external evidence;
the reported corrected process exited zero. No runtime numerical failure was
concealed. GPU 0 returned idle; GPU 1 and unrelated services were untouched.

## Next implementation contract

1. Establish a narrow shared implementation of the existing visit phases. Keep
   the legacy entry's call order, kernel family and default dispatch unchanged;
   avoid copying the model driver or introducing a general execution framework.
2. Inventory **intra-forward continuation state**, not just history. Once lanes
   pause at a grouped projection, hidden/partial/prelude/blocks/saved/prior and
   residual values that survive the pause need private storage. The feasibility
   client's shared scratch is safe only while a complete lane forward is serial.
   Budget this small per-lane activation state explicitly alongside private KV.
3. First group the proven row-independent dense work, with explicit row/scale
   layouts and controller-path versus user dimensions. Then add MoE expert
   grouping based on measured overlap. Preserve each lane's positions, rings,
   attention boundaries and commit state; no per-token full-history transfers.
4. Check operation traces and exact greedy outputs before performance claims.
   Compare teacher-forced logits on mismatches; no golden refresh, tolerance
   widening or precision changes. Re-run matched singleton and combined-path
   performance gates, then consider cohort graphs. No ABI/serving promotion yet.

This PR establishes the profiling and target-selection gate. It does not claim
to implement those grouped visit phases, MoE grouping, attention batching or graphs.

## Reproduction

Build optional toolkit-only clients through the existing Make rules:

```sh
make -j8 CUDA_ARCH=120a .build/batch2-profile .build/batch2-route
```

On an exclusively reserved GPU, with `MODEL` pointing to the external checkpoint,
collect both variants sequentially and retain actual process exit codes:

```sh
export CUDA_VISIBLE_DEVICES=0
python3 - "$MODEL" <<'PY'
import fcntl, json, subprocess, sys
lock = open('/tmp/inference-hillclimb.lock', 'w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
commands = []
for mode in ['serial', 'grouped', 'routing']:
    binary = '.build/batch2-route' if mode == 'routing' else '.build/batch2-profile'
    command = [binary, sys.argv[1], '--profile-' + ('grouped' if mode == 'routing' else mode)]
    if mode != 'routing':
        command = ['nsys', 'profile', '--trace=cuda', '--sample=none', '--cpuctxsw=none',
                   '--capture-range=cudaProfilerApi', '--capture-range-end=repeat:3',
                   '--stats=false', '--force-overwrite=false', '--output=' + mode] + command
    with open(mode + '.stdout', 'x') as out, open(mode + '.stderr', 'x') as err:
        result = subprocess.run(command, stdout=out, stderr=err)
    record = {'mode': mode, 'exit_code': result.returncode}
    if mode == 'routing':
        with open('routing-command.json', 'x') as report:
            json.dump(record, report)
    else:
        commands.append(record)
        with open('commands.json', 'w') as report:
            json.dump(commands, report)
    if result.returncode:
        raise SystemExit(result.returncode)
PY
for capture in serial.[123].nsys-rep grouped.[123].nsys-rep; do
    nsys export --type=sqlite --output="${capture%.nsys-rep}.sqlite" "$capture"
done
python3 tools/analyze_batch2_profile.py . > summary.json
```

Do not run the timing and routing variants concurrently or feed instrumented
elapsed times into throughput qualification. The analyzer rejects missing traces,
failed process/token comparisons, incomplete routing steps and inconsistent expert
histograms. Four CPU regressions cover overlap accounting, family mapping, routing
accounting and incomplete evidence. Normal CPU CI also compiles the uninstrumented
client. The toolkit variants were compiled and executed natively on the RTX.

[Machine-readable results and raw evidence hashes](batch2-decode-profile-2026-12-03.json).
