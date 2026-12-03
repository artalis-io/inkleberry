# B=2 grouped projections — 3 December 2026

Controller launch coalescing passes exact-token qualification. Existing B=2 dense
MMA operators do **not** pass that gate. Dense grouping remains an internal
experiment: no provider/HTTP batching, new numerical profile, kernel changes or
relaxed goldens have been introduced.

## Implementation boundary

The singleton driver retains its original phase wrappers and ordered launches.
Input normalization/controller work and MLP normalization/controller work now have
separate private helpers, so the native B=2 client can coalesce controllers without
changing the singleton sequence. The frozen v0.1.0 oracle still matches all 128
launch/argument traces.

The test client places each activation's two private rows next to each other in
one checked arena, with redzones between fields. Each row remains exclusive to
one sequence; KV, recurrent rings, position and history remain in separate lane
allocations. Physical rows and execution order are both permuted during trials.
Stateless grouped projections bind physical row zero and never receive another
lane's history. A finished/masked lane is cleared and retained until cohort close.
No per-token history copying or per-projection gather/scatter is required.

This compact row layout is experimental, not a change to the production allocator.
The reference retains individual B=1 projections. In contiguous-layout trials,
**both controls and candidates use the same grouped LM head**; candidate gains
therefore exclude the earlier head-only improvement.

Controller coalescing uses the existing `grid(B, n_streams)` implementation with
one independent CTA per row. It reduces launches; it does not demonstrate shared
controller matrix-weight reads. QKV/output projections use the existing B=2 MMA
kernels only in explicit experimental modes. No CUDA body was edited.

## Executed GPU experiments

One otherwise-idle RTX PRO 6000 Blackwell Max-Q GPU on `core-1`, CUDA 13.5.37,
driver 620.70.10, architecture 120a. GPU 1, services and power/clock settings were
untouched. Model-backed tests use the same pinned Inkling checkpoint and
configuration as the preceding [phase qualification](batch2-forward-phases-2026-12-03.md).

| Mode | Exact-token result |
| --- | --- |
| Row-contiguous reference | 105 pair executions and three restored singleton replays passed |
| Controllers only | 105 pair executions and three restored singleton replays passed |
| QKV only | First difference: arithmetic lane, output index 11; 11 → 149880 |
| Output projection only | First difference: JSON lane, output index 74; 174520 → 200010 |
| Output + controllers | Same JSON difference at index 74 |
| QKV + output / all operators | Not qualified after the QKV gate failed |

Each completed campaign has three workload pairs, one warmup and ten measured
control/candidate/control blocks per pair, plus two masked-lane probes. Contexts
range up to 8,844 actual prompt tokens; 32K is reserved history capacity, not a
completed 32K inference qualification. Masking is an internal retirement probe,
not public cancellation/serving qualification. Redzones are checked outside the
measured decode window. A numerical failure aborts immediately; a shortened peer
from that abort is not an independent arithmetic failure.

### Controller performance

Final guarded campaign, ten measured paired blocks per workload after warmup.
Gains use the faster adjacent control, with the grouped head held constant.

| Workload pair | Aggregate decode tok/s (median; min–max) | Decode gain (median; min–max) | Wall-time gain (median) |
| --- | ---: | ---: | ---: |
| Arithmetic / prose | 256.25; 255.96–256.39 | 3.96%; 3.88–3.99% | 3.60% |
| C / JSON | 271.10; 270.86–271.22 | 8.36%; 8.26–8.38% | 7.71% |
| Extraction / retrieval | 257.07; 256.90–257.30 | 7.87%; 7.77–7.96% | 3.52% |

These are eager internal B=2 rates, not HTTP throughput or gains against singleton
CUDA graphs. The combined meaningful grouped path still needs its promotion gate;
there is no per-operator 10% requirement. Controller coalescing alone does not
establish that dense grouping is complete.

### Identical-prefix diagnosis

Diagnostics replay the original singleton prefill and continuation, verify every
preceding output token, and capture the decision at the first mismatch. They do
not substitute a different long-prefill path. Running each captured normalized
vector through B=1 and B=2 LM heads preserves its respective decision. The change
therefore originates upstream of the head.

| Probe | Baseline top-two margin | Candidate top-two margin | Same-input projection max absolute difference |
| --- | ---: | ---: | ---: |
| QKV | 0.0045757 | 0.0069389, opposite winner | QRGS 0.0028534; K 0.0016904; V 0.0012417 |
| Output | 0.0322914 | 0.0092564, opposite winner | 0.00016318 |

Projection comparisons use identical resident half inputs and weights through
B=1 and B=2 operators at the first visit. Those probes demonstrate different
arithmetic, not a tolerance policy. Small margins do not establish semantic
acceptability, nor prove all downstream differences harmless. Exact greedy
agreement remains the admission gate. Raw norms, full logits and prefix IDs stay
in external evidence, not the source package.

### Harness correction

An exploratory build failed due to a conflicting test-only enum name. An unchecked
shell sequence then invoked a previous binary. Those receipts are excluded, retained
and explicitly distinguished from the subsequent `*-fixed` results. A checked build
and requested/actual-mode validation now precede qualification in
`tools/run_batch2.py`; regressions prove a failed build cannot launch inference,
wrong modes are rejected and existing evidence is preserved. Two later runner
invocations used the evidence directory instead of its `source/` checkout; both
refused at build time and launched no inference. Neither is counted as a run.

## Singleton and host regression evidence

Native engine and provider each match **28/28** profile/workload golden groups,
with five measured repetitions per group. The identical observer linked against
released v0.1.0 and candidate libraries passed control/candidate/control/candidate/
control: ten candidate and fifteen control observations per workload. Worst
checked changes were +0.23% median TTFT, −0.10% median decode rate and +0.11% p95
inter-token latency. Short natural completions retain the established TTFT-only
performance qualification; their token correctness is still checked.

`make -j4 check install-check install-contract-check`, lint, the 128-trace oracle,
seven receipt regressions, three runner regressions, reference-free checks,
source packaging and CUDA-enabled amalgamation compilation passed. Model and
tokenizer SHA-256 were rechecked after the campaign and match the earlier receipt.
Both GPUs returned to their initial idle memory observations (2 MiB / 26 MiB).

Optional macOS full sanitizer qualification did **not** pass: formal admission
and retirement exports exceeded their 180-second limits. Remaining optional work
was stopped. Apple Clang also lacked its libFuzzer runtime; a retry with installed
LLVM 18 did not complete and was stopped. The optional combined release-check
invocation is not counted as passed. These checks do not qualify this change;
Linux CI remains required. No test timeout or sanitizer policy was changed.

The optimization methodology follows the reviewed inference-optimisation-skill
revision `fda968e7fc1996aa23c67139c755fe541c9d4be0`: hypotheses before experiments,
explicit controls, pinned identities, paired repetitions and retained failures.

## Reproduction

Build and execute one campaign on an explicitly reserved idle RTX GPU; output
must be a new directory. No download or service manipulation is performed:

```sh
python3 tools/run_batch2.py "$MODEL" \
  --gpu "$INKLEBERRY_TEST_GPU_UUID" \
  --mode grouped-controllers --out "$EVIDENCE/controller"
```

Modes `cohort-reference`, `grouped-qkv`, `grouped-dense`, `grouped-all`,
`grouped-output` and `grouped-output-controllers` select the other experiments.
A nonzero numerical gate remains a failure, even when diagnostic files exist.
For first-divergence capture, use the native client's `--diagnose-qkv` or
`--diagnose-output` with `INKLEBERRY_TEST_BATCH2_OUT` set to an existing empty
external directory, under the same exclusive GPU reservation. Diagnostics write
new files exclusively and are not performance measurements.

## Next decision

Retain controller coalescing as useful internal progress. Dense grouping needs
one explicit numerical contract before proceeding: investigate bit-exact grouped
projection kernels, or separately review and qualify a batched numerical profile
with semantic and held-out acceptance. No such waiver is assumed. Wider cohorts,
expert grouping, graphs, concurrent prefill and serving remain deferred.

[Machine-readable evidence](batch2-grouped-projections-2026-12-03.json).

## MSVC portability follow-up

MSVC rejected a constant macro condition (C4127). A checked stride helper
removes that compiler warning without changing the layout contract. The rebuilt
RTX binary passed a fresh 105-pair/three-replay controller campaign; the original
and follow-up source/binary identities are retained separately in the JSON receipt.
