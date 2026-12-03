# Shared forward phases and private lane activations — 3 December 2026

The first two execution milestones are implemented and qualified on RTX:
reusable forward phases and independent per-lane activation state. B=2 can now
advance phase-by-phase across both sequences using one loaded model and executor.
Dense/controller grouping remains the next implementation milestone; this is not
a claim of a completed batched serving engine.

## Implementation

`engine_forward_phases.h` owns the existing operation statements in seven visit
phases: inputs/controllers, QKV/RG, KV/attention, output projection, MLP inputs,
router/experts and post-processing, plus embedding and finalization. The singleton
entry calls these explicitly in the original order. There is no generic execution
interpreter, runtime callback table or duplicated maintained model driver.

The internal `batch` parameter retains its existing **temporal** meaning. The
experimental cohort driver calls each phase with B=1 and a lane's private state;
it does not reinterpret temporal rows as users. Only the previously demonstrated
LM head optionally uses shared B=2 execution.

Each lane owns KV/scales/rings, absolute position, current token, visit-control
state and its existing decode workspace. That conservatively includes all
activations/scratch up to the prefill workspace: hidden, partial, prelude, blocks,
saved/prior, residuals, attention inputs/outputs, controllers, routing, experts,
positions and LM buffers. This avoids guessing which intermediates survive a
phase boundary. Weights, the one executor/stream and prefill workspace remain
shared. No session, allocator, graph or atomic object is cloned.

| Planned private allocation at 32K reserved capacity | Bytes per lane |
| --- | ---: |
| History | 775,421,952 |
| Decode workspace/activations | 17,464,832 (16.66 MiB) |
| Total | 792,886,784 |

This first workspace retains the existing eight-row scratch sizes even though
phase calls use one row. Narrowing it is a later measured optimization. Allocation
uses the existing checked arena geometry and actual expert-group size, with the
experiment's memory cap/headroom checks. A single handoff copies history/workspace
after each real prefill; no full-history or workspace transfers occur per token.
Only pointer bindings, token/position inputs and small final-output packing change
between phases. Inactive lanes stay allocated and are skipped.

CPU-only amalgamations omit GPU phase definitions through a private generator
marker. CUDA-enabled amalgamations retain them. This avoids host CUDA dependencies
and compiler-specific unused-function suppression. Both variants compile; generated
files were regenerated, and a generator regression covers the ownership boundary.

## Executed qualification

Same otherwise-idle RTX PRO 6000 GPU 0, CUDA 13.5.37 and driver 620.70.10 as the
[full-path profile](batch2-decode-profile-2026-12-03.md). GPU 1 and services were
untouched. No CUDA body, public header/ABI, serving interface, sampling policy,
precision default or golden was changed.

| Check | Result |
| --- | --- |
| Frozen v0.1.0 launch/argument oracle | 128 exact traces matched |
| Native engine goldens | 28/28 groups matched, five measured repetitions each |
| Public provider goldens | 28/28 groups matched, five measured repetitions each |
| Phase-interleaved B=2 | 105 pair executions passed |
| Post-cohort singleton replays | Three matched |
| Singleton AR graph performance | Both candidate blocks passed against their bracketing controls |
| CPU suite, layout/sentinel and receipt regressions | Passed |
| CPU and CUDA-enabled amalgamation compilation | Passed |
| Lint and source packaging | Passed |

The launch oracle freezes **our released v0.1.0 C driver**, preserving its license
and checking its SHA-256. Generated stubs compare exact ordered argument bytes,
including controller pointer-array contents, across temporal widths 1/2/4/8,
weight-mode/half branches, MTP/verifying settings and LM on/off. It checks host
success-path dispatch equivalence, not GPU arithmetic or fault recovery. The real
native/provider golden suites supply the independent numerical evidence.

The B=2 reference compares every emitted token with independently generated
singleton outputs. It includes reversed lane execution, different context/output
lengths, natural EOS, logical lane masking and final pointer restoration. It
retains private activations across every phase/visit and runs all phases on one
stream. It does not claim public per-request cancellation or concurrent prefill.

### Singleton performance preservation

An identical, fixed-buffer token-callback observer object was linked against
released v0.1.0 libraries and candidate libraries. Measure in the order
control → candidate → control → candidate → control, with one warmup and five
measured repetitions per case in each block: ten candidate and fifteen control
observations across seven real workloads. Both candidate blocks must pass against
**both** adjacent controls.

- Maximum median TTFT increase: **0.73%**, within the 3% gate.
- Checked median decode-rate changes: within approximately **±0.08%**, within the
  3% regression gate.
- Maximum checked p95 inter-token latency increase: **0.045%**, within the 5% gate.
- All observed output tokens, input/configuration identities and finish reasons
  matched between released and candidate engines.

Arithmetic and retrieval naturally completed in three and eight tokens. Following
the established release-comparison policy, these are correctness/TTFT checks,
not stable decode or tail-latency qualification. The five longer workloads have
at least 50 inter-token intervals per measured block. No EOS suppression or output
padding was used to manufacture samples. These are native callback timings, not
HTTP/network latency or batched throughput claims.

The B=2 reference and singleton observer rebuilt from the final source to exactly
the executed binary hashes. The machine-readable receipt retains the original
qualification binary hashes, raw evidence checksums, source identities, memory
plan and per-case timing/gate details. No golden regeneration or tolerance changes
were used to obtain these results.

## Reproduction

```sh
make -j4 check
make lint CLANG_FORMAT=clang-format-18
make .build/amalgam-gpu.o
make -j8 CUDA_ARCH=120a .build/batch2-native .build/native-benchmark .build/facade-benchmark .build/singleton-observer
# On an exclusively reserved GPU; MODEL is the external Inkling checkpoint.
CUDA_VISIBLE_DEVICES=0 .build/batch2-native "$MODEL" --phase-reference > phase-reference.jsonl
CUDA_VISIBLE_DEVICES=0 .build/native-benchmark "$MODEL" > native-goldens.jsonl
CUDA_VISIBLE_DEVICES=0 .build/facade-benchmark "$MODEL" > facade-goldens.jsonl
python3 tools/model_release.py verify native-goldens.jsonl --golden test/fixtures/inkling-golden-v1.json
python3 tools/model_release.py verify facade-goldens.jsonl --golden test/fixtures/inkling-golden-v1.json
```

The observer uses `--serving ar`. Build its control with the same
`.build/singleton-observer.o` linked to the frozen v0.1.0 GPU/host static libraries,
using the same CUDA libraries and linker flags as the candidate. Keep both engine
identities and retain actual exit codes in five ordered `observer-commands.json`
records (`block`, `candidate`, `exit_code`). Save each block's output as
`observer-0.jsonl` through `observer-4.jsonl`, then run:

```sh
python3 tools/qualify_forward_phases.py EVIDENCE_DIRECTORY > performance.json
```

That validator rejects changed outputs/configurations, missing repetitions,
nonmonotonic/incomplete token timelines, failed processes and performance drift.
Five synthetic regressions cover matching evidence, performance rejection,
missing/changed evidence, timestamp order and short natural responses.

Independent B=4/B=8, grouped dense/controllers, explicit expert grouping, cohort
graphs and serving integration are still unimplemented/unqualified. Continue
with grouped dense operations on this internal foundation, retaining the singleton
and numerical gates; the combined meaningful path must satisfy the promotion gate
before exposing it through the provider or server.

[Machine-readable evidence](batch2-forward-phases-2026-12-03.json).
