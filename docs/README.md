# Documentation index

Start with [release readiness](release-readiness.md) for what has actually been
qualified, and [project structure](project-structure.md) for ownership and code paths.
The root [README](../README.md) remains the product/build entry point.

| Task | Maintained guide |
| --- | --- |
| Build, platform and install | [Build](build.md), [library integration](library-integration.md), [Windows design](design/windows-portability.md), [experimental Ampere](experimental-ampere.md) |
| Embed or use the provider | [Embedding](embedding.md), [inference ABI](inference-abi.md), [storage](storage.md), [conversation streaming](conversation-streaming.md) |
| Review native batching | [Private histories and grouped LM head](validation/batch2-feasibility-2026-12-03.md), [full decode profile and expert overlap](validation/batch2-decode-profile-2026-12-03.md), [shared phases and private activations](validation/batch2-forward-phases-2026-12-03.md), [grouped projection qualification](validation/batch2-grouped-projections-2026-12-03.md), [dense numerical reference](validation/batch2-dense-reference-2026-12-03.md), [monitored combined-MMA throughput](validation/mma-throughput-resident-2026-12-03.md), [task quality and request latency](validation/mma-task-quality-2026-12-03.md), [fixed-cohort scaling and latency](validation/mma-scaling-2026-12-03.md), [long-output isolation and tasks](validation/mma-long-output-2026-12-03.md), [B=4 MoE occupancy and cost](validation/moe-profile-2026-12-03.md), [existing-kernel expert grouping](validation/grouped-moe-2026-12-03.md), [fixed-cohort CUDA graphs](validation/cohort-graphs-2026-12-03.md), [speculative verification frontier (pending native qualification)](design/batched-speculative-decode.md) |
| Review the next inference milestone | [Bounded batched-decode design and kernel audit](design/batched-decode.md), [numerical execution profiles](design/numerical-execution-profiles.md), [bounded prefill design](design/chunked-prefill-fairness.md), [prefill stall/cursor evidence](validation/prefill-fairness-2026-12-06.md), [bounded provider API](provider-batching.md#bounded-prompt-admission-optional-id7), [provider slice qualification](validation/provider-prefill-2026-12-06.md), [HTTP slice qualification](validation/http-prefill-2026-12-06.md), [mixed HTTP soak](cohort-soak.md), [native rehearsal and endurance status](validation/cohort-soak-2026-12-06.md) |
| Review the CPU reference backend | [Scalar C, AVX2 and NEON design](design/cpu-reference-backend.md) |
| Operate the isolated Small pilot | [Runbook](performance/small-decode/small-pilot.md) · [Qualification](performance/small-decode/provider-gateway.md) · [Herding Sparks handover](performance/small-decode/hs-integration-handover.md) |
| Compare Small vision features | [Small vision from S-V0 CPU reference through S-V6 expert retention](design/small-vision-contract.md), [S-V7 retention experiment](design/small-vision-retention.md) |
| Evaluate Inkling 2 Small on core-1 | [Checkpoint feasibility and qualification design](design/inkling2-small.md) · [CUDA optimization roadmap](design/inkling2-small-optimization.md) |
| Delegate bounded tasks from a coding harness | [Ask Inkleberry design](design/ask-inkleberry.md) |
| Investigate Mistral 5 Nano | [Pinned checkpoint inventory and implementation plan](design/mistral-nano.md) |
| Understand architecture | [C16 assessment](audits/2026-12-23-architecture.md), [Project map](project-structure.md), [consistency design](design/architecture-and-numerical-consistency.md), [engineering guide](../AGENTS.md) |
| Serve requests | [Serving contract](serving-contract.md), [Anthropic Messages](anthropic-messages.md), [lifecycle](serving-lifecycle.md), [transport](serving-transport.md), [tools](long-context-tools.md), [context](serving-context.md), [prefix reuse](http-prefix-cache.md), [throughput cohorts](fixed-cohort-serving.md), [HTTP lane refill](design/http-lane-refill.md), [client/gateway integration](design/client-gateway-integration.md), [public HTTP examples](../examples/http/), [MTP1 promotion design](design/batched-speculative-serving.md), [native MTP1 qualification](validation/mtp-executor-2026-12-08.md), [provider MTP1 qualification](validation/mtp-provider-2026-12-08.md), [MTP1 HTTP qualification and retained JSON failure](validation/mtp-serving-2026-12-08.md), [fixed-cohort MTP1 eight-hour pass](validation/mtp-fixed-soak-2026-12-08.md) |
| Qualify a release candidate | [Mini candidate checklist](mini-release-checklist.md) · [v0.5.0 release notes](release-notes-v050.md) · [v0.4.1 release notes](release-notes-v041.md) · [v0.4.0 release notes](release-notes-v040.md) · [v0.3.0 release notes](release-notes-v030.md) · [Changelog](../CHANGELOG.md) · [v0.2.0 notes](release-notes-mini.md) · [Corrected batching endurance](validation/cohort-endurance-2026-12-07.md) · [Reproduction and acceptance](release-candidates.md) · [RTX single-stream candidate](validation/rtx-release-candidate-2026-12-02.md) |
| Package and operate | [Operator quick guide](serving-operations.md), [Releases](releases.md), [runtime package](runtime-package.md), [serving package](serving-package.md), [metrics/qualification](serving-qualification.md), [eight-hour endurance and recovery](serving-endurance.md) |
| Qualify native execution | [Semantic acceptance](semantic-acceptance.md), [worker lifetime](worker-lifetime-qualification.md), [prefill cancellation](prefill-cancellation.md) |
| Qualify serving and clients | [Mixed HTTP](mixed-http-qualification.md), [frozen-task HTTP](heldout-http-qualification.md), [Pi](pi-qualification.md), [Pi reliability](pi-reliability.md) |
| Measure performance | [Profile benchmarks](serving-profile-benchmarks.md), [synchronized phases](phase-benchmarks.md), [precision trade-off](precision-tradeoff.md) |
| Vision input | [Design](design/vision-input.md), [V0 CPU/reference evidence](validation/vision-v0-2026-12-09.md), [decoder handoff qualification](vision-handoff.md), [V1 model contract](vision-model.md), [native patch stage](vision-patch.md), [candidate composed contract](vision-composed-contract.md), [complete FP32 encoder](vision-encoder.md), [native decoder integration](vision-native-handoff.md), [typed provider images](provider-vision.md) |
| Investigate numerics | [HF phase reference](phase-hf-reference.md), [precision controls](precision-controls.md), [head replay](head-cross-replay.md), [layer traces](layer-traces.md), [projection reference](projection-reference.md), [selective held-out/client qualification](selective-heldout.md), [quantization diagnosis](quantization-diagnosis.md), [targeted intervention](projection-intervention.md) |
| Review protocol proofs | [Formal verification coverage](formal-verification.md) · [Diagnostics logger](formal-logger.md) |
| Run audits | [Audit index](audits/README.md), [maturity comparison](audits/maturity-comparison.md) |

Current contracts and reproduction guides live directly under `docs/`. Proposed
architecture lives in `docs/design/`; it is not proof of implementation. Dated
receipts live in `docs/validation/`; a historical pass applies to its recorded
configuration. [Readiness](release-readiness.md) reconciles later findings without
rewriting earlier measurements. Audits have their own scope under `docs/audits/`.

The optional repository-only `eval/` stack owns independent task cohorts and its
own evidence, separate from runtime and ordinary host CI. See its
[README](https://github.com/artalis-io/inkleberry/blob/main/eval/README.md).
Bulk responses, weights, credentials and machine-local outputs stay outside Git.

[Formal cancellation/seal verification](formal-cancellation.md) covers the first
public inference lifecycle with TLC, Lean and real-ABI regressions.

[Serving retirement and slot-reuse verification](formal-retirement.md) covers the
second lifecycle independently, with cleanup-failure and stale-ID regressions.

[Notification acknowledgement verification](formal-notification.md) covers the
third lifecycle: acquire-clear, coalesced wake hints and durable-work rechecking.

[HTTP flow verification](formal-http-flow.md) covers the fourth lifecycle: blocked
writes, partial-error aborts, multi-client progress and cleanup-gated disconnects.

[Shutdown ownership verification](formal-shutdown.md) covers the fifth lifecycle:
async stop, admission freeze, deadline retention, worker join and teardown guards.

[Provider startup verification](formal-startup.md) covers the sixth lifecycle:
partial startup, publication, stop observation and fail-closed module ownership.

[Admission and worker-handoff verification](formal-admission.md) covers the seventh
lifecycle: queue cancellation/expiry, FIFO reuse, capacity and worker dispatch.

[Prefix-cache verification](formal-prefix.md) covers the eighth lifecycle: scope
isolation, cancellation/error invalidation and failed-reset fencing.

[Provider handle ownership](formal-handles.md) verifies the ninth lifecycle:
parent charges, publication, preparation failures and retained close retries.

[Preparation and publication](formal-preparation.md) verifies the tenth lifecycle:
owned materialization, provider handoff and cleanup-gated retirement.

[SPSC output ring](formal-ring.md) verifies payload publication, reclamation, capacity, counter exhaustion and quiescent reuse.

[Allocator budgets](formal-budget.md) verifies header-inclusive CAS reservation, failed allocation rollback, nested charges and deallocation ordering.

[Streaming lifecycle](formal-stream.md) verifies finish/reset, callback reentry, sticky errors and selected Unicode/stop partitions.

[Artifact extents](formal-extents.md) verifies checked arithmetic, parser admission, bounded spans and failure cleanup.

[Tool framing](formal-tools.md) verifies adapter guards, finalization, fragments and conversation-safe call IDs.

[Deadline settlement](formal-deadlines.md) verifies deadline/completion arbitration, retained cleanup and clock bounds.
[Transport cutoff ordering](deadline-timer-ordering.md) explains conservative timer rounding, clock ordering and the equal-budget HTTP regression.

[Verification closeout](formal-closeout.md) maps all sixteen scopes, shared assumptions, maintenance findings and measured CI headroom.

[Verification maintenance](formal-maintenance.md) records the three closeout fixes and their regression checks.

[Optional provider batching](provider-batching.md) documents M2 ownership,
explicit arithmetic, cancellation and safe retirement.

[Fixed-cohort HTTP serving](fixed-cohort-serving.md) documents M3 policy,
retirement and qualification gates.

[Incremental provider lifecycle](provider-incremental-lifecycle.md) documents the
additive M4.2 begin/step/retire table, independent member ownership and close/abort
behavior. HTTP integration and dynamic admission remain separate.

Continuous batching: [lifecycle coverage and remaining limits](formal-continuous-lifecycle.md).

[Client/gateway qualification](validation/client-gateway-2026-12-08.md) records real Mini prompt-count parity, concurrent count/stream checks and the pinned Pi smoke run; gateway authentication compatibility remains an explicit deployment decision.

- [Colocated HS gateway-managed serving](gateway-managed-serving.md): explicit loopback trust boundary and isolated qualification.

- [Vision input design](design/vision-input.md) and [pinned discovery sources](design/vision-reference.json): image/encoder/ABI/HTTP boundaries; V0 and decoder controls are implemented, V1 starts with the private model contract.

- [Private first vision block](vision-block.md): ownership, arithmetic and qualification boundary.

- [Vision block CUDA safety and scale](vision-block-scale.md): larger-geometry evidence and measured boundaries.

- [Complete private vision encoder](vision-encoder.md): implementation, safety evidence and failed composed numerical gate.

- [Inline PNG/JPEG serving](serving-vision.md): explicit image profile, bounds and tests.
