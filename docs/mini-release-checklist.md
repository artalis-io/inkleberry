# Mini release checklist

Use the [v0.6.0 notes](release-notes-v060.md), [qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.6.0/qualification.json)
and [evidence matrix](release-readiness.md) for the published Mini packages.
For a new revision, record fresh hashes and verify both HTTP protocols.
Publishing a release does not install it or authorize deployment.

## Configuration and compatibility

| Contract | Setting |
| --- | --- |
| Default execution | `POLICY=latency`, `PROFILE=ar`; singleton fast path unchanged. |
| AR throughput | Explicit `POLICY=throughput`, greedy `grouped-mma-v1`, B=2. |
| MTP1 throughput | Explicit `POLICY=throughput`, `PROFILE=mtp1`, verified draft weights; fixed B=2 `grouped-mma-mtp1-v1`. |
| Cohort wait | Default 2 ms, explicit 1..100 ms; no wait added to latency policy. |
| Refill | Default off. Both `REFILL=0` and `REFILL=1` are accepted; enabled refill requires AR throughput. |
| Prompt slices | Follow enabled AR refill by default; `PREFILL_SLICES=0` explicitly disables. Not supported for MTP1. |
| Prefix reuse | Default off; requires authenticated scope and explicit host budget. Not supported for MTP1 or anonymous gateway-managed serving. |
| Standalone | Default packaged mode; private key file/LoadCredential required. Loopback listener unchanged. |
| Gateway-managed | Explicit mode plus numeric `BIND_ADDRESS=127.0.0.1`, no backend key; HS owns client policy. Same-namespace processes must be trusted or isolated. |
| Images | Opt in on latency AR. Check [cells and history](serving-vision.md#explicit-deployment-profile) and the pinned image artifacts. |
| ABI | Major 1 retained; optional provider capabilities negotiated, never silently replaced. |

See the [service guide](serving-package.md), [fixed-cohort contract](fixed-cohort-serving.md)
and [gateway trust boundary](gateway-managed-serving.md). Native B=4/B=8 experiments
do not establish HTTP widths. Bounded prefill operations do not guarantee real-time
preemption or concurrent GPU prefill.

## Exact release procedure

1. Reconcile README, changelog, version-generated files, notes and evidence scopes.
   Keep known failures and older receipt revisions unchanged.
2. Require mandatory Linux CI on the release change; preserve Windows host,
   sanitizer, fuzz, formal and installed-consumer checks. Merge before selecting
   the final immutable release revision.
3. Build from that exact clean revision or its checksum-verified source archive.
   Run host/generated/install/contract and extracted source/embedding/runtime checks.
4. Build real Linux CUDA/serving artifacts with the installed pinned toolchain,
   without running model tests on an occupied GPU or stopping existing services.
   Verify extracted manifests, versions, linked libraries, config preflight and
   deterministic repackaging. Never publish CPU-double fixture archives.
5. Publish source, embedding, Linux host and available real CUDA/serving packages
   with an external `SHA256SUMS` and a machine-readable qualification record.
   Record build-only and native-executed results separately. Annotate/tag the exact
   revision, verify uploaded checksums, and preserve previous releases.

Fresh model-backed HS deployment qualification remains in the HS workstream;
it is not silently satisfied by the package/protocol checks. No new native
endurance or current-tag performance result follows from a version bump.

## Endurance and revision reconciliation

| Campaign | Recorded result and immutable scope |
| --- | --- |
| Original mixed-cohort run | Source `6acfff2c70c1a2d53f134019ee7bd11b66d25362`; stopped early on observation drops. [Diagnosis](validation/observation-contention-2026-12-06.md). Failed. |
| Logger-fix rerun | Qualifier `e372f82104a483e669d63be47ef7137bc1ac2758`, runtime `904fe59d0ff48b5db8193875feac5ba5de0f5cba`; 28,878.26 s and zero drops, but 37/340 deadline injections became cancellation. Failed independent grading. |
| Corrected AR campaign | Runtime `bbc84e8b659a8cee31d60fb33ff205cc5737a681`, qualifier `4eb55bfff716bed7c874f14de6a8af52dd7f5199`; 28,880.814 s, 7,146 admitted/retired, all 340 deadlines, zero drops. [Scoped pass](validation/cohort-endurance-2026-12-07.md). |
| Fixed-cohort MTP1 | Runtime base `23eecb546a0ae92c0f834abe8b33be0f53e1e98d`, qualifier `d0450c943480bb86242e01e085c2e0c0ef7f571e`; 28,845.527 s, 11,007 admitted/retired, 579 cancellations, 579 deadlines and zero drops. Independent regrade passed. [Scoped pass](validation/mtp-fixed-soak-2026-12-08.md). Later HTTP fixes and gateway mode are not retroactively included. |

The earlier singleton endurance pass is separate. Raw campaign history is never
rewritten to turn failures into passes. Source manifests, model/binary hashes,
ordered wire/history, lifecycle records and resource samples remain external,
with compact immutable receipts in the repository.

## Review before deployment

- Match the selected optional provider extensions, model hashes, numerical profile,
  context, deadlines and capacity. No blanket device or workload equivalence follows.
- Retain the previous verified archive, trusted digest and compatible external
  configuration/model. Validate the selected package with `--check-config`.
- Do not use the standalone/key-based systemd activation helper unchanged for
  gateway-managed service composition.
- A rollback to a version without a selected extension requires an explicitly
  compatible configuration; never silently change request arithmetic.
- The historical v0.2.0 upgrade/crash/rollback drill is preserved in its
  [qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.2.0/qualification.json).
  Repeat it for the target release. Host reboot and GPU/driver recovery remain open.
- Interrupted streams are failures, not resumable durable jobs. No exactly-once
  tool execution or automatic production rollout is claimed.
