# Numerical execution profiles

Approved direction, 3 December 2026. This supersedes cross-profile exact-token
agreement in the initial batching design. It does not promote an implementation:
legacy singleton is qualified; grouped MMA remains experimental.

## Two independent contracts

| Contract | Legacy singleton | Grouped MMA |
| --- | --- | --- |
| Identity | `legacy-singleton-v1` | `grouped-mma-v1` (experimental) |
| Compatibility oracle | Existing frozen tokens and released execution/performance | Independent numerical references, task correctness and sequence isolation |
| Cross-profile tokens | Preserve historical goldens within the legacy profile | Differences from legacy are expected observations, not automatically failures |
| Arithmetic | Existing singleton operators, reduction/rounding and graphs | Explicitly pinned MMA operator families, reduction geometry and precision |
| Initial physical width | Existing singleton execution | Fixed two-row decode, even with one live request |
| Promotion | Existing correctness/performance gates | All numerical, semantic, isolation and performance gates below |

Do not refresh legacy goldens, route a legacy request through MMA, or continue
optimizing grouped execution to reproduce legacy intermediate FP16 rounding.
The [reference investigation](../validation/batch2-dense-reference-2026-12-03.md)
justifies a separate qualification contract, not universal superiority or a
full-model quality claim. Keep the rejected exact-dense experiment as historical
evidence; it is not the next optimization target.

## Profile identity cannot depend on occupancy

A profile is selected explicitly when a session/request is admitted and remains
fixed through prefill, decode, prefix-cache reuse, cancellation recovery and retry.
The identity covers weight/checkpoint and tokenizer hashes, weight/KV formats,
prefill arithmetic/chunking, decode/operator families, LM-head arithmetic,
physical launch width and reduction geometry, device target and kernel build.
Sampling settings belong to request reproducibility, not scheduler policy.

Initial `grouped-mma-v1` uses **physical width two** throughout decode. A lone
request runs with a finite, masked padding row using the same MMA path. A peer
finishing, cancelling or joining must not trigger B=1 fallback. A scheduler may
queue a request or explicitly reject an unsupported configuration; it may not
silently substitute legacy arithmetic. Padding rows never own output, sample,
write another sequence's history or update authoritative state.

Existing sequential prefill can remain part of the experimental profile, provided
its exact arithmetic/chunking and first-token/head policy are pinned and invariant
under occupancy. Calling an entire profile "MMA" does not imply every operator is
MMA. Changing prefill, head, KV precision, graph policy or kernel family requires
requalification and an explicit version/identity change where numerics change.

Widths four/eight are **not admitted** initially. Qualification must compare the
same request alone, at every lane position, with reordered/unrelated peers,
peer cancellation/EOS and masked rows. Same-device deterministic greedy streams
must agree within a profile under those occupancy changes. Teacher-forced operator
and logit comparisons must additionally cover all proposed widths. Until those
checks pass, wider widths require separate explicit experimental identities and
must not be chosen invisibly by the scheduler. Cross-device bit identity is not
implied by a shared product name.

Expose requested and actual profile identities in future provider discovery,
preparation and results; reject mismatches. Scope prefix/KV checkpoints and any
numerically significant cached activations by full profile identity. Job replay,
metrics and benchmark receipts retain it. These are requirements for the future
provider/serving integration, not features of today's singleton API.

## Grouped-MMA promotion gates

1. **Teacher-forced numerical evidence.** Use identical input tokens, positions,
   state and represented weights against an independent higher-precision reference.
   Cover first and later visits, recurrent/history boundaries, short/long prompts,
   prefill/decode transitions, head and logits. Inspect first divergent operators
   and top-token margins. Define error bounds from the representation and operation
   before collecting qualification results. Compare original higher-precision
   weights separately; do not disguise quantization/KV differences as kernel error.
   Existing first-visit projection evidence is necessary but insufficient.
2. **Profile and sequence isolation.** Qualify physical width, lane permutations,
   solo padding, peers of different lengths/content, EOS/cancellation, recovery,
   cache hit/miss and repeated requests. Compare with independent runs of the
   **same MMA profile**, not legacy. Maintain private histories and profile identity.
3. **Independent tasks.** Freeze held-out arithmetic, JSON, compiling/tested code,
   retrieval/copying and coherent-completion cases with adequate output budgets.
   Run both profiles on identical prompts/settings; score by external expected
   answers/tests, not token agreement or an LLM judge alone. Reject runaway
   repetition, truncation masquerading as success and ordinary request errors.
   Preserve per-case outcomes, seeds, repetitions and negative results. Decide
   noninferiority criteria before running; aggregate scores cannot conceal a
   broken mandatory category.
4. **Combined-path benefit.** Measure dense + controller + head together, with
   actual independent requests and matched prompt/output workloads. Require
   >10% aggregate decode improvement on a predeclared representative workload,
   using bracketed controls, warmup/repetition and confidence intervals excluding
   no gain. Report per-request latency, tail occupancy, memory and other workload
   regressions; useful controller-only gains do not satisfy this combined gate.
   Different generated lengths must not manufacture a speedup: use fixed,
   teacher-forced decode work for the arithmetic comparison, and report actual
   generated end-to-end workloads separately. Never suppress EOS to fake quality.
5. **Legacy preservation.** Existing goldens and performance gates still pass;
   default behavior, graphs, cancellation and prefix isolation remain unchanged.

Qualification is conjunctive. Better operator RMS error cannot substitute for
end-to-end quality, lifecycle isolation or measured benefit. A passing receipt
validator is not proof that its underlying experiments ran correctly. Raw receipts
and independently reviewable provenance remain required.

## Implementation order

1. Keep the merged controller milestone; retain PR #82 as measured diagnosis.
2. Add a native, explicit MMA-profile reference runner: pinned physical width two,
   solo padded execution, profile-local baselines and no legacy-token rejection.
   Keep the old exact-token runner for compatibility experiments; do not weaken it.
3. Extend identical-prefix capture to later teacher-forced frontiers and independent
   reference comparisons. Freeze bounds and held-out task budgets before scoring.
4. Run isolation, task and matched combined-throughput campaigns on the reserved
   RTX. Publish a profile-specific qualification report, including failed gates.
5. Only after qualification, design the additive provider/serving selection. No
   occupancy-driven fallback. Future MMA B=1 is a separate numerical/performance
   experiment, not permission to change the legacy default.

The internal `--mma-profile` mode implements the fixed-two-row experiment and
profile-local solo baselines. The [shared-GPU isolation campaign](../validation/grouped-mma-contract-2026-12-03.md#subsequent-shared-gpu-isolation-result)
passes its narrow occupancy/token checks. Independent task/numerical and matched
throughput gates remain pending; the MMA profile is not promoted. No provider/serving
profile is implemented or enabled.
