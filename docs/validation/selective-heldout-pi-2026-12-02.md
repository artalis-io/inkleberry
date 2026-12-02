# Selective first-projection BF16: code and Pi qualification

Executed on 2 December 2026 using source
`9afae3bb9f582faad0e10abac3cb46f934f657c2` on the second RTX PRO 6000
Blackwell Max-Q (96 GB, 300 W), GPU UUID
`GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`.
The first GPU continued its separate endurance run. These are quality results,
not isolated throughput measurements. [Machine-readable receipt](selective-heldout-pi-2026-12-02.json).

## Result

| Profile | Code task/context cells | Code responses | Pi smoke | Pi reliability |
| --- | ---: | ---: | --- | ---: |
| Native NVFP4 | 10/12 | 20/24 | Passed | 2/4 |
| NVFP4 replay control | 10/12 | 20/24 | Passed | 2/4 |
| Selective BF16 | 11/12 | 22/24 | Passed | 2/4 |

Selective BF16 fixed the 8K-context rotation task. All profiles still failed the
short-context rotation task. Its generated juggling algorithm starts `k % n`
cycles instead of `gcd(n, k % n)`, producing incorrect permutations. It compiles;
the independent semantic checks reject it. Without a full BF16 reference for this
cohort, this shared failure cannot be attributed exclusively to model quality or
quantization. Five other functions passed both contexts under all profiles.

All profiles passed Pi multi-file repair and feature preservation. All failed
failure recovery (tool loop) and cancellation/resume (task/coverage failure).
Each profile reached one output-budget termination with HTTP 200; that is not an
HTTP transport error. No HTTP errors were recorded in the native observations.
Workers exited cleanly and released their diagnostic device allocations. Pi made
37, 39 and 36 actual requests respectively. Each reliability suite ran once;
these results do not establish agent-workflow repeatability.

This supports further selective-precision investigation, but does not justify a
default change or claim reliable agent recovery. CUDA kernels, goldens, serving
architecture, Keel and production precision defaults remain unchanged.

## Method and controls

[Qualification design and commands](../selective-heldout.md). A diagnostic provider
implements the existing public inference vtable behind the unchanged HTTP server.
Only the first Q/R/G/S projection is replaced. Both replay and BF16 use the same
checked cuBLAS FP16-input GEMM bridge, controlling for the dispatch/reduction change;
BF16 checkpoint values are converted through that bridge. This is not a full BF16
model. Source operand SHA256:
`81ad20afae0d028a9dacb0a6d2bba347b21b4e5c274cf8396bdee65888f612a9`.

The new corpus was frozen before generation (seed 20261202), six C functions at
short and approximately 8192-token real contexts. Independent Python oracles and
trusted C programs calibrated the compiler harness before model evaluation.
Generated C ran in a pinned offline restricted Docker sandbox. Two greedy
responses per cell used JSON and SSE; content and usage matched in every pair.
There are 12 semantic cells, not 24 independent problems. No answers, prompts,
thresholds or sampling parameters were tuned after seeing results. This first-pass
cohort is now regression data. Corpus SHA256:
`56cf8a5b894437821ccacfa502f1de7bcc0bee4d379c78e32db8fdcc5c36eda6`.

Real Pi used the unchanged smoke/reliability fixtures and `preserve` cancellation
policy, Mario packages 0.73.1, OpenAI SDK 6.26.0 and Node v26.14.0 for all three
profiles. The existing sandboxed supervisor and SSH stdio relay connected to each
private native endpoint; the host prohibits SSH TCP forwarding. No SSH settings
were changed. Private temporary credentials were removed after each profile.
These are existing regression workflows, not held-out tasks.

## Evidence and setup failures

Bulk artifacts remain outside Git:

- Code: `core:/data/scratch/ifn-selective-heldout-20261202-r2`.
- Frozen corpus: `core:/data/scratch/ifn-selective-heldout-20261202-r1/cases`.
- Native Pi: `core:/data/scratch/ifn-selective-pi-20261202`.
- Pi client: `/Users/mark/artalis.io/data/ifn-selective-pi-20261202/clients-relay`.

Initial attempts failed before generation because the collector omitted required
artifact-hash environment settings; this was fixed before code evaluation.
The archived Pi installation lacked an OpenAI module and made zero model calls;
its raw failed task reports are excluded from quality counts. The complete existing
installation was import-checked and then used without global installation changes.
Only Pi was subsequently run; the first-pass code answers were not regenerated.

The BF16 combined code/Pi collector deliberately rejected an unexecuted Pi receipt
and reports `completed: false`, despite having saved all 24 completed code responses.
Its 22 passing responses are independently counted from those rows. The separate
actual Pi run completed for all profiles. Neither combined success nor full model
qualification is claimed. Receipt hashes preserve these distinctions.

Post-run verification rehashed 38 input, corpus, model, operand and binary artifacts:
zero mismatches. The BF16 code worker also reported successful device cleanup.
