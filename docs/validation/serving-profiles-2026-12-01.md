# Serving profile performance — 1 December 2026

Keep AR as the conservative general-purpose default. Adaptive is useful for the measured coding/tool workloads, but speculation is not a universal win. No defaults, kernels, sampling or numerical goldens were changed.

All six device/profile campaigns completed: **252 native generations and 324 HTTP requests**, including warmups. Every case had one warmup and five measured runs. All 252 shared native/HTTP usages reconcile. Exact arithmetic, JSON extraction, retrieval and two-turn tool checks passed. Generated C compiled and passed numeric tests; Python edits passed independent-default and explicit-list tests. Prose/explanation outputs were inspected and coherent. This is limited task evidence, not broad quality qualification.

## Median HTTP elapsed time

Time through full SSE consumption; each profile is its own loaded server. Units are seconds. Native and HTTP prompt tokens/settings match, and all generations ended normally.

| Device | Workload | AR | Fixed (4) | Adaptive (7 + lookup) |
|---|---|---:|---:|---:|
| RTX | arithmetic | 0.0402 | 0.0405 | 0.0359 |
| RTX | explanation | 0.7002 | 0.6482 | 0.5681 |
| RTX | prose | 0.3382 | 0.3418 | 0.3207 |
| RTX | code | 0.4149 | 0.2039 | 0.1770 |
| RTX | code-edit | 0.1828 | 0.0900 | 0.0898 |
| RTX | extraction | 0.0957 | 0.0610 | 0.0676 |
| RTX | retrieval | 0.8973 | 0.9518 | 0.9519 |
| RTX | tool-call | 0.3240 | 0.1521 | 0.1351 |
| RTX | tool-result | 0.2143 | 0.1253 | 0.1256 |
| GB10 | arithmetic | 0.1657 | 0.1672 | 0.1627 |
| GB10 | explanation | 2.4028 | 2.7715 | 2.2529 |
| GB10 | prose | 1.1744 | 1.4739 | 1.2586 |
| GB10 | code | 1.4313 | 0.8765 | 0.7981 |
| GB10 | code-edit | 0.6501 | 0.4301 | 0.3940 |
| GB10 | extraction | 0.3622 | 0.2685 | 0.2883 |
| GB10 | retrieval | 3.4285 | 3.6342 | 3.5943 |
| GB10 | tool-call | 1.1392 | 0.6840 | 0.6073 |
| GB10 | tool-result | 0.7662 | 0.5554 | 0.5264 |

The explanation is **160 tokens with AR and 145 with fixed/adaptive**; any elapsed reduction includes a shorter answer. Other shared-case visible outputs match across profiles on each device. Do not equate protocol SSE chunks with native tokens. Full TTFT, minimum/maximum and native coefficient-of-variation data are in the [JSON report](serving-profiles-2026-12-01.json).

## Native decode and acceptance

Effective generated tokens after the first native token / time after that token. Includes callback, verification and drain overhead; not isolated kernel throughput. These cases are only 37–93 output tokens, so they do not establish sustained long-completion throughput. Speculative batches emit bursts, so excluding time through the first token can favor short completions. HTTP end-to-end latency is the primary serving comparison. Each cell below is the median of five measurements.

| Device | Workload | AR tokens/s | Fixed tokens/s | Adaptive tokens/s |
|---|---|---:|---:|---:|
| RTX | prose | 240.6 | 237.1 | 254.7 |
| RTX | code | 239.0 | 524.1 | 615.8 |
| RTX | code-edit | 238.2 | 600.3 | 616.2 |
| GB10 | prose | 71.4 | 56.6 | 66.0 |
| GB10 | code | 71.1 | 122.6 | 137.3 |
| GB10 | code-edit | 70.5 | 124.6 | 141.5 |

| Device | Profile | Workload | Accepted candidates / drafts | Accepted candidates / verification |
|---|---|---|---:|---:|
| RTX | fixed | prose | 17.6% | 0.70 |
| RTX | fixed | code | 71.9% | 2.88 |
| RTX | fixed | code-edit | 90.6% | 3.62 |
| RTX | adaptive | prose | 34.7% | 0.50 |
| RTX | adaptive | code | 76.0% | 3.65 |
| RTX | adaptive | code-edit | 90.6% | 3.62 |
| GB10 | fixed | prose | 17.6% | 0.70 |
| GB10 | fixed | code | 71.9% | 2.88 |
| GB10 | fixed | code-edit | 77.8% | 3.11 |
| GB10 | adaptive | prose | 34.7% | 0.50 |
| GB10 | adaptive | code | 75.8% | 3.43 |
| GB10 | adaptive | code-edit | 90.6% | 3.62 |

These are existing native engine counters, measured in the separate matched native companion. Adaptive includes prompt lookup, not just MTP. Accepted batches can extend beyond EOS, so accepted candidates are not necessarily delivered output tokens. AR acceptance is unavailable, not zero. Tool HTTP acceptance is not measured.

## Sampled memory

| Device/profile | Median process RSS | Maximum process RSS | Maximum device VRAM | Minimum system headroom |
|---|---:|---:|---:|---:|
| RTX/ar | 599.0 MiB | 601.6 MiB | 17,184 MiB | — |
| RTX/fixed | 603.5 MiB | 606.6 MiB | 17,680 MiB | — |
| RTX/adaptive | 619.7 MiB | 622.5 MiB | 17,684 MiB | — |
| GB10/ar | 456.6 MiB | 462.4 MiB | unavailable | 99.0 GiB |
| GB10/fixed | 460.4 MiB | 466.2 MiB | unavailable | 98.4 GiB |
| GB10/adaptive | 474.3 MiB | 480.3 MiB | unavailable | 98.6 GiB |

GB10 per-device VRAM remains null. System headroom includes other workloads and cannot attribute GPU allocation. Sampling every 0.5 seconds can miss peaks; model loading precedes HTTP sampling. All profiles use the same 65,536-token FP8 graph capacity; AR does not load MTP.

## Recommendation

- RTX: adaptive is the strongest measured coding/tool choice. C-generation HTTP latency improves about 2.3× with identical output; the prose benefit is small.
- GB10: choose from the measured workload mix. Coding/tools benefit from speculation, while prose favors AR in this campaign.
- Keep AR available for general-purpose and retrieval-heavy use. This campaign does not justify a universal default switch or an automatic per-request policy.
- Fixed/adaptive are explicit worker startup profiles; no runtime profile switching or new scheduler was implemented.

## Reproduction, checks and recovery

Use [the maintained benchmark workflow](../serving-profile-benchmarks.md). The seven prompts come directly from the existing frozen C header, exported without overwrite. Parameters are greedy temperature 0, top-p 0.95, seed 0, 1,024-token output budget, graph execution and FP8 KV. Fixed uses four drafts; adaptive uses seven with lookup and threshold 0.8. Profiles ran sequentially in AR/fixed/adaptive order, without clock/power changes or counterbalancing. Small differences should not be overinterpreted.

Native companions were built in isolated checkouts using `make -j2 CUDA_ARCH=120a .build/native-benchmark` on RTX and `CUDA_ARCH=121a` on GB10. Existing qualified shared server/provider/counter artifacts were reused and their hashes remained unchanged. No toolchain or driver was installed or upgraded. Driver/toolkit: RTX 620.70.10 / CUDA 13.5.37; GB10 580.178.04 / CUDA 13.0.88. Exact artifacts and source associations are in the JSON report.

Measurement revision: `01eb7c377c09c27e5af26d20ac03212c243717d8`. Analysis revision: `e62a92bbeab35e42b1ed3d1b181e638775d9a43b`; its strict pure analysis helper regraded the retained receipts. Native/runtime/serving code, CUDA kernels and goldens are unchanged. The original native benchmark invocation remains on its original profiles, sampling and 96-token budgets.

Passed: host/installed-consumer and contract checks; benchmark regressions covering malformed identities/counters/repetitions, native/HTTP pairing, first-visible-output timing, incomplete streams, quality failure reporting and overwrite rejection; lint/audits; ASan/UBSan and fuzz smoke; reference-free and extracted release checks. No Ampere run was made.

The first orchestration attempt failed before native execution because of an incorrect supervisor invocation; its receipt is retained. The initial Make override regenerated scratch static archives; these were restored from their original objects, and all companion builds then used isolated archives with explicit architecture flags. The shared qualified artifacts were unchanged. No ordinary generation failures were retried, no tuning/budgets were adjusted to force results, and no goldens were refreshed.

The approved GB10 reservation restored Qwen in `finally`, with its unit definition unchanged and zero automatic restarts. Qwen and Cursus readiness checks passed on both Sparks; the secondary Qwen start time is unchanged. No Cursus/database/Cloudflare configuration changed. Reservation including recovery: 19.8 minutes.

External receipts: `/Users/mark/artalis.io/data/ifn-profile-performance-20261201` and `/data/scratch/ifn-profile-performance-20261201` on each host. Model bytes, qualification keys, full outputs, native token histories and raw samples remain outside Git.
