# Existing speculative serving profiles — 30 November–1 December 2026

The existing **fixed** and **adaptive** profiles were exercised through the public
HTTP serving stack on RTX PRO 6000 Blackwell Max-Q and DGX Spark GB10. This work
adds profile selection and MTP identity checks to the existing tool/mixed qualifiers;
it changes no runtime, kernels, sampling defaults, numerical goldens or scheduling.
The [companion JSON](speculative-serving-2026-11-30.json) records artifacts, receipt hashes, measurements and
service-restoration evidence. Complete request histories stay outside Git.

## Executed qualification

Each device/profile combination ran the same frozen workloads:

| Suite | Required and executed per device/profile |
|---|---|
| Persistent HTTP | 64 measured actions plus eight warmup actions, one loaded server |
| Long tools | 6 conversations, 24 requests; collected/streaming at 8K/16K/32K |
| Mixed seed 5090 | 30 episodes: one warmup cycle plus five measured cycles |
| Mixed seed 935 | Same counts, different replayable ordering |
| Real Pi 0.73.1 | Both 8K+/16K+ read, persist and reopen cases; six chat requests |

| Device | Profile | Persistent | Tools | Mixed | Pi |
|---|---|---|---|---|---|
| RTX | fixed | Passed | 24/24 | 60/60 episodes | 2/2 cases |
| RTX | adaptive | Passed | 24/24 | 60/60 episodes | 2/2 cases |
| GB10 | fixed | Passed | 24/24 | 60/60 episodes | 2/2 cases |
| GB10 | adaptive | Passed | 24/24 | 60/60 episodes | 2/2 cases |

The persistent actions cover collected/streamed answers, concurrent requests,
unauthorized/invalid requests and disconnects before headers, during streaming and
while queued. Recovery must match that device/profile's own clean-session probe.
Every ordinary request must succeed; expected deliberate rejections/cancellations
are accounted separately, never used to excuse an ordinary request failure.

Across the mixed campaigns, each server admitted and retired 99 jobs: 75 completed
and 24 intentionally cancelled. Per device/profile, the independent grader checked
144 ordinary responses, 12 queued cancellations avoiding native execution and 12
intentional HTTP 429 responses. Setup requests are also validated online.
No unexpected provider errors, deadlines, incomplete/output-limited generations,
dropped observations or retained jobs were accepted. HTTP activity/content gives
cancellation observations, not proof of the exact native prefill/decode phase.

Pi used its existing read-only synthetic-file sandbox and persisted session history.
The independent grader verified complete history, exact answers, tool correlation,
request IDs and native prompt counts. Both devices/profiles used the same pinned
0.73.1 client packages and Node v23.6.1 on the controller. No ordinary failed request
was retried and no context was truncated or silently compacted.

## Measurements

| Device/profile | Seed | Median | Maximum |
|---|---:|---:|---:|
| RTX/fixed | 5090 | 3.793 s | 3.826 s |
| RTX/fixed | 935 | 3.750 s | 3.789 s |
| RTX/adaptive | 5090 | 3.776 s | 3.807 s |
| RTX/adaptive | 935 | 3.774 s | 3.810 s |
| GB10/fixed | 5090 | 14.439 s | 14.461 s |
| GB10/fixed | 935 | 14.428 s | 14.449 s |
| GB10/adaptive | 5090 | 14.275 s | 14.303 s |
| GB10/adaptive | 935 | 14.317 s | 14.333 s |

These are five measured client elapsed times for short requests queued behind a
real 32K tool prefill, on each native server's own loopback interface. They include
queueing and response consumption. They are neither isolated decode throughput
nor production SLOs; the existing FIFO head-of-line blocking remains unchanged.

Mixed-campaign sampled bounds:

| Device/profile | Maximum process RSS | Maximum device VRAM | Minimum system headroom |
|---|---:|---:|---:|
| RTX/fixed | 606.5 MiB | 17,680 MiB | — |
| RTX/adaptive | 622.5 MiB | 17,684 MiB | — |
| GB10/fixed | 466.2 MiB | unavailable | 98.6 GiB |
| GB10/adaptive | 480.0 MiB | unavailable | 98.5 GiB |

All post-warmup RSS, descriptor, thread and applicable dedicated-VRAM growth checks passed.

GB10 device VRAM is unavailable and remains `null`, explicitly marked as unified
memory. Linux system-memory headroom includes other processes and cannot attribute
or bound GPU allocation growth. Dedicated RTX VRAM growth checks remain enforced.
Sampling at 0.5-second intervals does not guarantee observation of the true peak.

## Identity and reproduction

The campaign controls used `e6b7fb9fddfddab394370fcf652c21763cb7f032`.
RTX reused server build `07a2da2e017cccfb2bf4a69539f52f5bfb0f908a` and
provider build `5d0e5a8be169cde560c73b246b6e5a8aa07fc1d3`.
GB10 reused native ARM64 build `eb51d89fffbb01f85d4aad90d6769544a5a86982`.
Canonical native sources (`src`, `include`, `cuda`, `examples`, `cli`) are identical
between those builds and the campaign revision; binaries/toolkits differ by platform.
The existing RTX CUDA 13.5.37 and GB10 CUDA 13.0.88 installations were reused.

Use the commands in [long-context tools](../long-context-tools.md) and
[mixed HTTP qualification](../mixed-http-qualification.md), supplying the paired
server/provider, public context counter, external checkpoint and an explicitly
reserved idle GPU. Repeat each command with `--profile fixed` and
`--profile adaptive`, using fresh output directories. Run the existing persistent
HTTP qualifier with the same profile and the existing Pi long-context suite against
a separately guarded matching-profile server. Exact executed arguments/manifests
remain in the receipts, with artifact hashes in the companion JSON.

The native CLI retains tuning authority: fixed four-token drafts, or adaptive
seven-token drafts with prompt lookup and threshold 0.8. Both require the verified
external MTP artifact. Tool/mixed qualifiers hash it before and after the campaign,
include it in provenance, and reject a missing or mismatched approved checksum
before launching. AR remains the default and does not require the unused MTP file.

No profile is switched on a live worker. Each owns one loaded server for its suite.
This does not change the HTTP cache-reuse policy or prove shared-prefix cache hits.
No AR/speculative raw-token equality, cross-device numerical equivalence or
sampling-distribution equivalence is claimed. Draft acceptance counters are not
exposed by the current public HTTP metrics; output tokens cannot substitute for them.

## Checks and host recovery

Passed on the controller: host/API checks, installed C/C++ consumers, installed
contract, lint/audits, reference-free and extracted release checks, full ASan/UBSan
checks and modular/amalgamated fuzz smoke. Six tool-qualification tests and 12
mixed-qualification tests passed on both controller and ARM64 Spark.

The first local sanitizer attempt stalled inside Apple ASan initialization before
`main`; a retained stack sample identifies its allocator/shadow-memory startup
deadlock. The owned process was stopped, and the same suite passed with the already
installed Homebrew LLVM 22.1.8 using explicit `SAN_CC`/`SAN_CXX`. No project code
was changed to accommodate that toolchain failure. Logs remain in external receipts.

The previously approved reservation stopped only the existing managed Qwen vLLM
service on spark-7468. The bounded supervisor restored it in `finally`; the total
reservation, including Qwen cold startup, was 45.2 minutes.
Its service-definition checksum was unchanged, it returned HTTP 200 on health and
reported its expected model, and automatic restart count remained zero. The
secondary Qwen service was not restarted. Cursus readiness checks returned
HTTP 200 on both Sparks. All owned qualification servers and relays stopped cleanly; no drivers,
power settings, host configuration, Cursus, databases or Cloudflare resources changed.

External receipts: `/Users/mark/artalis.io/data/ifn-spec-http-20261130` on the
controller and `/data/scratch/ifn-spec-http-20261130` on each GPU host. Private
qualification keys, model bytes, synthetic client histories and executable bundles
remain external. Ampere, broad held-out task quality and a decode-throughput/acceptance
benchmark are outside this qualification.
