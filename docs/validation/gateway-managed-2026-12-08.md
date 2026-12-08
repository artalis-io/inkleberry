# Gateway-managed serving qualification — 8 December 2026

**Protocol/package milestone passed; native-model qualification remains pending.**
No production service, credential, policy or configuration was changed. Review
PR #121 before any rollout. The [JSON receipt](gateway-managed-2026-12-08.json)
contains exact hashes, checks, audit counts, metrics and attempt dispositions.

## Exact scope and identity

- Inkleberry qualification source: `4f08b7c18a417e2011f7995348c509e76dc44dd5`.
  Later changes only publish evidence/documentation and update the reviewed
  serving-cohort source hash; no executable behavior changes.
- Actual deployed HS gateway source: `5146409cb61bec47517bd8cf797429f1b4ede843`;
  SHA256 `a2483c2e7788173f6bd8d3561ee0efc8c9377eddd4fd504b530b9eeb69f2f892`.
  The source bytes match that Git revision. No HS source patch was applied.
- Host: core, Linux x86-64. Real packaged server, CPU tokenizer, lifecycle and
  Keel transport; **CPU public-ABI provider double**, not GPU inference.
- The production package builder created a clearly labelled fixture archive;
  checksums were verified after extraction. CUDA payloads are placeholders.
  This archive must never be deployed. Both auth modes ran the extracted binary.
- Server SHA256 `e0cbcd205818a758221be0c56dafa98bc2170014956709a751069531a31a2284`.
  Provider and archive-manifest hashes are in the receipt.

## Executed results

| Check | Result | Deployment exercised |
| --- | --- | --- |
| Standalone valid/missing/invalid keys, JSON and SSE | Pass | Extracted package + CPU provider |
| Anonymous gateway-managed requests | Pass | Extracted package + actual HS daemon |
| Unsafe binds fail startup before provider loading | Pass | Linux packaged composition tests |
| Actual listener is `127.0.0.1`, not wildcard | Pass | Linux socket table + extracted package |
| HS invalid/missing keys and unauthorized alias | Pass; no backend HTTP call or admission | Actual HS daemon |
| HS output budget and canonical `/tokenize` prompt limit | Pass, exact refusal codes | Actual HS + extracted backend |
| `/tokenize` remains private, not gateway passthrough | Pass | Actual HS daemon |
| Client Authorization is stripped | Pass; backend rejects forwarded keys | Both packaged modes + HS |
| HS concurrency and daily token quota | Pass, no refused-job admission | Actual HS daemon |
| Ordinary JSON and complete SSE `[DONE]` | Pass | Extracted package through HS |
| Disconnect after observed output cancels and retires | Pass | Actual sockets + paced CPU provider |
| Backend restart and subsequent request | Pass | Owned extracted test process only |
| Clean shutdown | Both exit 0 | Owned backend/gateway processes |
| Linux service-package suite | 14/14 pass | Includes actual process/supervision tests |
| macOS service-package suite | 10 pass, 4 Linux-only skips | Configuration/package checks |
| Local `make check install-check install-contract-check`, lint | Pass | Native host checks |
| Local `make reference-free-check release-check` | Pass | Extracted source/C/C++/runtime distributions |
| Hosted Linux/Windows/sanitizer/formal CI | Tracked in PR #121 | No GPU claim |
| Real model/GPU inference | **Not run** | No safely available GPU |

Before the owned restart, 5/5 requests were admitted/retired, including one
cancelled request, with zero retained jobs. After restart, 1/1 recovery request
was admitted/retired and zero jobs remained. The gateway audit recorded six 200,
two 401, one 403, two 400, one 404, two 429, one 499 disconnect and one 503 while
the owned backend was stopped.

## Reproduction and isolation

The checked-in [operator guide](../gateway-managed-serving.md) provides the exact
build and qualification command. This run additionally used
`--source-manifest ../source-manifest-8.json` to verify the controller-attested
source archive and `--output /data/scratch/ifn-gateway-managed-20261208/attempt-8`.
The reviewed external gateway was `/opt/herding-sparks/bin/hs-gateway`.

The packaged command was `bin/inkleberry-serve --serve`; configuration validation
used `--check-config`. Gateway-managed settings were `MODE=gateway-managed`,
`BIND_ADDRESS=127.0.0.1`, `PROFILE=ar`, context 8192, latency policy, no prefix
reuse and no backend credential. Standalone used a temporary private key file.
HS ran `python3 -I -B /opt/herding-sparks/bin/hs-gateway serve --port <free-port>`
with a private `HS_ROOT`, admission capacity 1, queue 0, output limit 128,
prompt limit 128 and a separate one-token/day quota principal. Credentials were
created only inside the private fixture and removed during cleanup.

The fixture's capacity evidence is a schema-valid test identifier, not a
production benchmark claim. Its root-check override applies only to in-process
fixture credential setup; the separately launched gateway daemon is unmodified.

Raw logs, source manifests and all failed attempts remain under
`/data/scratch/ifn-gateway-managed-20261208/`; controller receipts are under
`/Users/mark/artalis.io/data/ifn-gateway-managed-20261208/`. No models or production
credentials were copied. Early attempts caught a short revision argument,
invalid capacity-fixture schema and a mixed JSON/stderr receipt-parser assumption;
the receipt enumerates them rather than counting them as passing runs.

CI initially caught a stale serving-cohort source-map hash. It was reviewed and
updated without changing any model or lifecycle transition; all formal source-map
file hashes were then checked for consistency.

## Outstanding review points

The existing HS gateway prints a background `ConnectionResetError` warning in
`client_gone()` when this drill resets its socket. Cancellation, retirement,
subsequent requests and clean exit still pass. The warning is recorded, not
suppressed or fixed in HS by this PR.

Core's existing inference service remained active/running, PID 2815595, zero
restarts and active since 18:09:30 CET, before this work. Both GPUs still had
only approximately 10 GiB free; no service was paused to obtain more memory.
Spark's existing vLLM also occupied its GPU/shared memory; it was not disturbed.
A fresh native-model qualification on a reserved device is required before
claiming the complete new deployment is model-backed qualified.

Loopback TCP does not isolate the backend to the HS service identity. Trusted
colocated processes or independently verified OS isolation remain prerequisites.
The shipped key-based systemd template/activation helper remain standalone-only;
HS service composition and any eventual production rollout require separate review.
