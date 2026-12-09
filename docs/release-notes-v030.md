# Inkleberry Finn v0.3.0

Batched speculative serving and colocated gateway integration for Inkling-2-Mini.
This release extends v0.2.0; it does not change default numerical execution.
Exact release-source, artifact SHA256, toolchain, CI and executed package checks
are recorded in the accompanying
[qualification asset](https://github.com/artalis-io/inkleberry/releases/download/v0.3.0/qualification.json).

## Added

- Fixed B=2 one-proposal speculative execution through the reusable executor,
  optional provider extension and bounded HTTP/SSE scheduler. Explicit
  `POLICY=throughput`, `PROFILE=mtp1` selects `grouped-mma-mtp1-v1`; refill,
  sliced prefill and prefix reuse are rejected for this profile.
- Canonical `POST /tokenize`, sharing the public chat/tool encoder and auth policy,
  without admitting a GPU job. `GET /health` aliases readiness for backend gateways.
- Public standard-library HTTP/SSE examples with bounded pre-admission retries,
  explicit disconnect cancellation and no replay of incomplete tool turns.
- Explicit `MODE=gateway-managed` with required `BIND_ADDRESS=127.0.0.1` for
  anonymous colocated HS backends. Unsafe binds and ambiguous credential settings
  fail startup. Standalone packaged serving still requires its private API key.

## Fixed

- Explicit `REFILL=0` is accepted; default refill remains disabled.
- HTTP failures and stalled aborts settle once without overwriting the first cause.
- Late application startup/run failures flush the bounded diagnostic logger.
- Responses finished during a tick complete in the same protocol-loop turn.

## Qualification

The recorded MTP1 eight-hour campaign passed on RTX: **28,845.527 measured seconds**,
**11,007 admitted/retired**, **579 active cancellations**, **579 deadlines**,
**zero dropped diagnostic records**, and stable settled memory. Independent raw-wire
regrading and hsctl restoration passed. Its exact source is
`d0450c943480bb86242e01e085c2e0c0ef7f571e`, runtime base
`23eecb546a0ae92c0f834abe8b33be0f53e1e98d`. It predates the subsequent HTTP fixes
and gateway mode; this is **not a fresh soak of the v0.3.0 tag**.
[Receipt](validation/mtp-fixed-soak-2026-12-08.md).

Actual deployed HS code with the extracted server passed **15 protocol checks**;
Linux packaged composition passed **14 tests**. These used a clearly labelled CPU
public-ABI double and cover both auth modes, real loopback binding, HS refusals
before backend HTTP/admission, prompt counting, quotas, JSON/SSE, disconnect
cancellation, retirement and backend restart. They do not establish native-model
execution through HS. [Receipt](validation/gateway-managed-2026-12-08.md).

Release artifacts are built and checked at the exact tagged revision. CUDA build
success is reported separately from native execution. Fresh native HS deployment
qualification is deferred to the HS workstream; no production service is paused
or changed for release creation. Existing AR/singleton, MTP1 and platform receipts
retain their recorded source/profile scope. Known free-form JSON compliance,
model-task failures and cross-device numerical differences remain documented.

## Compatibility and operations

- ABI major 1 and optional capability negotiation remain unchanged. Preserve the
  singleton fast path and explicit request numerical profiles.
- Default policy is latency, default decoding AR, refill/prefix reuse disabled.
  AR refill may enable prompt slices; fixed MTP1 does not support either.
- Keel remains pinned at 3.6.0 behind the replaceable transport interface.
- Loopback TCP is reachable by other processes in the same network namespace;
  direct requests bypass HS policy. Use gateway-managed mode only with trusted
  colocated processes or independently verified OS isolation. Unix sockets are
  outside this milestone. The existing HS reset-warning finding is preserved.
- Shipped systemd/activation helpers remain standalone/key-based. HS service
  composition and rollout are separate work. In-flight requests are not durable jobs.
- Packages contain no models, credentials, CUDA toolkit/driver or Python runtime.
  Verify the published `SHA256SUMS` before extraction; hashes are not signatures.

No new HTTP cohort widths, automatic policy switching, concurrent GPU prefill,
GPU/host-failure recovery or Inkling-2-Small expert offloading is claimed.
