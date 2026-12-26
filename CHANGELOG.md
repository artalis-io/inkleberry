# Changelog

## v0.6.0

- Separate provider state, checkpoint storage and image preparation while retaining inference ABI major 1.
- Add CPU reference inference and experimental Small text and singleton vision builds in the repository.
- Update Keel to 3.6.9 and rebuild its archive when the backend changes.
- Allow the serving adapter to set the Messages sampling ceiling.

See [release notes](docs/release-notes-v060.md).

## v0.5.0 — 12 December 2026

- Add Anthropic Messages and token counting alongside the OpenAI API.
- Support Messages JSON/SSE, client tools, and inline PNG/JPEG inputs.
- Upgrade the bundled Keel adapter dependency to v3.6.4.

See [release notes](docs/release-notes-v050.md).

## v0.4.1 — 12 December 2026

- Add opt-in native 4K UHD screenshot input with a 5,184-cell budget.
- Add a client-independent vision suite and a concurrent text probe.
- Document ARM64 DGX Spark vision qualification and dedicated-GPU text latency.
- Reject incomplete image adapter configuration at startup and preserve failed vision preflight reports.

See [release notes](docs/release-notes-v041.md).

## v0.4.0 — 11 December 2026

- Add the opt-in FP32 vision encoder and typed image input for Inkling-2-Mini.
- Serve inline PNG/JPEG images over JSON and SSE with canonical token counting.
- Support screenshot tool results, Pi screenshot compaction, and explicit two-image comparison.
- Preserve the existing text serving defaults and ABI major 1.

See [release notes](docs/release-notes-v040.md).

## v0.3.0 — 9 December 2026

- Add opt-in fixed B=2 batched speculation (`grouped-mma-mtp1-v1`) through the
  native executor, negotiated provider ABI and HTTP/SSE scheduler.
- Add canonical authenticated `POST /tokenize`, readiness-compatible `GET /health`
  and standard-library streaming client examples.
- Add explicit gateway-managed anonymous-loopback serving for colocated HS;
  standalone credential requirements remain the default.
- Fix repeated HTTP failure/abort handling, late-exit log flushing and completion
  delivery after a protocol-loop tick. Accept explicit disabled refill `0`.
- Publish the independently regraded eight-hour fixed-cohort MTP1 receipt and
  isolated actual-HS protocol/package qualification.

Defaults, ABI major 1, kernel mathematics and legacy singleton goldens are
unchanged. MTP1 refill/sliced prefill, native HS deployment qualification, Unix
socket identity isolation and Inkling-2-Small/offloaded experts remain outside
this release's qualified scope. See [release notes](docs/release-notes-v030.md).

## v0.2.0 — 7 December 2026

Optional B=2 AR HTTP throughput, independent request retirement, FIFO lane refill,
bounded prompt slices, diagnostics logger hardening and corrected deadline ordering.
See the [historical notes](docs/release-notes-mini.md).

## v0.1.0

The single-user/single-stream C engine and HTTP serving baseline. See the
[release](https://github.com/artalis-io/inkleberry/releases/tag/v0.1.0).
