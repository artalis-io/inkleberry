# Colocated HS gateway-managed serving

Packaged `inkleberry-serve --serve` defaults to **standalone**. It keeps the
existing `127.0.0.1` listener and private API-key file/LoadCredential requirement.
Missing or incorrect Bearer keys are rejected for regular chat, SSE and token
counting. Existing configurations and the positional development CLI are unchanged.

## Explicit private-backend mode

Add these settings to a separately reviewed, isolated instance configuration:

```sh
INKLEBERRY_SERVE_MODE=gateway-managed
INKLEBERRY_SERVE_BIND_ADDRESS=127.0.0.1
INKLEBERRY_SERVE_PORT=18080
```

Keep the normal external model path, artifact hashes, GPU UUID, context and
capacity settings. Unset `INKLEBERRY_API_KEY`, `INKLEBERRY_API_KEY_FILE` and
`CREDENTIALS_DIRECTORY`; this mode rejects credentials rather than silently
ignoring them. No key file is required. Validate and start the extracted binary:

```sh
/exact/extracted/release/bin/inkleberry-serve --check-config
/exact/extracted/release/bin/inkleberry-serve --serve
```

`--check-config` reports the selected mode and bind address without secrets and
before loading the provider. The initial mode accepts **only the numeric IPv4
address `127.0.0.1`**, explicitly supplied. Wildcards, hostnames, IPv6 and other
addresses fail startup. There is no DNS-based bind validation.

The shipped `inkleberry@.service` and `activate.sh` remain **standalone** deployment
helpers: they require/load a key. Do not use them unchanged for a gateway-managed
instance. This milestone qualifies direct isolated packaged launches; HS must
review its service composition before rollout. No systemd service is installed,
changed or restarted automatically.

## Trust boundary

HS owns client authentication, authorization, quotas and client audit. Inkleberry
accepts anonymous backend requests and retains its bounded execution, deadlines,
backpressure and request diagnostics. HS client identity is not propagated as an
Inkleberry principal. Backend requests share the existing `loopback` principal;
set its capacity to cover the separately bounded HS admission contract. HTTP
prefix-cache reuse remains unavailable without authenticated cache scopes.

Ordinary loopback TCP is **not restricted to the HS service identity**. Other
processes in the same network namespace can connect directly, bypassing HS
policy. Use gateway-managed mode only when those processes are trusted or OS
isolation prevents their access. Unrecognized Authorization headers are still
rejected; their absence is accepted and is not proof of HS identity.

For service-identity-only access, require a permission-restricted Unix socket or
equivalent verified OS isolation. Unix sockets are outside this first milestone.
Do not describe loopback binding as service-identity isolation.

## Existing HS convention

Read-only inspection on core confirmed its vLLM definition uses
`server.host=127.0.0.1`, port `8086`, alias `ds41-1017-rig`. The deployed HS gateway
builds anonymous backend requests and strips the client's Authorization header.
Its private `/tokenize` call counts prompts before admission; `/tokenize` is not
a public passthrough. Inkleberry uses the same transport convention, with a
separate port and alias. No HS code or production definition needs modification
for the isolated qualification.

## Reproduce qualification

Hosted `make check` includes `make service-package-check`: valid, missing and
incorrect keys on JSON/SSE; explicit mode/bind/credential rejection; real Linux
socket inspection; supervision and archive integrity. macOS skips Linux process
composition. CPU doubles establish protocol behavior, not model quality.

For the separate real-gateway check, review the external gateway source and pin
its SHA256 before execution. Use a clean checkout and an external output path:

```sh
make -j4 service-package-check
python3 test/gateway_serving.py \
  --server "$PWD/.build/inkleberry-serve" \
  --provider "$PWD/.build/serve-provider.so" \
  --gateway-source /opt/herding-sparks/bin/hs-gateway \
  --gateway-sha256 REVIEWED_SHA256 \
  --source-revision "$(git rev-parse HEAD)" \
  --output /external/new-gateway-qualification
```

This builds and extracts a **CPU-DOUBLE-DO-NOT-DEPLOY** fixture archive using the
production package builder, then launches its real server/transport and the
unmodified gateway. Placeholder CUDA artifacts are not executable production
binaries. A private `HS_ROOT`, policies and temporary credentials are created;
only fixture credential setup bypasses the root check, matching HS's test
convention. The actual gateway serving process has no monkeypatches.

The receipt records exact source/binary/gateway hashes, nonsecret launch settings
and executed/skipped checks. Tests cover prompt counting, authentication,
authorization, output/concurrency/daily-token limits, JSON/SSE completion,
observed-output disconnect cancellation, retirement, and backend restart. No
public route, system service or production credential is used. Secrets disappear
with the fixture directory and are never printed or included in receipts.

## Recorded result

See [8 December qualification](validation/gateway-managed-2026-12-08.md) for
executed package/gateway checks, exact pins, the external HS reset warning and
the pending native-model qualification. No production rollout was performed.
