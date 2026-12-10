# Supervised Linux serving package

The optional serving archive extends the existing GPU runtime/SDK package. It
adds the native HTTP executable, a user-systemd template, example configuration,
activation/rollback helper, dependency licenses and checksum/source manifests.
It contains no model, credential, driver/toolkit, Python runtime or provisioning
script. Inference mathematics and the replaceable transport boundary are unchanged.

For explicit colocated HS anonymous-loopback serving, see
[gateway-managed mode](gateway-managed-serving.md). Standalone defaults and the
key-based deployment helper below are unchanged.

## Build and identity

```sh
make -j4 CUDA_ARCH=120a serving-package \
  SERVING_SOURCE_REVISION="$(git rev-parse HEAD)"
```

Build from a clean exact checkout. An explicitly attested source archive may use
`SERVING_SOURCE_MANIFEST=/external/source-manifest.json`. Use the GPU target your
host supports; compilation alone is not cross-device qualification. Artifacts
under `.build/releases/` include OS/architecture, CUDA target and source revision
in their names. The existing deterministic package builder is reused.

`MANIFEST.json` hashes package files and identifies controlled library symlinks.
`SERVING.json` records verified source identity and inventory checksum.
`SHA256SUMS` supports native `sha256sum --check` without Python; it covers runtime
payload and metadata except its own file and `MANIFEST.json` (which hashes it).
Integrity manifests are not signatures. Verify the archive SHA256 against a
separately trusted release record before extraction; keep that record separately.
Never edit a release in place or delete a release still in use.

## Prerequisites and isolation

Supply existing Linux systemd (credentials support), GNU coreutils, util-linux
`flock`, curl, compatible NVIDIA driver/CUDA/cuBLAS and an explicitly selected GPU.
No component installs/upgrades these. A functioning user manager is required:

```sh
systemctl --user show-environment >/dev/null
loginctl show-user "$USER" -p Linger
```

Boot activation without an interactive login additionally requires user lingering,
managed by the host administrator/Herding Sparks. This package never changes it.
User instances have separate names, ports, configuration, credentials and release
roots. Do not reuse another service's instance or port. The helper never modifies
another unit, tunnel or machine setting.

## Install and validate

Choose a simple instance name, for example `demo`. Under the existing user's home:

```text
~/.local/share/inkleberry/demo/releases/<archive-root>/
~/.local/share/inkleberry/demo/current -> releases/<archive-root>
~/.config/inkleberry/demo.env
~/.config/inkleberry/demo.key
~/.config/systemd/user/inkleberry@.service
```

Extract the **verified** archive under `releases/`. Keep all earlier releases.
Install the supplied template only if no conflicting template exists; review any
existing unit before replacing it. Copy `service.env.example` to the external
instance `.env` and replace its placeholders. Set the external model path, verified
artifact hashes, a free loopback port and exactly one `CUDA_VISIBLE_DEVICES=GPU-...`
UUID. `fixed`/`adaptive` and throughput `mtp1` additionally require the verified MTP hash.
`mtp1` requires fixed throughput cohorts with refill, sliced prefill and prefix reuse disabled.

Install a private, existing operator credential as `demo.key` with mode 0600;
it must contain 1–256 printable non-space ASCII bytes, optionally one final LF.
The template uses `LoadCredential`; the native host reads `api-key` from the
manager-provided `CREDENTIALS_DIRECTORY`. This also works for transient preflight
units without relying on `%d` expansion in D-Bus Environment properties. The
secret never appears in a command line or environment value. Do not set `INKLEBERRY_API_KEY` in service mode. Configuration
uses systemd EnvironmentFile syntax; no helper sources or evaluates it as shell.

`--check-config` validates capacities, deadlines, known service environment names,
paths, GPU UUID and private credential without loading a provider or initializing
CUDA. Actual checksums/schema/GPU preparation are verified at real startup before
readiness. It does not promise that a model/provider with merely readable files
is compatible. In service mode the paired provider comes from the executable's
real release directory via `/proc/self/exe`, not a mutable `current` path.
The positional development CLI and its defaults remain supported.

```sh
systemctl --user daemon-reload
# EXPECTED_SUMS is the SHA256 of SHA256SUMS from the independently verified archive.
/exact/release/share/inkleberry/activate.sh demo /exact/release "$EXPECTED_SUMS"
systemctl --user enable inkleberry@demo.service
systemctl --user status inkleberry@demo.service
journalctl --user -u inkleberry@demo.service -n 50 --no-pager
curl --fail http://127.0.0.1:8080/health/ready
```

The activation helper requires the release under this instance's `releases/`,
checks the independently pinned sums plus payload and installed template, and
runs a transient configuration check. It locks the instance, stops/waits for the
old worker, atomically selects the new release, starts it, and verifies main PID,
actual executable, systemd readiness and HTTP readiness. On failure it stops the
candidate and restores the prior selection/running state. It never deletes
artifacts or overwrites configuration, credentials or model data. Serialize any
external config/key edits with activation; rollback requires a config/model
compatible with the previous release. There is a cold-start maintenance interval;
this is not a zero-downtime rollout or a new orchestrator.

## Lifecycle, health and recovery

`Type=notify` becomes active only after the native worker is prepared and its HTTP
listener is bound. A generic nonblocking protocol-loop pulse drives watchdog
notifications at half the configured watchdog interval while ready and while a
drain finishes admitted requests; never once requests are being cancelled or the
session is unusable.
No systemd/Keel types enter inference or the serving lifecycle core.

On SIGTERM, admission stops (`STOPPING=1`, readiness 503 `draining`) and requests
already admitted, running or queued, keep running and are answered. At
`INKLEBERRY_SERVE_SHUTDOWN_MS` after the signal, or on a second SIGTERM/SIGINT,
whatever remains is cancelled; cancelled work then has 5 s (or the drain limit,
if shorter) to retire before the process exits 0, or 1 if any remains. A
provider session that becomes unusable is not left running unready: the server
stops admitting, answers and retires every remaining response, logs `Provider
session unusable; exiting so the process is restarted` and exits 1, so
`Restart=on-failure` replaces it. Interrupted streams are errors,
not successful completions; callers decide whether a new request is safe. A clean
stop stays stopped. Crashes/watchdog failures restart with a 5-second delay and
three-starts-per-ten-minute limit; invalid main configuration exits with status 2.
Repeated failures remain failed until an operator inspects logs and resets the unit.

The watchdog detects a stalled loop or prolonged unready state, not GPU progress
by itself. Request deadlines request cancellation; they cannot forcibly interrupt a blocked
driver call. The unit stop timeout provides process-level escalation.
The default 30-second watchdog may fence extended cancellation/reset work; tune
it deliberately for the supported workload. At stop timeout systemd kills the
unit's control group; no thread or live provider is forcibly freed/unloaded by
the library. Recovery from an unkillable driver/hardware failure remains a host
operation, not something this package claims to fix.

```sh
systemctl --user stop inkleberry@demo.service
systemctl --user start inkleberry@demo.service
systemctl --user restart inkleberry@demo.service
# Rollback uses the same verified activation procedure with the old release/hash.
/exact/release/share/inkleberry/activate.sh demo /exact/old-release "$OLD_EXPECTED_SUMS"
```

The template runs unprivileged with `NoNewPrivileges`, disables core dumps, uses
private systemd credentials, a private disposable runtime/cache directory and
restart limits. It does not impose speculative CPU/RAM limits or hide GPU devices.
`deploy/hardening.conf` is an optional filesystem/mount-namespace drop-in requiring
working unprivileged user namespaces. Capability bounding is applied there;
applying it without a user namespace can fail in a user manager with status
218/CAPABILITIES. Validate the drop-in on the target; never change
host security policy to force it. Runtime directories are disposable; immutable
external models and release/credential records must survive recreation.

Health endpoints remain unauthenticated; models/chat/metrics require the configured
key. Keep loopback binding and manage external TLS/proxy access separately.
See [metrics](serving-qualification.md). Operators should alert on readiness,
restart counts, saturation, failures and memory trends without recording content.


## Isolated recovery qualification

`tools/qualify_service.py` is an opt-in developer drill using a unique instantiated
user unit, port, release root, credentials and independent 20-minute cleanup timer.
It leaves shared templates and existing services untouched. Supply an extracted,
independently verified serving archive and its trusted `SHA256SUMS` digest:

```sh
INKLEBERRY_TEST_GPU_UUID=GPU-... INKLEBERRY_TEST_TIMEOUT_SECONDS=1200 \
  python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  python3 tools/qualify_service.py \
  --release /external/verified-release --sums-sha256 EXPECTED_SUMS_SHA256 \
  --model /external/model --tokenizer-sha256 TOKENIZER_SHA256 \
  --weights-sha256 WEIGHTS_SHA256 --gpu GPU-... \
  --output /external/evidence/service-recovery.json
```

To exercise an actual version-to-version upgrade, additionally provide
`--previous-release /external/verified-previous-release` and
`--previous-sums-sha256 PREVIOUS_EXPECTED_SUMS_SHA256`. Both releases are verified
before any service operation. The drill starts with the previous release, upgrades
to the candidate, crashes/restarts that candidate, then rolls back to the previous
release. It checks the running
executable's resolved release path and records each selected checksum inventory.
Both must accept the same external configuration, model and deterministic probe;
a changed service template or incompatible configuration fails closed. Without
these options, the original same-payload release-switch drill remains available.

It exercises generation, a killed worker and automatic restart, rejection of an
untrusted candidate without downtime, failed candidate startup with automatic
rollback, a valid release switch, explicit rollback and clean stop/start. Only
copies inside its private release root are deliberately corrupted. Its report
records source identity, process/restart state and systemd resource accounting;
it never records the generated API key. On completion it stops and removes its
own unit/configuration/credentials/releases. A killed controller still has a
bounded cleanup timer; inspect that uniquely named unit after an interrupted drill.
This does not reboot the host or establish recovery from an unkillable GPU driver.
Actual reboot and optional namespace-hardening qualification remain separate tests.

For renewed cache-enabled recovery and measured overnight mixed HTTP qualification,
see [serving release qualification](serving-endurance.md).
