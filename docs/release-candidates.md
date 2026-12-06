# Source-pinned serving release candidates

A release candidate is an exact serving archive plus its qualification record.
The record binds the source revision, reviewed qualification tools, model assets,
CUDA target, toolchain, device, transport and measured checks. A version string or
passing CPU CI alone is not that identity.

The [RTX single-stream candidate](validation/rtx-release-candidate-2026-12-02.md)
records the completed checks and preserved artifact locations. Keep its
archive digest separately from the archive when installing it. Embedded manifests
provide integrity, not a signature or an independently trusted release channel.

## Build and extract

Use a clean checkout of the intended source revision, an external compatible model
and a reserved idle GPU. These commands target Linux AMD64 RTX Blackwell, epoll,
NVFP4 AR, FP8 KV and CUDA graphs. Use existing build machinery:

```sh
RC_REVISION=$(git rev-parse HEAD)
BACKEND=epoll make -j8 CUDA_ARCH=120a serving-package .build/context-tokens \
  SERVING_SOURCE_REVISION="$RC_REVISION"
```

The archive name printed by Make includes the version, platform, CUDA target and
source revision. Record its SHA-256 and preserve the original archive. Verify that
trusted digest before extracting under a new external directory; do not overwrite
an installed release. Set `RELEASE` to the extracted archive root and verify it:

```sh
(cd "$RELEASE" && sha256sum --check --strict --status SHA256SUMS)
```

Record the digest of `SHA256SUMS`, `SERVING.json`, `CUDA-PROFILE.json`, compiler and
NVCC versions, build flags, model/tokenizer hashes and server/provider hashes.
Repackaging identical built inputs should reproduce the archive; this does not
establish bit-identical independent CUDA compiler builds.

## Qualify the installed bytes

Set `MODEL`, `GPU` (one approved UUID), `EVIDENCE` (a fresh external directory), and
independently verified `INKLEBERRY_TOKENIZER_SHA256` / `INKLEBERRY_WEIGHTS_SHA256`.
The counter comes from the same source build. Controllers own temporary loopback
instances and credentials; never direct them at a running production endpoint.

```sh
python3 tools/qualify_mixed_http.py \
  --server "$RELEASE/bin/inkleberry-serve" \
  --provider "$RELEASE/lib/libinkleberry_backend.so.1" \
  --counter "$PWD/.build/context-tokens" --model "$MODEL" \
  --source-revision "$RC_REVISION" --gpu "$GPU" \
  --seed 5090 --repetitions 5 --prefix-cache --host-budget-mib 2048 \
  --output "$EVIDENCE/mixed-http"

python3 tools/qualify_long_tools.py \
  --server "$RELEASE/bin/inkleberry-serve" \
  --provider "$RELEASE/lib/libinkleberry_backend.so.1" \
  --counter "$PWD/.build/context-tokens" --model "$MODEL" \
  --source-revision "$RC_REVISION" --gpu "$GPU" \
  --output "$EVIDENCE/long-tools"

python3 tools/qualify_http.py \
  --server "$RELEASE/bin/inkleberry-serve" \
  --provider "$RELEASE/lib/libinkleberry_backend.so.1" --model "$MODEL" \
  --source-revision "$RC_REVISION" --gpu "$GPU" \
  --steps 128 --seed 5091 --output "$EVIDENCE/persistent-http"
```

Archive-based source trees additionally require their captured
`--source-manifest`; see `tools/qualification_source.py`. Verify that qualifier
launch copies have the same server/provider hashes as the installed archive. Keep
raw wire/lifecycle receipts and rerun the independent mixed-workload grader.
Confirm temporary key files are removed and exclude credentials when archiving
evidence.
Native golden-token and lifecycle consumers complement HTTP tests; record their
linked provider and exact sources, rather than treating compilation as execution.

## Recover, upgrade and roll back

Run the existing [isolated service drill](serving-package.md#isolated-recovery-qualification)
through the GPU guard. Supply the candidate's trusted sums digest and, when
available, a separately verified `--previous-release` and
`--previous-sums-sha256`. It verifies both release inventories before starting.
The two-release drill requires candidate crash recovery after upgrade and verifies
which release executable is running at every readiness checkpoint.

Retain the same model, configuration and deterministic probe across the pair.
Refuse incompatible templates/configuration; do not modify shared units to force
an upgrade. The drill must prove automatic process recovery, checksum refusal,
failed-start rollback, candidate activation, explicit rollback, clean stop/start
and complete cleanup. Activation has a cold-start maintenance interval.

Keep artifact and qualifier source revisions distinct if a newer reviewed
controller tests an older immutable package. The dated candidate receipt records
this explicitly. Do not silently replace a binary or update its identity in an
existing receipt.

## Closing the single-stream milestone

A passing candidate can close the single-user, single-stream execution/serving
milestone for its recorded RTX configuration. Maintain its regressions, proof
source mappings and artifact receipts during later changes. This is completion of
a defined implementation scope, not a promise that maintenance ends.

Batch decode is a separate, implemented candidate scope. Its explicit grouped-MMA
profile has independent numerical qualification rather than inheriting legacy
singleton token goldens. B=2 HTTP serving, lane refill and bounded prompt slices
have scoped RTX evidence; current endurance and immutable-artifact release gates
remain open. Follow the [Mini candidate checklist](mini-release-checklist.md) and
[release-readiness matrix](release-readiness.md). Keep scheduling outside model
mathematics and the replaceable HTTP transport.
