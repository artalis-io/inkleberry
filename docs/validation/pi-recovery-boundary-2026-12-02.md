# Pi recovery-loop boundary investigation

## Scope

Investigate the failing `failure-recovery` workflow from the 2 December selective
precision qualification, without changing kernels, sampling, defaults, tool
schemas or the frozen Pi suite. Cancellation/resume remains a separate problem.

## Trace audit

The three original agent trajectories each contain six model requests. Every
successive request preserves its earlier message prefix. All tool-result IDs pair
with the correct assistant calls; supplied result text byte-matches the actual
Pi execution events. Thus the repeated read is not explained by a missing source
observation, call-ID mismatch or a rewritten history in these captures.

The native trajectory is:

1. List files and read package.json.
2. Attempt the nonexistent `verify` script and list source/test files.
3. Read both `src/math.js` and the existing tests. The function visibly returns
   `a + b`; tests require multiplication, including negative numbers.
4. Read `src/math.js` alone.
5. Read the same file again, with unchanged bytes.
6. Request the same read a third time; the existing repeated-tool guard terminates
   the workflow.

All executed tools are bash calls. No edit occurs, so the planned post-edit fault
injection is never reached. This is a failure to progress to the repair, not
observed failure to recover from the injected bad edit. The original qualification
failure remains a failure; this analysis does not relax its oracle.

Five tool results are delivered to the sixth model request. The sixth execution
then triggers the guard and no seventh model request is made. That final result
not being sent to another generation is expected termination, not a dropped result.

## Controlled replay

Freeze two exact native-captured request bodies, with their original tools, IDs,
message contents and 1024-token output budget:

- Zero-based request 3: immediately after the source and tests have been supplied,
  before the first standalone redundant source read.
- Zero-based request 5: after two identical standalone reads, before the next read
  triggers the loop guard.

Run those same inputs twice under each of native NVFP4, NVFP4 replay and selective
first-projection BF16, using the existing diagnostic provider and unchanged public
HTTP server. No generated tools are executed in the replay. Run two independent
fresh-cache HF reference generations for each input, with native C serving-token
IDs independently checked against the checkpoint's official chat template.

The HF reference is pinned to Transformers
`b62646bbda836d467060b7e3d64028202079b77d`, using the existing isolated dependency
environment and original offline checkpoint. It officially expands the quantized
checkpoint to BF16, uses BF16 KV and eager attention/experts. It is an independent
behavioral reference, not quantization-matched native arithmetic or a speed
comparison. Missing/unexpected/mismatched model keys must be empty. No model or
reference package is downloaded or modified.

## Evidence location

The exact input bodies, executed collectors, raw HTTP captures, native close
receipts, HF input/output IDs, first-step logits and per-step top-ten logits are
external at `core:/data/scratch/ifn-pi-recovery-boundary-20261202`, with a matching
local directory under `/Users/mark/artalis.io/data`. No credentials or model bytes
are checked into Git. The source of the native binaries remains the pinned
`9afae3bb9f582faad0e10abac3cb46f934f657c2` qualification archive; this branch only
records analysis. The GPU guard admits only the approved second RTX PRO 6000.

The existing [older HF probe](pi-hf-reference-2026-11-30.md) already reproduced a
repeated-read decision on an older captured history. This experiment extends the
evidence to the newer capture and its earlier boundary; it does not relabel old
measurements as a fresh run.

## Executed result

| Backend | After source/tests supplied | After two repeated reads |
| --- | --- | --- |
| Native NVFP4 | Same read, 2/2 | Same read, 2/2 |
| NVFP4 replay control | Same read, 2/2 | Same read, 2/2 |
| Selective first-projection BF16 | Same read, 2/2 | Same read, 2/2 |
| Independent HF BF16 reference | Same read, 2/2 | Same read, 2/2 |

Every response requests `bash` with `{"command":"cat src/math.js"}`.
All native responses end normally with `tool_calls`; all HF generations reach
natural EOS. None approaches the unchanged 1024-token limit. Native output counts
are 39 and 41; HF counts are 39 and 45. HF's later reasoning says “The file is
stable. Apply the fix.” but still requests the redundant read. HF repetitions have
identical full output IDs. Native repetitions match normalized responses and
usage. Native raw output IDs were not captured, so this does not assert
cross-backend token or logit equality.

The native C adapter and official template agree on every prompt token ID for
both inputs. HF loads with no missing, unexpected or mismatched keys; the process
exits 0. Peak reported HF allocation is about 55.1 GB. Native diagnostic buffers
are released cleanly in all profiles. Post-run verification rehashes six model,
operand and binary artifacts with zero mismatches; the reference checkout remains
clean at the pinned revision. GPU1 returns to its initial 26 MiB display allocation,
with no compute process. These are diagnostic observations, not throughput claims.

The [machine-readable receipt](pi-recovery-boundary-2026-12-02.json) records input,
output, collector and artifact hashes, all native outcomes, HF normalized calls,
source identities, loading/cleanup evidence and the original execution audit.

## Disposition and regression coverage

No Inkleberry-specific parser, history-delivery or first-projection defect is
established at these boundaries. Keep kernels, precision defaults, serving code
and the original quality failure unchanged. Do not mask this with fabricated tool
results, silent task rewriting or an unlimited retry loop. This does not exclude
other engine defects or establish whole-model numerical equivalence.

The existing seven Pi reliability policy regressions pass, including the captured
third-unchanged-result guard, interleaved reads, canonical argument ordering and
legitimate rechecks after actual state changes. The 30 serving-tools tests also
pass; the additional exact-turn selector regression brings that group to 31.
It checks that replay preserves tools, history and original budgets, rejects invalid
or duplicate indices, and cannot mutate captured bodies. No redundant engine fix
or duplicate loop-guard implementation was added.

The next candidate intervention belongs in a separately qualified harness policy:
on a bounded, proven no-progress loop, surface an explicit actionable failure or
allow one visible corrective turn while preserving authentic history. Such a
policy must retain the original failed suite result, enforce an absolute budget,
and pass real repair/recovery tests before becoming a default. No automatic
recovery policy is introduced by this investigation. Cancellation/resume remains
separate.

## Replay selection

With a separately supervised private diagnostic HTTP worker, use the maintained
collector to select these exact turns without its usual token-budget ablations:

```sh
python3 tools/investigate_pi.py \
  --corpus /external/reliability/state/run \
  --recovery-turn 3 --recovery-turn 5 \
  --base-url http://127.0.0.1:18080/v1 \
  --key-file /external/private-key \
  --output /external/new-boundary-replay
python3 test/pi_investigation.py
node --test test/pi_reliability.mjs
```

This selects one response per boundary. The executed comparison used two responses
per boundary under each profile, with the same captured bodies. The checksummed
external native/HF collectors preserve the full executed procedure. Do not execute
model-proposed commands during this diagnostic or treat a correct read response
as a successful coding task.
