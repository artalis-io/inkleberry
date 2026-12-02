# Verification maintenance resolutions

On 2 December 2026, the three findings from the
[coverage closeout](formal-closeout.md) were resolved. The original closeout and
its receipt remain historical observations; this addendum records the subsequent
authorized changes. No runtime, ABI, Keel, CUDA, proof model or numerical policy
changed. The suite remains sixteen scopes and 105 Lean theorems.

## R1: formal CI is required

`main` now requires the existing `cancellation` check from the same GitHub Actions
publisher as the other required checks. The original GCC host, Clang host,
sanitizers, lint and thread-sanitizer requirements remain. Strict up-to-date
checking, administrator enforcement and all unrelated protection fields were
reread and verified unchanged. No workflow/job was renamed.

The controller used the scoped
[status-check protection API](https://docs.github.com/en/rest/branches/branch-protection#update-status-check-protection),
adding only the existing formal check with its observed publisher ID. No new
credentials or settings-management framework were introduced. The before/after
comparison is recorded in the [maintenance receipt](validation/formal-maintenance-2026-12-02.json).

## R2: mutant compiler flags are forwarded

`test/formal_retirement.py` and `test/formal_notification.py` accept `--flags`,
parse it with `shlex`, and supply the resulting arguments to each actual compile/
link command. Make passes both `CFLAGS` and `LDFLAGS`, including sanitizer flags.
The existing named fault oracles are unchanged: variants must still compile,
execute successfully and fail the intended independent policy check.

`test/formal_tooling.py` checks the actual Make commands and launches both suites
through a compiler wrapper whose path contains spaces. The wrapper requires all
forwarded flags, including a quoted macro containing spaces, then invokes the real
compiler for the baseline and both mutants. Omitting the flag argument must fail
the plumbing check. This negative plumbing control is not counted as detection of
a C policy mutant. The same regression runs under host and HTTP sanitizer targets.

## R3: proof outputs no longer collide

The thirteen colliding runner defaults now end in `-proof`; C executable paths
are unchanged. The other three already-disjoint defaults remain unchanged.
`IFN_FORMAL_OUTPUT` and explicit `--output` overrides retain their behavior, with
the command-line option taking precedence. Existing directories are still rejected;
no automatic deletion or overwrite was added.

The CLI regression checks all sixteen runners in disposable directories, preserves
the driver bytes, exercises both overrides, and requires a repeated default run
to fail. External proof execution is replaced only in that isolated path-selection
unit test. A separate complete retirement Lean/TLC run exercised the real new
default; a second invocation refused the existing output without changing it.

## Reproduction and evidence

```sh
make formal-tooling-check
python3 test/formal_tooling.py --cc clang \
  --flags='-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all'
python3 test/formal_tooling.py --cc clang --flags='-O1 -g -fsanitize=thread'
```

For a complete proof, the existing explicit fresh `IFN_FORMAL_OUTPUT` commands
remain valid. Without that override, `make formal-retirement-check` now writes
`.build/formal-retirement-proof`, separate from `.build/formal-retirement`.
Proof tool versions/checksums and source-drift guards remain unchanged.

Local focused checks include normal, ASan/UBSan and TSan real-compiler regressions,
a full default-path retirement proof, and evidence-reuse rejection. The normal
host, packaging and required CI suites retain the broader checks. No new GPU run
is claimed or needed for these tooling-only changes.
