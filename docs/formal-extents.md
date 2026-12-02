# Artifact extent arithmetic and admission verification

The safetensors parser validates header length, every shape-product prefix,
dtype byte width, relative offsets, aggregate payload coverage and non-overlap
before publishing an owned handle. Borrowed data spans come only from that
validated metadata. Rejected input leaves the output NULL and releases private
allocations. This milestone verifies that reader boundary; CUDA uploads, model
role compatibility and kernel numerical behavior retain their separate checks.

## Reproduction

```sh
make formal-extents-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java IFN_TLA_JAR=/path/to/tla2tools.jar \
  IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-extents-check
```

Proof tools reuse `formal/cancellation/tools.json` pins. Ordinary host and HTTP
ASan/UBSan/TSan checks retain actual C/source/mutation tests; CI additionally runs
Lean and TLC. Source packages and reference-free builds retain the same checks.
Raw proof logs and a summary are written only to a fresh external output directory.

## Evidence

- **98 actual checked-arithmetic cases:** addition/multiplication across zero,
  one, two, half-word and maximum-word boundaries. Failure must leave the size
  output unchanged. Canonical `foundation.c` supplies the arithmetic.
- **960 real reader inputs:** five dtype choices, twelve shape cases and sixteen
  two-tensor layouts. They include scalar/zero extents, valid nonzero offsets,
  exact ends, overlap, holes, reversed/huge offsets, byte-width overflow, excessive
  rank and overflowing intermediate products followed by zero. A later zero does
  not repair an earlier rejected overflow; the existing behavior is preserved.
- **15 header boundaries:** truncated prefixes, empty directory, short/oversized
  declarations and maximum header/word values. Actual public memory admission
  supplies status, output clearing and cleanup observations.
- **Bounded publication:** successful inputs are queried through public find/data
  APIs and compared with the fixture's exact payload location and bytes. Rejected
  calls must publish no handle; tracked allocations must return to zero. A safety
  guard avoids evaluating an invalid span in deliberately broken parser variants;
  unexpected admission remains independently observable and fails the oracle.
- **Real memory/mapped schedules:** valid access, invalid indices, missing-file mapping failure, allocation
  failures at both private allocation sites, overlap rejection and close. A narrow
  test-only wrapper observes the real map-close call. After a successful open,
  unmap occurs before metadata free; creation failure frees partial metadata before
  the caller unmaps. C assertions pin both orders. No production hook is added.
- **Lean:** complete exported domains and independent arithmetic, admission,
  publication and header propositions. General natural-number proofs establish
  checked multiplication bounds, bounded prefix products, header addition and
  base+offset+length bounds. Five finite proofs have no axioms; general arithmetic
  uses standard Lean `propext`/`Quot.sound` dependencies, printed and checked.
  All 960 artifact rows are checked in fifteen proof batches of 64, keeping kernel
  reduction depth bounded; independent coverage still requires the entire domain.
  The runner uses a 2 MiB Lean thread stack on every platform. This corrects the
  Linux stack overflow from the original flat proof without dropping cases,
  replacing kernel checking or adding assumptions. Removing a critical C row must fail coverage.
- **TLC:** memory/mapped admission, partial allocation, header/range validation,
  aggregate accounting, overlap checks, publication, exclusive close and cleanup
  are separate actions. Correct finite configurations check safety and conditional
  progress. Broken range validation, premature publication, overlap acceptance and
  owner teardown fail named invariants with ordered traces. Witnesses require
  publication, partial allocation, failure and unmap.
- **Nine compiled negatives:** unchecked add/multiply, ignored shape/item product
  overflow, omitted offset/remaining-space checks, overlap/coverage acceptance and
  missing output clearing must compile, execute and fail named independent oracles.
  Compiler failure, crash, sanitizer error and timeout do not count as detection.

The existing malformed-checkpoint corpus, parser fuzzing and model-role tests stay
in the normal regression suite. They cover separate lexical/format/role contracts;
this work reuses checked arithmetic and public admission instead of adding a parser.

## Mapping, scope and review

Whole canonical files and contracts are pinned in
`formal/extents/source-map.json`. Regeneration does not refresh hashes; source
changes require manual model/mapping review. Exported word-size qualification is
64-bit Linux/macOS host arithmetic; Windows serving/mapping and 32-bit behavior do
not inherit it. The general Lean arithmetic is mathematical and independent of a
particular word size, conditional on its stated checks and bounds.

TLA uses two-tensor finite layouts and returning allocator/map callbacks. Checked
shape and width calculations are a separate Lean/C obligation, not a second tensor
implementation inside TLA. The caller retains immutable live backing bytes and
exclusive close ownership; borrowed views cannot be used after close. The map
wrapper records correct calls to the existing platform adapter, not a proof of OS
unmap internals or recovery from externally truncated files. No whole C/compiler,
GPU upload, numerical-quality or throughput claim follows from these host proofs.

Five-question self-review: checked prefixes and subtraction bounds prevent
wrapped extents; zero/scalar/unknown dtype and exact-end cases have explicit rules;
failed admission cannot publish partial state or retain private allocations;
publication and both cleanup orders match real C, with independently detected
mutants and full domains; the existing reader remains the only runtime policy
owner. No production code, ABI, Keel, kernels or defaults changed.
