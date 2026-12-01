# Physical project layout reconciliation — 2026-12-01

The production source tree is physically grouped by ownership, and production
server files move out of embedding examples:

```text
apps/serve/              production server, options and bounded log sink
examples/                embedding and inspection examples
src/core/                allocation/error foundation, JSON and SHA-256
src/platform/            clocks and file mapping
src/model/               inputs, tokenizer/chat/streaming, geometry/weight policy
src/engine/              execution, sampling, lookup and prefix state
src/infer/               provider implementation and export maps
src/cuda/                maintained checked native adapters (stays in place)
src/serving/             lifecycle/protocol/tools/transports (stays in place)
src/cuda_abi.h           unchanged generated bridge declaration
```

This supersedes the earlier navigation-only description in PR #48. The public
installed headers, ABI, CLI/environment options, targets and artifact basenames
remain unchanged. Source/build/package, formatting and audit references follow the
new paths; no duplicate forwarding source files are retained. Run `make clean`
when updating an existing checkout to remove old generated `.d` prerequisites.

## Equivalence evidence

Compared with `d82ae078f7b76981103b898babc4531e04465f5d`:

- **55/55 moved files retain identical contents** (Git exact renames). Their old/new
  paths and shared SHA256 values are in the [JSON receipt](project-layout-2026-12-01.json).
- Generated public `dist/ifn.h` is byte-identical. Regenerated `dist/ifn.c` differs
  only in its recorded source-path comments; static namespaces and header order
  are preserved.
- Compiling both old/new generated C inputs through stdin with the same compiler
  and `-O2 -std=c11 -Idist` produces identical object bytes, both for ordinary host
  code and with `-DIFN_ENABLE_CUDA` (the complete C host). This does not execute
  kernels or establish GPU performance.
- All kernel files, vendor files/pins, ABI schema and public headers are unchanged.
  Three maintained native adapters change relative private-header includes only;
  their numerical bodies are unchanged.
- Canonical C basenames remain unique; Make fails closed on a duplicate instead
  of silently selecting the wrong VPATH source. Amalgamation rejects ambiguous
  nested private-header basenames. Audit traversal includes nested runtime C and
  preserves the separate serving boundary; regressions exercise both behaviors.

## Executed validation

Compiled input revision: `e14ee0cde308478a833be5b295b52dfb23700ce7` (full identity and archive hashes in JSON).
The evidence commit adds a supplemental duplicate-source-basename regression and
this report; it changes no runtime source.

Passed locally: clean full host/install/contract suite, lint, dependency/native
provenance checks, reference-free build, extracted source/embedding/runtime package
checks, full ASan/UBSan and modular/amalgamated fuzz smoke (3,000 iterations per
target). Six amalgamation/build regressions and ten audit-boundary regressions
passed. The first incremental build found stale old-path `.d` prerequisites; old
build products were preserved outside the checkout and all clean checks passed.

The relocation also exposed an overbroad maintained-path rewrite inside vendor
inventory entries. The existing pinned-dependency guard rejected it. Vendor paths
were restored and all original pin hashes retained; no dependency was refreshed.

On **edge**, in `C:/Users/Mark/inkleberry-layout-20261201`, both **MSVC** and
**clang-cl** passed `check install-check install-contract-check windows-sdk-check`.
Both also passed `CUDA_ARCH=120a windows-cuda-build-check`: compilation/linking,
PE hardening, exports, ctypes discovery and **76 prototypes / seven records / 72
C/C++ ABI layout checks**. NVCC 13.3.73 used MSVC as its CUDA host compiler in both
runs. The source archive SHA256 matched the controller. No GPU inference, Ampere
qualification, driver/toolchain installation or unrelated process termination ran.

The RTX endurance campaign continues independently on its original immutable
source. None of its historical receipts is rewritten to claim it measured this
new layout. New numerical/performance measurements were not run for this move.
CI status belongs to PR #48 and remains distinct from native runtime qualification.

Raw logs, Windows receipts, archive and object-equivalence checks stay outside Git
under `/Users/mark/artalis.io/data/ifn-project-layout-20261201`. See the
[project map](../project-structure.md) for the updated ownership/build contract.
