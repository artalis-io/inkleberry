# Project structure and ownership

The library, execution provider, serving stack and qualification harnesses have
different responsibilities. Keep these axes separate; organizing files must not
change kernel mathematics, model policy or public ownership contracts.

Start with [model boundaries](design/model-boundaries.md#provider-owned-handles-after-c20)
for shared handle ownership. The [startup profile table](../apps/serve/serve_profiles.c)
maps each CLI profile to an alias and supported policies. Small splits
[paired text](performance/small-decode/provider-refill.md) and
[singleton vision](design/small-vision-contract.md#s-v3-singleton-provider)
across separate provider builds.

## Repository map

| Path | Owns | Boundary |
| --- | --- | --- |
| `include/ifn*.h` | Public host, model, engine and versioned provider contracts | Installed C interface; no network or private CUDA types. |
| `include/serving/` | Optional lifecycle, HTTP, transport and model-tool contracts | Separate from the inference ABI and base amalgamation. |
| `src/core/` | Allocation/error foundations, JSON and SHA-256 | Shared host mechanisms, independent of HTTP. |
| `src/platform/` | POSIX/Windows mapping and clocks | OS calls stay behind the existing host interfaces. |
| `src/model/` | Checkpoint loading, tokenizer/chat/streaming, geometry and weight policy | Existing host source group and representation policy are preserved. |
| `src/cpu/` | Scalar, AVX2 and NEON primitives, shared attention adapters and Mini decoder assembly | Keep [operators and checkpoint bindings](design/model-boundaries.md#model-assembly-and-backend-operators) separate. |
| `src/infer/` | Opaque model/session/request provider facade | Explicit lifetime, status, cancellation, capabilities and budgets. |
| `src/engine/`, `src/cuda/` | Native execution state and checked GPU/resource adapters | No HTTP, CLI environment policy, evaluation or service supervision. |
| `cuda/` | Native CUDA C++ kernels and implementation bridge | Pinned mathematical provenance; C++ here is intentional. |
| `experimental/small/` | Linux dual-GPU worker, staging and device implementations | [Explicit pilot builds](../experimental/small/README.md) stay outside Mini packages. |
| `src/serving/core.c` | Admission, queueing, cancellation, copied output and retirement | Uses the public inference vtable, not private engine/CUDA internals. |
| `src/serving/http/` | HTTP validation, protocol, JSON/SSE and lifecycle coordination | Uses generic transport/model-tool interfaces. |
| `src/serving/media/` | Inline image validation and decoding | Provider requests receive typed pixels and spans. |
| `src/serving/tools/` | Inkling-specific tool templating/projection adapter | Not the repository's developer `tools/`; no network or scheduling ownership. |
| `src/serving/transports/keel/` | Concrete network implementation | Keel concepts stop at this adapter. |
| `cli/` | Thin host/native command-line clients | No second inference implementation. |
| `examples/` | Embedding, inspection and HTTP/SSE examples | Thin public-library or public-HTTP consumers. |
| `apps/serve/` | Production serving composition root, options and log sink | Owns application threads/configuration/supervision glue; not part of the inference library. |
| `deploy/` | Opt-in unit, configuration and activation/rollback helper | No drivers, host provisioning, model files or credentials. |
| `config/` | Canonical sources, dependency provenance, namespace and package inventories | `sources.mk` defines membership; `package.json` defines archive inputs. |
| `mk/` | Shared Make policy and qualification/diagnostic build rules | Root Make remains the entry point; no parallel build system. |
| `abi/` | Internal CUDA bridge schema and generation inputs | Generated declarations are verified, not hand-edited. |
| `dist/` | Generated two-file embedding distribution | Regenerate from canonical modules; not a second source of truth. |
| `test/`, `fuzz/` | Contract, fault, parser, concurrency and qualification-grader regressions | Doubles cannot qualify GPU output; model-backed clients run explicitly. |
| `tools/` | Developer generators, guards, packaging and qualification controllers | See [tool ownership](../tools/README.md); no runtime dependency on Python. |
| `eval/` | Optional installed-ABI task assessment/tool-use stack | Independent Make/CI/data policies; deliberately excluded from production packages. |
| `scripts/` | Toolchain environment entry points | Does not install a toolchain or alter host identity. |
| `vendor/` | Reviewed pinned dependencies | No local Keel changes or duplicated upstream build graph. |
| `docs/`, `reference/` | Current contracts/evidence; historical provenance/design notes | Neither is executable proof; no retired implementation is needed to build. |

```mermaid
flowchart TD
  app[Serving composition root] --> http[Generic HTTP coordinator]
  http --> lifecycle[Lifecycle and scheduling]
  lifecycle --> abi[Public inference vtable]
  abi --> provider[Native provider and engine]
  provider --> cuda[Checked CUDA bridge and kernels]
  http --> transport[Generic transport vtable]
  transport --> keel[Keel implementation]
  http --> tools[Model-tool vtable]
  tools --> inkling[Inkling tool adapter]
```

Arrows indicate dependency direction. The concrete transport is selected at the
composition root. Neither engine nor provider owns HTTP or the application worker.
Model-tool behavior and network implementation remain independent of scheduling.

## Build and evidence reconciliation

- Root `Makefile` owns existing build/install/check commands and production rules.
- `config/sources.mk` is the canonical source grouping consumed by modular and
  amalgamated builds; do not create another source inventory in a new directory.
- `mk/toolchain.mk` and `mk/cuda-profile.mk` own compiler/platform and target policy.
- `mk/qualification.mk` contains the existing qualification/diagnostic target
  recipes, included at the same Make position. Public targets, object/artifact
  basenames and numerical compiler flags are preserved; source paths and private
  header search paths follow the relocated modules. Some qualify/diagnostic objects are still compiled by `check`;
  GPU execution remains explicit and guarded.
- `config/package.json` must include required Make fragments and maintained source
  guides. `eval/` remains excluded; repository-only evidence uses repository links.
- Tests are named beside their existing contracts. Keep public commands and dated
  historical evidence stable; moving every `test/` or `tools/` file by category would
  add path churn without strengthening the runtime boundary.

Build products such as `.build/`, root binaries/libraries and macOS debug bundles
are ignored generated outputs, not maintained source modules. Do not commit them
or remove user artifacts as part of a structure cleanup. Models, raw evidence,
credentials and workload state are external inputs/outputs.

## Documentation roles

[The documentation index](README.md) is the entry point. Current contracts and
reproduction instructions live under `docs/`; proposals under `docs/design/`;
audits under `docs/audits/`; dated results under `docs/validation/`. The
[readiness matrix](release-readiness.md) joins evidence across those locations.
An old failure remains in its receipt even when a later policy resolves it.
Do not convert CPU/mock CI into model qualification or a running soak into a pass.

This reconciliation is deliberately mechanical. It does not rename ABI symbols,
change numerical module contents, alter dependencies or redesign the serving architecture.
An experiment's remote pinned source remains immutable while local organization
work proceeds in a separate checkout.

## Updating an existing checkout

Run `make clean` before building after the layout transition: old generated `.d`
files can refer to removed source paths. Public Make commands, installed headers,
ABI symbols, model formats and executable names are unchanged. No forwarding
source copies or alternate build system are retained. The generated bridge stays
at `src/cuda_abi.h` because its schema/output contract is independent of this move.

Private header discovery follows the canonical source directories and preserves
basename ordering in amalgamation. Duplicate private header basenames are rejected;
the build also rejects duplicate canonical native C basenames rather than allowing
VPATH to select the wrong file. Audits traverse nested runtime C while keeping the
separate serving audit boundary. CUDA/vendor source files remain in place.

The [physical layout validation receipt](validation/project-layout-2026-12-01.md)
records exact file/object equivalence and platform/build checks.

## Client and gateway integration

`examples/http/` contains public, dependency-free HTTP/SSE consumer examples.
`apps/serve/serve_tokenizer.*` composes verified public CPU tokenizer/chat APIs,
with distinct loop/worker scratch. `src/serving/http/` owns only the count route
and injected callback contract; no model template or transport implementation
moves there. Gateway compatibility lives in `tools/qualify_gateway.py`, reads
a separately reviewed external gateway script and writes external receipts.
The existing pinned `tools/pi/` client and its qualifier remain the real agent
compatibility boundary; they are not linked into serving. Operator recipes stay
in `docs/serving-operations.md`. Native batching/speculation promotion belongs
to `src/engine/` and `src/infer/`, never an HTTP helper or client example.
