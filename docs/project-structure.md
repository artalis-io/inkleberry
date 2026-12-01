# Project structure and ownership

The library, execution provider, serving stack and qualification harnesses have
different responsibilities. Keep these axes separate; organizing files must not
change kernel mathematics, model policy or public ownership contracts.

## Repository map

| Path | Owns | Boundary |
| --- | --- | --- |
| `include/ifn*.h` | Public host, model, engine and versioned provider contracts | Installed C interface; no network or private CUDA types. |
| `include/serving/` | Optional lifecycle, HTTP, transport and model-tool contracts | Separate from the inference ABI and base amalgamation. |
| `src/host_*`, foundation/readers/tokenizer/chat/weights modules | Host portability, inputs, model roles and representation policy | OS details stay behind host helpers; model/quant policy is not HTTP policy. |
| `src/infer*` | Opaque model/session/request provider facade | Explicit lifetime, status, cancellation, capabilities and budgets. |
| `src/engine*`, `src/gpu_cuda.c`, `src/cuda/` | Native execution state and checked GPU/resource adapters | No HTTP, CLI environment policy, evaluation or service supervision. |
| `cuda/` | Native CUDA C++ kernels and implementation bridge | Pinned mathematical provenance; C++ here is intentional. |
| `src/serving/core.c` | Admission, queueing, cancellation, copied output and retirement | Uses the public inference vtable, not private engine/CUDA internals. |
| `src/serving/http/` | HTTP validation, protocol, JSON/SSE and lifecycle coordination | Uses generic transport/model-tool interfaces. |
| `src/serving/tools/` | Inkling-specific tool templating/projection adapter | Not the repository's developer `tools/`; no network or scheduling ownership. |
| `src/serving/transports/keel/` | Concrete network implementation | Keel concepts stop at this adapter. |
| `cli/` | Thin host/native command-line clients | No second inference implementation. |
| `examples/` | Embedding examples **and the production serving composition root** | `serve.c`, options and log sink own threads/configuration/supervision glue. They are maintained package inputs, not disposable demo code. |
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
  recipes, included at the same Make position. Target names, flags and file paths
  are preserved. Some qualify/diagnostic objects are still compiled by `check`;
  GPU execution remains explicit and guarded.
- `config/package.json` must include required Make fragments and maintained source
  guides. `eval/` remains excluded; repository-only evidence uses repository links.
- Tests are named beside their existing contracts. Keep source paths and dated
  historical links stable; moving every `test/` or `tools/` file by category would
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
move numerical modules, alter dependencies or redesign the serving architecture.
An experiment's remote pinned source remains immutable while local organization
work proceeds in a separate checkout.
