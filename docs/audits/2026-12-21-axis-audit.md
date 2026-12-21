# Model assembly and backend audit

Scope is the C4–C5 changes from `3ba1342` through `c6b8539`.
This review applies the Jev Bush axis checklist to Inkleberry's execution
boundaries. Serving, transport, MCP and supervisor policy are unchanged
and outside this review.

## Execution paths

- Mini CPU binds borrowed tensors in `ifn_cpu_model_bind`.
  `ifn_cpu_token_forward` resolves a visit, then `ifn_cpu_layer_advance`
  reads weights by physical layer and state by visit. `ifn_cpu_moe`
  chooses the Mini dimensions and calls `ifn_cpu_expert_project`.
  The caller supplies the CPU profile and scratch.
- Mini CUDA builds the same visit sequence in `ifn_ar_schedule` at session
  preparation. `engine_forward_phases.h` and `engine_prefill.c` retain
  direct launches, existing stream dependencies and the pass restart after
  layer 5. The first tail visit is 42.
- Small's experimental host composes its own projections and attention.
  `experimental/small/link.sh` links the shared operators, attention,
  weight decoding and SIMD selection. Mini's decoder, text readout and
  checkpoint binder are absent from this CPU source list. The pilot still
  uses the common library's host source group.

## Findings and checks

The old CPU and GPU visit calculations could drift independently.
The schedule now has one owner. The 48-entry test in `test/engine.c`
retains independent expectations. Mini's previous CPU decoder header
exposed checkpoint bindings to Small through shared math. Splitting
`operators.h` and `attention.h` removed that dependency. The attention
adapter remains intentionally specialized for two compatible layouts.

The lexical audit now includes experimental CUDA and C++ headers.
Mutation tests cover forbidden includes in shared operators and imports
of CPU internals from experimental CUDA. Computed includes, indirect
dispatch and numerical equivalence need independent tests. See the
[C review and qualification record](2026-12-21-c-audit.md).
