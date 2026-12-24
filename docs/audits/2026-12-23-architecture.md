# Architecture after C16

Review of clean main `f10453fbbb994de1fd6cd7efb64d66f8ad8eb8a2`, 23 December 2026.
See the [C review](2026-12-23-c-audit.md) and [axis traces and build evidence](2026-12-23-axis-audit.md).

**Decision. Continue architecture work before implementing another model.**
A separately built provider can already implement the public table. A new
stateful provider that reuses the common lifecycle still has to understand
Inkling internals. Prove that path with a second, deliberately different
fixture before moving a real checkpoint into it. No assumptions about Nano or
Flash architecture, weights, precision, tokenization or hardware enter this plan.

## What changes when a model changes?

| Boundary | Current owner and dependency | Decision |
| --- | --- | --- |
| Binary interface | `include/ifn_infer.h`, versioned records, opaque handles and negotiated extension tables. CPU has a separate implementation in `src/infer/cpu`. | Keep ABI v1. Use CPU as an independent consumer of the contract. Avoid forcing every provider into one implementation. |
| Handle ownership | `infer_lifecycle.c` allocates and attaches handles, counts children and supports provider cleanup. Small prefixes larger objects with the common structs. Those structs still contain Mini state. | Extract private base records. Retain allocator, parent, budget, state, exclusion and child count in the base. Keep mappings, workspaces, device IDs and cache policy with their owner. |
| Request execution | `infer_executor.h` hides the engine from a synchronous generator. `infer_request.c` owns the session gate, callbacks, cancellation seal and publication. | Preserve one implementation of those transitions. Give a generator access to its prepared provider state without exposing handle layouts. |
| Input and output | The raw path takes a vocabulary size. Text, chat, vision, streaming and profile selection still meet inside request construction. Both server profiles select `ifn_serve_inkling`. | Separate owned input preparation and token-to-output conversion. Test a different token domain, EOS convention and renderer. Keep optional capabilities absent until implemented. |
| Checkpoint and identity | `safetensors.c` reads containers. `inkling.c`, `weights_recipe.c`, and `small/mapped.c` bind different roles and storage. Mini's source path and three expected hashes are concrete. | Share byte spans, checked extents and mapping lifetime. Let each binder define inventory, semantics and verification. Avoid deriving shape or packing from a model name. |
| Execution and math | `mini_schedule.h` maps visits to physical layers. Mini CPU and CUDA share visits. Small owns its worker and plan. CPU operators and device resources have narrower interfaces than the forward pass. | Preserve specialized schedules and direct kernels. Extract an operation only after two implementations demonstrate matching layout, rounding and ownership. |
| Memory and device | Mini owns a session lease and graph state. Small owns two devices, shared weights, separate histories and pinned staging. | Keep budgets independent. Preserve process isolation, sticky failures and retryable destruction. A new provider must price its own persistent, per-request and temporary allocations. |
| Serving and process | `serve_options.c` selects static profiles. `serve.c` binds a worker. Core owns admission and retirement. HTTP owns parsing and framing. Keel owns network operations. | Keep process replacement for model switches. Move residual sampling limits to explicit policy. No runtime registry or scheduler rewrite is required. |
| Distribution | `config/sources.mk`, generated embedding files, package allowlist, ABI exports and installed tests have distinct consumers. | Add a minimal build test to complement functional conformance. Keep experimental providers outside Mini release artifacts. |

## Acceptance plan in dependency order

1. **C17 — stateful lifecycle conformance.** First add a fixture with two
   independently allocated models and distinct private state. Prepare only
   one active session at a time. Exercise create, plan, prepare, run, cancel,
   reset, failed cleanup, retry and close through a table. Prove that state
   survives between requests while prompt and callback data do not. Inject
   allocation failures and test a poisoned sibling. Move Mini fields to a
   private owner incrementally, using Small's first-member pattern where useful.
   Pass with no direct READY writes in the client and no new public symbols.
2. **C18 — independent input and output policy.** Split raw validation from
   Inkling encoding and rendering. Replace HTTP's vocabulary ceiling with a
   configured policy and keep provider validation authoritative. Use two
   different test vocabularies, boundary IDs, optional stops and unsupported
   features. Require matching direct and HTTP decisions, preserved Mini text
   bytes and unchanged Small limits. Test that the minimal provider links
   without Inkling tokenizer, vision or native engine objects.
3. **C19 — independent artifact and resource plan.** Use a tiny synthetic
   tensor inventory with a different shape and ownership lifetime. Bind by role,
   reject missing or inconsistent tensors before upload, check exact budgets
   and one-byte-short failures, then prove reverse cleanup after partial
   preparation. Keep the fixture out of the production package.
4. **C20 — composition rehearsal.** Select the fixture at startup through the
   existing profile mechanism. Exercise load failure, identity mismatch,
   cancellation, slow output, drain and replacement. Verify the installed C
   and C++ clients, generated distribution, archive membership and Linux CI.
   Requalify Mini and Small on reserved hardware for any changed execution or
   GPU lifetime path.

The immediate independent build follow-up is AX1. Keep event-backend test
directories distinct until selection participates in rebuilds. Do not mix
that correction with handle extraction. Reassess after C17 before committing
to later splits. The point at which to start model work is a complete
stateful provider round trip plus an independently verified target contract.
