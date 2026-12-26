# Model and arithmetic boundaries

Control tree for C0–C3: `94bb3fd650c6b7447247b88188c7405666579457`.
[Mini measurements](../../README.md#measured-performance) and the
[Small pilot](../performance/small-decode/small-pilot.md) describe their
own artifacts. Rebuild the control in the same environment as each candidate.

| Decision | Owner | Invariant |
| --- | --- | --- |
| Tensor names, shape and layer visits | Model | Independent Mini and Small dimensions and history sizes |
| Checkpoint and layer format | Model | Explicit layer cutoff and scale metadata |
| Block layout | Quantization | Bytes and block extents depend on format only |
| Accumulation, reduction order and precision | Numerical profile | Keep FP32 controls and both [accelerated requirements](../performance/small-decode/accelerated-numerical-contract.md) |
| Instruction selection | CPU or CUDA implementation | Preserve specialized compilation and launch geometry |
| Admission, cache and staging | Executor | Separate device, host and pinned budgets, including both histories |
| Model selection, request lifecycle | CLI and provider ABI | Same API, one provider per process, HS replaces the worker |

## Control procedure

On core-1 with CUDA 13.5.37, build from a clean archive with no visible GPU.
Use the same compiler, build directory names, flags and library paths in both trees.

```sh
export CUDA_VISIBLE_DEVICES=
bash test/small_persistent/build.sh resident
bash test/small_persistent/provider.sh resident s2 pair-interleave 2
bash test/small_persistent/provider.sh resident s3 pair-interleave-start
sha256sum s2/lib/*.so s3/lib/*.so
```

For a changed artifact, compare ELF sections, exported symbols and device code.
Code identity can establish unchanged instructions. It cannot certify deployment
identity, service latency or numerical results on other hardware.

Keep the reference goldens, operator budgets, negative fixtures, ABI consumers
and constrained-stack tests. Compare performance in alternating matched trials
on reserved hardware. Investigate any change to memory, launches or allocation
count. Review median regressions above 1% for Mini singleton and prefill or
2% for Mini batching and Small, accounting for repeat variability. Requalify
changed execution on the relevant targets before promotion. Repeat endurance
when ownership, cleanup, asynchronous reuse or scheduling changes.

## Adding a model after C3

Start with a model-owned geometry header, checkpoint tensor map and storage
policy. Mini uses the `src/model/mini_*.h` headers. Small keeps its equivalents
in `src/model/small/`. The NVFP4 layer cutoffs are 20 and 40 respectively.
Only the physical packing constants belong in `src/core/quant_blocks.h`.
Mini's optional weight conversions are separate from the on-disk layout.
Small's accelerated arithmetic remains subject to its own numerical contract.

Keep capacities in the model's resource plan. Reuse shared CPU attention
only for compatible head, relative-position, KV and window dimensions.
The existing entry points have independent scratch sizes. Add a specialized
entry point if another shape requires one. Preserve fixed CUDA specialization
and check its assumptions at compile time. No runtime registry is required.

Run `make audit-boundary-check` for direct include rules and their negative
fixtures. The check covers model-specific headers, shared block definitions
and the experimental pilot's build inputs. It does not resolve macro-generated
includes or prove properties of indirect dependencies.

## C12 checkpoint storage and binding

The [tensor binder](../../src/model/tensor_binding.h) resolves a required
name in a caller-selected set of parsed, immutable files. Mini passes one
source at a time so its main and draft namespaces stay independent. Small
passes all 24 pinned shards. Matching names in two of those shards are
ambiguous even if their bytes agree. Each successful binding borrows the
descriptor and payload from one owner. The loader must keep that owner
open until the final consumer releases it.

The file reader checks physical byte coverage before binding. Model code
supplies role names, dtype, rank and dimensions. Small checks its dense
weights, dynamic and static taps, residual queries, expert banks and
companion tensors before publishing the mapping. Optional operands follow
the model schedule. File identity checks and handling of extra keys remain
model policy.

The [expert storage plan](../../src/core/expert_storage.h) takes an explicit
encoding and logical dimensions. It checks whole blocks per row and returns
packed column counts, per-expert strides and complete bank extents. A U8
tensor can hold NVFP4 weights or MXFP8 scales. The dtype alone cannot select
an encoding. Mini plans a separate destination when converting MXFP8 to
NVFP4 for execution.

The parser still limits each file to 2,048 tensors and a 16 MiB header.
Larger shards need a separately bounded parser and resource tests. C12
adds no new quantization format or public ABI.

## C0–C3 qualification

Candidate `2e6c3c76d4018f8962feec231bd005540382b12d` against the control
above. The final change after the candidate archive was created added only
two Python audit checks and their fixtures. The signed tree includes both.

For the candidate, replace the three control build commands with

```sh
bash experimental/small/build.sh resident s2 throughput
bash experimental/small/build.sh interactive s3 interactive
```

The throughput build also succeeded with both `test/` and `docs/` absent.
The historical research build still uses its own generator. The pilot has
no runtime dependency on that generator.

On core-1, the rebuilt control and candidate produced the following matching
SHA-256 digests. These are comparison identities for this build environment.
Keep the deployment pins in the pilot runbook unchanged.

| Artifact | SHA-256 |
| --- | --- |
| Small throughput provider | `6bb983b48af5f4a00d4d2ef0a709b969a2b15255a38c0b3f5330e45b8bfc4bd3` |
| Small interactive provider | `2b2647b110af00ec52e0d3abb6741fc7978c0b193c787b8c2313b6b99494a9d6` |
| Small staging library | `f3dde51f7cd2f77430bd2a6162e8a9500e1cd8d222446eff8828a58ad02ea0b1` |
| Small frame normalized SASS | `cc3bbe4ccd2f2c77d7c25c8059fd943712ad3d1a828f6a97567fba2fd33a91e1` |
| Small persistent normalized SASS | `146ec1fa53acc0418c13d278e3a5accbc8948b987af92c9052facb4801e09cf7` |
| Mini CUDA backend normalized SASS | `2a43a78c23c4375c44d876ef764cd248656aa70319d26d2079b1579c5aae18ca` |

The Mini backend and Small frame and persistent libraries changed whole-file
hashes. Their host `.text` sections compared byte for byte. To compare GPU
instructions, normalize only NVCC's private namespace hash in disassembly.

```sh
cuobjdump -sass "$so" | sed -E 's/(_GLOBAL__N__)[a-f0-9]{8}_/\1ID_/g' | sha256sum
```

The same normalization also yielded matching `.rodata` for all three libraries.
Mini's exported backend symbols matched. The comparison covers generated
instructions and static data on this target. It does not imply identical
whole binaries on other CUDA toolchains.

### Regression coverage

- Clean macOS arm64 archive passed `lint audit-check`, `check install-check
  install-contract-check small-preflight small-admission-check` and
  `release-check`. An earlier extracted-package run timed out during
  `test_equal_deadline_timers_preserve_expiry_cause`. Three focused reruns
  (100 attempts each) and the clean rerun passed with unchanged assertions.
- Linux x86-64 passed `make -j3 sanitize`, `make fuzz-smoke amalgamation-fuzz-smoke`,
  both GCC and Clang Small protocol runs, the supervisor recovery checks
  and all 12 HTTP evidence tests. Clang 18 used the installed GCC 13
  C++ headers and runtime via `--gcc-install-dir=$(dirname $(g++ -print-libgcc-file-name))`
  for clang++ and the fuzz driver. Small preflight built and both admission
  suites passed. No system libraries were modified.
- One RTX PRO 6000 Blackwell Max-Q ran both Mini native consumers from
  [GPU validation](../build.md#gpu-validation) on checkpoint `c9d028302cd0`.
  Both returned 7, reused 846 prefix tokens and passed cancellation, cache
  isolation, streaming and replay checks. This was an ABI smoke test.
- On both RTX cards, run the [Small replay](../performance/small-decode/provider-interleave.md#reproduction)
  with the same held-out and repository-code fixtures, checkpoint `885d78bfca61`,
  and `bash test/small_persistent/qualify-provider.sh resident s2 qualification interleave 2`.
  Both trees passed all 12 replay points across prefill and decode. The
  installed C11 and C++17 clients verified token IDs, cancellation,
  session reuse and refills on the throughput profile. The interactive
  profile was built and compared offline.

The separate macOS sanitizer run remains unverified. Compiler subprocesses
and formal test drivers timed out. A minimal empty Apple Clang program on
the same host completed in 0.34 s normally and timed out at 25 s with
ASan and UBSan enabled. The cause remains open. No timeouts were extended.

### Small timing check

Run the control C and C++ clients, then the candidate C and C++ clients.
The first four solo observations per tree had medians of 42.421 and
41.306 tok/s, a 2.6% drop. Background builds overlapped that comparison.
After the builds, repeat the installed C client on the candidate and then
the control with the same locks, device order, six OpenMP threads and
verified fixture hashes. Within the guarded session for each tree, use

```sh
sha256sum -c qualification/SHA256SUMS
timeout 15m "$PWD/qualification/client-gcc" "$MODEL" "$PWD/qualification/fixture" \
    "$PWD/qualification/panel" --interleave 2
```

| Measurement | Control | Candidate |
| --- | ---: | ---: |
| Solo decode, first C run (tok/s) | 41.016, 42.967 | 39.617, 39.126 |
| Solo decode, C++ run (tok/s) | 42.676, 42.166 | 42.995, 43.122 |
| Solo decode, reverse C run (tok/s) | 42.701, 43.468 | 43.169, 43.022 |
| Solo decode median, six observations (tok/s) | 42.689 | 43.009 |
| Initial pair aggregate median, six observations (tok/s) | 33.635 | 34.137 |
| TTFT median before cancellation tests, three observations (s) | 5.879 | 5.978 |
| TTFT median after cancellation tests, three observations (s) | 6.702 | 6.753 |

The solo rate counts 511 intervals between 512 emitted tokens after an
8,192-token prompt. The pair rate counts 258 tokens over 129 steps after
admission and before cancellation. The two TTFT groups have different cache
and request histories. All six client executions passed. Both GPUs returned
to their starting allocations of 2 and 26 MiB.

The initial solo difference did not persist. Treat these small samples as
a regression screen. They establish neither a speedup nor tail-latency
equivalence. No new Mini throughput campaign, GB10 or Ampere qualification,
hosted CI, endurance run or deployment is included.

## Model assembly and backend operators

Mini's 24 physical layers produce 48 visits. The CPU decoder and the CUDA
session builder use `ifn_mini_visit_at` in `src/model/mini_schedule.h` to
resolve the layer, pass and attention mode. Repeated visits share weights.
Each visit indexes its own sequence history. The CUDA session materializes
the schedule once. Forward and prefill still call the specialized kernels
directly. Small owns its separate block boundaries in `src/model/small/geometry.h`.

Choose an implementation by the information it needs.

| Required information | Implementation |
| --- | --- |
| Checkpoint keys, tensor shapes and lifetime | Mini binding in `decoder_weights.c` and `forward.c`, Small mappings in `src/model/small/` |
| Which operators run and in which order | Model decoder or experimental Small host assembly |
| Validated operands, extents and caller scratch | `src/cpu/operators.h`, `weights.h` and their implementations |
| Attention operands, KV history and projection callback | `src/cpu/attention.h` and `attention.c` |
| Attention dimensions and scratch | Mini in `decoder.c`, Small in `small_attention.h` |
| Instruction selection | Existing CPU profile or CUDA adapter |

The shared CPU attention implementation accepts whole groups of eight KV
heads with 128 channels, 16 relative channels, four convolution taps and a
1024-position bias table. Each adapter checks compatibility at compile time.
The caller supplies the cache capacity and score and scratch lengths in floats.
Residual history stays with the decoder. A failed projection can leave a
partially updated visit, so discard or reset that visit before reuse.

Both decoders rank sigmoid scores with a correction bias and sum the selected
scores without that bias. They retain their own normalization order to preserve
FP32 rounding.

`make cpu-reference-check` links the SIMD test with the operator sources
without linking the Mini decoder. It exercises a two-row, three-column
projection and tied ranking on the available tiers. The Small provider uses
the same operator sources and its own orchestration. The shared attention
adapter still requires compatible layout. A model with a different KV or
history layout needs its own adapter and resource tests.

## GPU provider ownership (C9)

Mini and Small use the private [lifecycle module](../../src/infer/infer_lifecycle.h)
for model allocation, session attachment and teardown. Each provider passes
its full object size, including fields after the shared first member. The
model's upstream allocator owns the model. Its bounded allocator owns the
session and backs the nested session budget. The provider holds the model
gate across admission and attachment. Finish fallible planning first, then
initialize private fields before publishing the session.

Close acquires the session gate before attempting the model gate. Live
requests or a batch block release. Cleanup runs under both gates and sees
the prior session state. Only successful cleanup drops the child count and
frees the handle. Failure retains the handle in CLOSING, its parent and its
budget charge for a retry. Small permanently withholds its device lease
after poisoning or an uncertain close, even if a retry frees the handles.
Mini owns its native destroy sequence and preparation retry rules.

Providers keep their own checkpoint verification, device admission,
preparation, cache policy and execution. Shared request code still owns
cancellation, progress and terminal publication. The independent CPU
reference provider has a separate handle layout. No public ABI changes.

The handle decision tables cover the Mini facade and common close guards.
The Small mock protocol checks its extended storage, exclusive admission
and worker failure paths. Native cleanup still requires device evidence.

## C11 session state and workspace

A model owns its schedule and the storage each visit needs. The shared
[layout cursor](../../src/core/state_layout.h) checks multiplication, alignment,
the running offset and the byte limit. It knows neither layer types nor devices.
Start with zero bytes and regions. Use a fixed power-of-two alignment and
`SIZE_MAX` for measurement, then the admitted capacity for binding. Advance
by padded bytes and copy only payload bytes. Build a group on a local cursor
and publish it only after every region fits.

- [Mini](../../src/model/mini_state.h) uses the existing 48-visit schedule.
  Repeated visits to one weight layer have independent writable histories.
  Local visits reserve 1,280 BF16 rows. Global visits use the session context
  and selected KV format. Prefix transfers use the same row and ring widths.
  The native draft has three caches and one additional residual ring.
- [Small](../../src/model/small/state.h) counts full-context FP32 KV and six
  convolution slots across each 24-layer stage. The planner measures attention
  scratch separately. The existing executor charges all three per lane and
  applies host, pinned and device budgets after adding shared resources.
- The Mini executor binds history first, followed by workspace in the original
  launch order. Batch lanes duplicate the range before `split_buf`, including
  draft scratch when enabled. The batch inventory checks schedule identity,
  capacities and offsets before rebinding. CPU reference storage stays separate.

Future models can reserve recurrent state, convolution and index data as
independent regions without allocating KV for every visit. Their model adapters
must define reset, snapshot and replay semantics before enabling prefix reuse.
The byte calculation alone establishes no inference or context guarantees.

## C13 device resources and weight conversion

Session, batch and vision owners borrow a device interface for scope changes,
memory queries, allocation, streams and copies. The CUDA adapter has no model
geometry or packing dependency. A captured scope still requires restoration
after a failed entry. Host uploads complete before success because the source
may be temporary. Readback and device copies remain stream ordered.

Mini composes this interface with its own weight transforms. Each table carries
a separate borrowed context that must survive cleanup retries. Host planning
needs neither table. The loader checks the callbacks required for the selected
precision and draft configuration before allocating the owner.

This split leaves kernel launches, graph capture, pinned memory, events and
Small placement with their existing owners. It adds no public backend API.

## C14 session device ownership

Mini copies its device callbacks and ordinal into the session while holding
the weight image lock. The session retains that image until final teardown,
including cleanup retries, so the borrowed callback context remains valid.
Host-only layout planning needs no device binding. The session owns its stream,
arena, pinned results and completion event. Batch lanes and the vision handoff
use the session binding. The vision encoder keeps its own allocation owner.

Only sessions with draft support bind completion callbacks. CUDA allocates
unmapped pinned memory and disables event timing. Adaptive decoding records
completion after verification, launches the next draft, then waits for the
recorded event. A stream synchronization here would also wait for the next
draft. Draining outstanding work still synchronizes the stream. Failed
releases retain their handles and the stream for a later destroy attempt.

Graph capture, asynchronous kernel inputs, cuBLAS and the model-specific
execution schedule remain private to the executor. The public ABI is unchanged.

## C15 single-request execution

The private `ifn_infer_executor` is borrowed for one synchronous request.
The shared driver holds the session gate from admission through terminal
publication. It excludes batch work, starts a prepared request once and
checks cancellation before setup and again before generation. The existing
atomic seal decides whether cancellation won. No provider publishes a second
result or releases the gate from its generation callback.

| Operation | Mini | Small |
| --- | --- | --- |
| Begin | Select or invalidate the prefix scope | No setup |
| Generate | Run text or image generation and report prefix reuse | Step the worker, report prefill, emit tokens and retire the sequence |
| Reset after cancellation or recoverable failure | Reset the native session and clear the scope even if reset fails | Worker retirement or interruption already invalidated the sequence |
| Prepared sibling after a fatal fault | Reject dispatch and leave the request prepared | Publish a GPU failure without calling the worker or emitting output |

A generation error other than cancellation poisons the session. A setup
failure goes through normal cleanup. A cleanup error takes precedence over
cancellation. Small now uses the shared validation messages for rejected runs.
Its status codes retain their existing priority.

Each provider controls its prefill and decode schedule within one generation
call. This preserves Mini graph execution and Small worker retirement without
adding dispatch to the token loop. Batch scheduling, CPU reference execution
and the public v1 ABI are unchanged.

## C16 synthetic executor conformance

Run `make architecture-conformance-check` to exercise a third token policy
through the real request driver. This target also runs under `make check`.
The [adapter](../../test/synthetic_executor.c) depends on the private
[executor contract](../../src/infer/infer_executor.h) and opaque handles.
It compiles without model or engine include directories. Its test harness
uses the shared allocator and lifecycle functions to construct a ready
session. The executable links common host support without the Mini native
executor, Small worker, batch executor, CUDA libraries or mock GPU symbols.

The adapter accepts 262,147 token IDs. It folds the prompt into an integer
checksum, then counts down to its own end token, zero. Tests cover a token
outside the Inkling vocabulary and an ID reserved for Inkling images. The
token-only entry validates the supplied vocabulary, copies input and accepts
greedy raw-token output or discard. It rejects text, image extensions,
sampling requests, batch extensions and prefix scopes. Existing providers
retain their original input paths.

The driver lends the adapter prompt tokens and an output limit for one
synchronous call. The adapter reports progress, observes cancellation and
honors the token callback. Only the end-of-sequence flag crosses back into
terminal classification. Mini keeps its native decode statistics internally.

This checks request ownership, admission, execution and result publication.
It does not exercise a checkpoint reader, tokenizer, GPU kernels or device
state for a third model. The adapter is a test fixture with no public ABI.

## C17 stateful provider lifecycle

The [conformance client](../../test/architecture_conformance.c) now compiles
with public include paths and exercises a test-only [v1 table](../../test/synthetic_provider.c).
It obtains opaque models and sessions through create, load and prepare.
Two built-in sources have distinct seeds and independent allocator ledgers.
Only one prepared session can hold the fixture's execution slot. Preparation
failure releases the slot. Failed close retains the owner and blocks the
other session until successful retry.

The generator borrows prepared scratch under the shared request gate.
Cancellation invokes reset before reuse. A failed reset poisons the session
and the driver seals a prepared sibling without invoking the generator.
The test checks output, copied prompts, child ownership, allocation failures,
callback lifetime, recovery counters and the second model's independent output.
Only the fixture has failure switches. It has no installed entry point.

Mini now keeps its checkpoint, expected source hashes, weight profile and
device ID in a [private model owner](../../src/infer/infer_mini.h). Its
base is the first member, as in Small. Model admission and planning account
for the full owner. Both providers publish a fingerprint and continue to
share its storage contract. At C17 common handles still carried Inkling tokenizer,
weight configuration and vision fields. The provider implementation still
links shared input and vision code. A standalone tokenizer and minimal link
closure are separate work.

## C18 provider input and output policy

[Request construction](../../src/infer/infer_request.c) holds the session
gate while a provider prepares owned input. The shared code checks token
storage and copies raw IDs against the supplied vocabulary. It also owns
event ordering, cancellation, terminal results and cleanup. Raw token and
discard output bypass text rendering. A text provider installs a static
renderer and request-owned state. Rendering finishes before the cancellation
seal. The renderer can report stop or EOS on success and releases its state
on rollback or close.

[Inkling I/O](../../src/infer/infer_inkling_io.c) owns text and chat encoding,
profile and extension selection, vision admission and stream rendering.
Mini and Small continue to share that codec. Small retains its separate
input bounds and greedy policy. The public inference v1 table is unchanged.

The conformance executable links foundation and platform support directly
with common inference code. Its link omits the host archive, Inkling codec,
vision implementation, CPU decoder and native engine. The client uses two
test vocabularies of 262147 and 262148 IDs. A one-letter test codec maps
lowercase input to an uppercase countdown with zero as EOS. The tests
mutate the caller's prompt and stop byte after creation and check emitted
bytes, usage, stop suppression, cancellation and allocation rollback.
At C19 the internal handle declarations still referred to Inkling data types.

The HTTP Messages parser uses the serving adapter's top-k ceiling.
Both Inkling profiles set 200058. A zero ceiling or the previous HTTP
configuration extent preserves this default. The ceiling applies only
where the wire protocol already allows top-k. Providers independently
validate request options.

## C19 independent artifact and resource plan

The [synthetic provider](../../test/synthetic_provider.c) binds a 1 × 2
coefficient row and a 2 × 1 column containing the seed and vocabulary.
Planning and loading use the same validator. It checks unique roles, exact
shapes, payload sizes and arithmetic bounds before publishing either tensor.
The source expires at return. The model stores a copy inline, and preparation
allocates separate copies for the session. Reversing the descriptors and
varying the input coefficient independently exercise both roles.

The model plan covers the model alone. The session plan adds its owner,
executor state, two buffers and allocator headers through preparation.
The parent budget must cover both plans. Requests need additional headroom.
The [public-table client](../../test/architecture_conformance.c) measures
actual allocator charges, checks both limits one byte short, and fails
each preparation allocation in turn. It verifies reverse release and retries
on the same session with the exact planned budgets.

The fixture stays in the source test suite and outside runtime libraries
and the generated distribution. Its host copies exercise ownership and
rollback without device transfers or a production checkpoint format.

## C20 serving composition rehearsal

The POSIX server resolves a profile once through the table linked into
the executable. [Production profiles](../../apps/serve/serve_profiles.c)
retain the Mini and Small adapters, aliases and policy limits. The
[test host](../../test/synthetic_profiles.c) links the same entry point,
options, worker, lifecycle, HTTP and Keel transport with a single
`countdown` profile. The production CLI rejects that name. Neither the
profile nor the [test module](../../test/synthetic_module.c) ships in
runtime archives.

Run `make provider-composition-check` on POSIX. The
[process test](../../test/provider_composition.py) passes a one-letter
user message through a dynamically loaded provider. Fixed test identities
exercise aggregate matching. They provide no checkpoint integrity evidence.
A missing tensor and a mismatched identity must both fail before a port
is announced. As in the [startup contract](../formal-startup.md), process
exit fences partial startup. The test makes no cleanup claim for those exits.

A pipe pauses the test worker after request creation and before generation.
One termination signal closes admission while the admitted request finishes.
A second signal exercises accepted cancellation. After a clean exit,
a new process selects the other inventory. For prompt `c` its changed
input coefficient yields `FEDCBA` in place of `CBA`.
The [slow reader test](../../test/synthetic_backpressure.c) stops consumption
at the serving ring, verifies the two retained bytes and cancellation of
the third, then checks successful reuse and exactly one release per request.
This is CPU lifecycle coverage. It does not measure TCP throughput, device
lifetime or another checkpoint's numerical behavior.

## Provider-owned handles after C20

The [common handles](../../src/infer/infer_handles.h) contain lifecycle,
budget, input ownership and output state. The synthetic provider builds
without model or engine include directories. Mini and Small each own
their tokenizer and fingerprint. They share the Inkling input policy and
renderer. Small owns attachment validation. Its paired text builds reject
images. The [singleton vision build](small-vision-contract.md#s-v3-singleton-provider)
uses its own model and request records. Mini owns the native session, prefix scope and
image request. Request construction reads current capabilities under
the session lock and allocates the complete provider record once.

Mini's combined batch plan includes the full Mini model owner, including
the private fields split out in C17. Callers comparing the combined
plan to a host budget now see the full allocation. Small continues to use its own owner sizes.
These changes leave public records and numerical kernels unchanged.
