# Inkling 2 Small feasibility on core-1

Start with NVFP4, text-only singleton decode at a modest context. Establish
agreement with an independent reference before adding expert caching to the
forward path. Run this as a separate model profile under the existing provider
contract. Qualify Mini with its existing tests whenever a shared component
changes.

## Checkpoint and hardware evidence

The local artifact on core-1 is
`/data/models/safetensors/inkling-2-small-885d78bfca61`. The upstream revision
is [`885d78bfca61a7e9a498e33cfa7ad35850533b8c`][checkpoint]. The local
config and index SHA-256 values are:

| File | SHA-256 |
| --- | --- |
| `config.json` | `58211cb34baf5e71ef4cc12c2f17466775a0bfb2c23d5abae9ecc3bd44f770fb` |
| `model.safetensors.index.json` | `380049228e9932948bcb1e45b99834d2153fce4dc85df6d5eeeb74a92cbc0bb4` |

Read the eight-byte little-endian header length and JSON header from each
shard. Sort by data offset, verify contiguous coverage against the file
length, reject duplicate tensor names, and compare the resulting tensor to
shard mapping and total payload against the index. All 24 shard headers
passed these checks for 1,770 tensors. Pin each shard by content hash before
numerical qualification. The inventory validates extents and index agreement.

| Tensor role | Bytes | GiB |
| --- | ---: | ---: |
| Expert weights, scales and denominators | 376,090,779,968 | 350.26 |
| Other text tensors | 13,310,281,728 | 12.40 |
| Vision tensors | 655,386,624 | 0.61 |
| Main tensor payload | 390,056,448,320 | 363.27 |
| Optional MTP tensor payload | 3,423,420,768 | 3.19 |

The model has 48 decoder layers, hidden width 4,608, 48 query heads, eight
KV heads, and 384 experts per layer with eight selected per token. The first
40 expert banks use NVFP4 and the last eight use MXFP8. Attention placement is
independent of expert encoding. There are 40 local-window layers and eight
global layers. Source geometry comes from the pinned checkpoint config and
the local tensor headers. [Small model card][card]

Core-1 reported 502 GiB of RAM, two RTX PRO 6000 Blackwell Max-Q cards with
97,887 MiB each, PCIe Gen 5 ×16 capability, and 2.7 TiB free on the NVMe
filesystem containing the checkpoint. Both GPUs were occupied by vLLM and
had roughly 10 GiB free each. Host available memory was about 234 GiB.
Resource measurements are a snapshot. All checks in this phase used headers,
small config files, selected vision tensor bytes and the CPU tokenizer.
GPU kernel execution and bandwidth testing need a reserved window.

With full BF16 K/V, 8,192 context tokens need about **416 MiB per lane**
before alignment and scratch. This follows from 4,096 bytes per position per
layer, 40 local layers capped at 1,024 positions, and eight global layers.
Start at 2K or 8K and account for graph, staging and model allocations before
assigning a byte budget to the expert cache.

## Reuse evidence

| Component | Evidence and decision |
| --- | --- |
| Text tokenizer, special tokens, chat template | `tokenizer.json`, tokenizer config, special-token map and chat template were byte-identical across the local Mini and Small artifacts. The existing native tokenizer produced identical output on five probes covering prose, code, Hungarian, mixed Unicode and a literal role marker. Reuse these components and add native-versus-reference template and stop-sequence tests for Small. |
| Image preprocessing | Local processor JSON differs byte-for-byte but parses to the same values. Reuse the preprocessing implementation with Small golden inputs after text qualification. |
| Vision encoder and projector | All 420 backbone tensors have the same shapes and dtypes but differing bytes in the audited checkpoints. The input projector also differs in bytes. Small's output projector is BF16 `[4608,4096]` and Mini's is `[2304,4096]`. Reuse the encoder implementation where shapes allow, load Small's own weights, and qualify fresh activations and projector output. The shared-encoder description refers to compatible architecture for this use. [Mini architecture notes][mini] |
| Quantization kernels | The inspected expert banks use the existing NVFP4 and MXFP8 encoding families. The existing scalar CPU block decoders matched an independent rational oracle for 165,888 values in 48 real Small expert rows. The sample covers layers 0, 39, 40 and 47, both projection banks, three expert IDs and the first and last row of each sampled expert. Full projection and CUDA parity remain open. Validate shape and stride independently of the encoding. |
| Checkpoint and geometry | Mini's model validation and provider paths assume a single model file and fixed geometry. Put manifest resolution and Small's model-owned tensor schema ahead of weight binding. Reuse the bounded safetensors parser on each shard; keep the two model profiles explicit. |
| Scheduling and serving | The provider ABI, request lifecycle, transport, MCP routing and cancellation can remain model-independent. Connect Small through a distinct model identity and an independently budgeted session after its native path passes. |

## Phase 1 — Text decode reference and baseline

1. Pin Small's 24 shards, tokenizer, template and reference revision. Use the
   upstream-compatible NVFP4 path in a trusted engine, recording how it
   handles MXFP8 and stores K/V. Capture short, deterministic text cases with
   token IDs, teacher-forced logits and per-layer top-eight expert IDs.
   Start on a reference system with sufficient memory. A layer-level CPU
   oracle can qualify packing and accumulation while full reference hardware
   is unavailable.
2. Build the Small text path from the model descriptor and shard manifest.
   Qualify both expert encodings and compare intermediate states in early,
   transition and final layers. Include global/local attention, initial
   prefill, continuation and the first sliding-window eviction. Compare logits
   and greedy decisions with the pinned reference and investigate first
   divergence on identical preceding tokens.
3. Start with a simple correct expert fetch path and a one-GPU executor.
   Verify checked budgets, lifetime through device completion, cancellation,
   and reset. Capture real routed expert IDs and positions on short and
   representative coding, chat and retrieval prompts. Finish by comparing
   complete text generation with the reference. Keep speculative decoding
   disabled while establishing this baseline.

## Phase 2 — Expert residency on core-1

Use the checkpoint as the immutable backing store. Pin the non-expert text
weights, bounded staging buffers and request state on the executor GPU. Keep
hot experts in a VRAM cache and source misses from host memory. Favor a single
GPU executor initially. Add the second GPU as a separately measured option
after comparing peer access, transfers and placement with the simpler path.

An NVFP4 slot is 17,915,912 bytes and an MXFP8 slot is 32,845,824 bytes,
including per-expert scales. An all-miss token selects **7,835,224,576 bytes**
across 48 layers. That is a payload estimate. Actual transfer amplification,
host pinning, GPU overlap, disk faults and execution time need measuring.
At an illustrative sustained 25 GB/s payload rate, the all-miss transfer
alone would take about 313 ms. Measure realized transfer bandwidth at the
actual expert sizes and trace both cold and warm runs.

Replay ordered expert traces against a byte-bounded static placement and
LRU baseline, with explicit reserved space for non-expert weights,
activations, KV and double staging. Report cold/warm hit rate by encoding,
miss bytes per token, p50/p95/p99 stalls, and cancellation and eviction
behavior. Keep cache policy independent of model math. Carry the immutable
checkpoint identity and tensor slice in each cache entry, and defer
eviction and reuse until GPU work referencing it is complete.

Treat RAM and SSD as distinct storage tiers in the same streaming path:
NVMe backs the immutable checkpoint, a bounded RAM cache holds reusable
packed expert slices, and bounded pinned staging moves RAM hits and SSD
misses into the VRAM cache. Measure VRAM hits, RAM hits, SSD miss bytes,
major faults and queue latency separately, under cold and warm runs.
Compare an OS-backed RAM working set with explicit host cache admission
before adding SSD read-ahead or an asynchronous fetch policy. Evaluate
computing misses on the CPU only after comparing weight transfers with
activation transfers and expert compute time. An idle utilization reading
is insufficient evidence that memory is available.

## Later milestones

After text correctness and the cache baseline, qualify Small vision with
its own projector and real images. Establish the published five-layer Small
MTP baseline first. Test Mini as an independent drafter only with compatible
token IDs and measured acceptance, verification cost, extra memory and net
throughput on held-out workloads. Keep the existing Mini fast path,
numerical profiles and serving policies qualified throughout.

Executed in this phase: shard header inventory, tokenizer and configuration
comparison, vision tensor hashing, five native tokenizer probes and scalar
block decode on 48 real Small expert rows.
The first streamed reference capture is recorded below. Native Small text
decode, representative-workload routing traces, cache replay and GPU
throughput remain pending.

[checkpoint]: https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c
[card]: https://huggingface.co/thinkingmachines/Inkling-2-Small
[mini]: https://huggingface.co/docs/transformers/en/model_doc/inkling2_loop

## Teacher-forced text baseline tooling

`tools/inkling2_small_reference.json` pins the upstream checkpoint revision,
all 24 published shard lengths and LFS SHA-256 values, metadata files, the
Transformers source revision and two short text cases. Both cases feed
fixed continuation IDs independently of model predictions. The capture records
the last prompt position and two continuation positions for each case.

On an isolated Linux reference host, use a clean Transformers checkout and
its PyTorch environment. With the eager FP32 capture, the memory guard requires
2.50 TiB available. The gate includes headroom above the dequantized parameter
payload. Do not start a full shard hash pass on a busy host unless that I/O
has been scheduled. Capture independently checks every shard hash before load.

```sh
python3 tools/inkling2_small_reference.py check "$MODEL"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$TRANSFORMERS/src" /path/to/torch-env/bin/python \
  tools/inkling2_small_reference.py capture "$MODEL" "$TRANSFORMERS" "$CAPTURE"
```

The optional `--mode full-prefix` captures the same positions from a single
causal forward per fixture case without using K/V reuse. Compare that capture
with the cached reference before setting a target-side tolerance. The output manifest is written after successful capture.
It records the fixed inputs, checkpoint identity, reference revision, runtime
version and top-eight expert IDs. Each probe directory prefix names flat
little-endian FP32 files for the embedding, all 48 post-layer states, all 48
raw router-logit rows, the mixture weights in ascending expert-ID order,
final normalized state and the complete unpadded vocabulary logits.

The future native Small exporter consumes the same fixture and writes the same
layout, including expert IDs sorted by ID and weights reordered to match.
Compare capture directories with explicit tolerances. The command reports
absolute and RMS error for every row, exact expert-set differences, and
greedy token agreement and top-two reference margin. Choose final tolerances
from repeat reference runs and measured candidate error before qualification.

```sh
python3 tools/inkling2_small_reference.py compare "$CAPTURE" "$NATIVE_CAPTURE" \
  --rms "$RMS_LIMIT" --max-abs "$MAX_ABS_LIMIT" > "$COMPARISON"
python3 test/inkling2_small_comparison.py
```

The comparator regression passed for exact captures, intermediate-state,
expert-set and greedy-logit differences, and a malformed row. The real core-1
preflight matched the metadata and every shard's published length, then
refused capture with 0.23 TiB available. That preflight applies to eager residency. The streamed reference run below
completed within core-1 memory limits. Native Small execution is still required
for a reference-to-Inkleberry comparison.

### Bounded FP32 residency

Add `--streamed` to run the pinned Transformers text-only module with a
bounded weight loader. The full model starts on PyTorch's meta device. Host
weights are loaded before a module's forward and released afterward.
The loader opens a safetensors mapping only long enough to copy the requested
tensor or expert slice, so old file mappings do not accumulate in process
RSS. The upstream rename map resolves every non-expert tensor.
The upstream router still selects among all 384 experts. The loader
dequantizes only the selected experts with Transformers' NVFP4/MXFP8
conversion, remaps their IDs into an ascending compact bank, and invokes
Transformers' original expert forward. The capture records original expert IDs.
The streamed path starts with at least 24 GiB available and the fixed short
fixtures. It does not expose a serving endpoint.

The optional verification receipt lets a single read-rate-limited hash pass
cover both capture modes. The capture compares filesystem identities before
and after execution and requires matching pins and identities in the receipt
before publishing the manifest. An output directory without a manifest
contains an incomplete capture.

```sh
ionice -c3 nice -n 19 python3 tools/inkling2_small_reference.py \
  verify "$MODEL" "$VERIFIED" --throughput-mib 768
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$TRANSFORMERS/src" /path/to/torch-env/bin/python \
  tools/inkling2_small_reference.py capture "$MODEL" "$TRANSFORMERS" "$CAPTURE" \
  --streamed --mode full-prefix --hash-receipt "$VERIFIED"
```


### Executed reference capture

The pinned Transformers checkout ran in CPU-only mode with PyTorch
`2.13.0+cu130`, four CPU threads and full-prefix causal teacher forcing.
All 24 shard SHA-256 values matched the upstream manifest. The run
finished in **4:56.74** with **6,265,452 KiB peak RSS** (5.98 GiB), no
swap and an unchanged vLLM health check. The capture has 882 finite FP32
rows and 288 complete expert sets. The local artifact directory
`~/artalis.io/data/ifn-inkling2-small-reference-20261213/` includes the
capture, verification receipt, file hashes and a structural integrity report.

| Case | Last prompt position | First continuation | Second continuation |
| --- | ---: | ---: | ---: |
| `two_token_prompt` greedy token ID | 198 | 220 | 90 |
| `one_token_prompt` greedy token ID | 90 | 30 | 92 |

The integrity report checks row sizes, finite values and routing structure.
It does not constitute a cross-implementation numerical comparison. The
cached execution comparison is recorded below.

### Native C MoE qualification

The optional Small probe runs the existing C packed-weight dot products at
Small dimensions. It adds a C router, softcapped SwiGLU, and expert down
projection for the qualification run. The harness keeps the pinned
Transformers attention, residual and output-head code. In the two-layer
probe it reconstructs the exact upstream context from the capture, checks the
unmodified layer replay, and replaces the MoE only after that check. The
`--all-layers` option propagates native MoE outputs across all 48 layers and
checks the resulting expert selections, intermediate rows and final logits for
the three positions of the short case.

Build from the Inkleberry root on Linux. Use the same pinned CPU-only
Transformers environment and checkpoint as the streamed capture.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -shared \
  -Wl,--gc-sections -Wl,--no-undefined -Iinclude -Isrc -Isrc/core -Isrc/model \
  test/inkling2_small_moe.c src/cpu/decoder_math.c src/cpu/weights.c src/cpu/weight_decode.c \
  src/core/foundation.c -lm -o "$WORK/small-moe.so"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$TRANSFORMERS/src" /path/to/torch-env/bin/python \
  test/inkling2_small_moe.py "$MODEL" "$TRANSFORMERS" "$CAPTURE" "$WORK/small-moe.so"
```

The two-layer run matched every selected expert for NVFP4 layer 0 and
MXFP8 layer 40 across the three positions. Maximum absolute layer-output
errors were `4.77e-6` and `2.10e-5`, respectively. The upstream-only layer
replay matched the captured layer output bit for bit in both cases.


### Cached versus full-prefix reference

The cached streamed capture reused K/V and convolution state across each
fixed continuation. It finished on core-1 in **6:16.73** and peaked at
**6,213,424 KiB RSS** (5.93 GiB). The full-prefix comparison passed all
882 rows at RMS 0.001 and maximum absolute error 0.02. All 288 expert sets
and six greedy IDs matched exactly.

| Rows | Maximum absolute error | Maximum row RMS error |
| --- | ---: | ---: |
| Post-layer states | 1.221e-4 | 8.740e-6 |
| Router logits | 9.537e-6 | 3.350e-6 |
| Routing weights | 6.080e-6 | 3.240e-6 |
| Vocabulary logits | 2.861e-5 | 7.714e-6 |

The cached capture and per-row comparison are in the same artifact
directory as the full-prefix capture.

The all-layer hybrid replay passed on core-1 for the one-token prompt and
its two teacher-forced continuation positions. All **144 expert sets**
and all three greedy IDs matched. Maximum absolute error was
`5.493e-4` across post-layer states and `6.008e-5` across vocabulary logits.
The run took **2:42.65** and peaked at **6,138,796 KiB RSS** (5.85 GiB).
The report is saved as `native-moe-all.json` in the capture artifact
directory. This qualifies the C MoE path with reference attention and a
bounded checkpoint reader. Standalone Inkleberry Small decoding, native
attention, and the RAM/SSD production residency policy still need
implementation and qualification.

### Native C attention qualification

The CPU attention implementation now accepts the Mini and Small hidden/head
geometries. Both use eight KV heads and the same cache and convolution layout.
The Small path groups six query heads per KV head. It shares the existing
dense projection, causal convolution, relative bias, sink softmax and output
gating implementations. The scalar provider continues to select Mini.

Use the same Linux command as for the native MoE probe, adding
`test/inkling2_small_attention.c src/cpu/attention.c src/cpu/decoder_math.c
src/cpu/forward.c` to the build. Run `test/inkling2_small_moe.py` with
`--attention` for the two-layer probe or `--all-native` to replace both
attention and MoE in the full reference harness.

| Probe | Maximum output error | Maximum key error | Maximum value error |
| --- | ---: | ---: | ---: |
| Layer 0, local | 5.484e-6 | 1.287e-5 | 1.192e-5 |
| Layer 5, global | 3.696e-6 | 2.384e-5 | 5.960e-6 |

The real-checkpoint test processes three positions sequentially in C. It
compares each newly written key and value row to the pinned reference
projections and compares each attention output to full causal attention.
The host fixture crosses the 1,024-position window boundary and checks
Small's query-to-KV head mapping against a rolling oracle. A fresh Mini
AVX2 four-row capture on core-1 retained its exact SHA-256
`922b022e4f87193f34cb6c0185b71ba12c010f01bceb1ea8abe4c47829000d87`.

The combined replay with C attention and C MoE in all 48 layers passed on
core-1. All 144 expert sets and all three greedy token IDs matched. Final
vocabulary logits had maximum absolute error `6.247e-5`. It finished in
**3:14.42** at **6,157,800 KiB peak RSS**. The report is
`native-attention-and-moe.json` in the reference artifact directory.
Transformers still supplies the outer layer orchestration and LM head.
This evidence covers a short teacher-forced sequence and a separate
synthetic rollover. The standalone result is below.

### Standalone C text qualification driver

The standalone driver executes all Small text math in C, including token
embedding, residual block mixing, RMS normalization, the layer loop,
attention and convolution history, routed experts, and the LM head.
It feeds each prompt in token order, then advances the same lane for
the fixed continuation IDs. Its four-position capacity is scoped to the
pinned qualification cases. Python uses the standard library only and
supplies mapped shard byte ranges and trace output through narrow
callbacks. No PyTorch or Transformers code is loaded by the candidate.

The loader checks the pinned receipt, shard index, tensor dtype, shape
and slice bounds. It keeps mappings for one decoder layer, with the
embedding and readout mappings scoped to a token. The C lane retains
the K/V and convolution history until the case finishes. The fixture
exercises layer-scoped file mappings and does not implement a production
VRAM or RAM expert-cache policy.

Build the standalone probe on Linux and run it using the same checkpoint
and verification receipt as the reference. The candidate capture uses
the existing comparison schema.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -shared \
  -Wl,--gc-sections -Wl,--no-undefined -Iinclude -Isrc -Isrc/core -Isrc/model \
  test/inkling2_small_text.c test/inkling2_small_moe.c src/cpu/attention.c \
  src/cpu/decoder_math.c src/cpu/forward.c src/cpu/weights.c \
  src/cpu/weight_decode.c src/cpu/simd.c src/core/foundation.c -lm -o "$WORK/small-text.so"
ionice -c3 nice -n 19 python3 test/inkling2_small_text.py \
  "$MODEL" "$VERIFIED" "$WORK/small-text.so" "$NATIVE_CAPTURE"
python3 tools/inkling2_small_reference.py compare "$CACHED_REFERENCE" "$NATIVE_CAPTURE" \
  --rms 0.001 --max-abs 0.02 > "$COMPARISON"
```

On core-1, the standalone C driver passed all 882 tensor comparisons over
the two prompt cases and their cached continuations. All 288 layer/probe
expert selections and all six greedy token IDs matched the pinned FP32
reference. The worst absolute differences were `8.631e-5` for vocabulary
logits, `1.801e-3` for post-layer states, and `2.003e-5` for expert weights.
The run took **7:21** and peaked at **2,284,088 KiB RSS**. The report is
`cached-vs-native-text.json` in the reference artifact directory. The run
recorded zero filesystem input blocks, so it provides no cold-storage
throughput measurement.

Small owns its post-attention and post-MLP convolution histories at
Small's hidden width. The first run exposed an overwrite on the second
token when these buffers were sized for Mini. Both continuation cases
passed after allocating width-correct Small histories.

### Model assembly and backend boundaries

Mini's CPU decoder and the standalone Small driver share the CPU attention,
depth mixing, expert selection, expert projections, normalization, linear
projection, and convolution operators. Geometry, checkpoint binding,
residual block order, and expert weight-streaming policy are supplied by
the model assembly. Mini keeps its existing expert accumulation order and
routing-weight arithmetic. Small's driver retains its own accumulation order
and routing-weight arithmetic for comparison with the pinned reference.
The CUDA source and ABI have no dependency on the CPU implementation.
Small's current execution evidence is for the CPU qualification driver.

The architecture audit traced Mini from its CPU provider through the CPU
decoder and traced Small from the standalone loader through the same CPU
math. The CUDA path uses its own private bridge. The audit checks both
backend source trees for private cross-backend includes or calls, with a
mutation test in each direction. Run `make audit-boundary-check` alongside
the CPU reference, context, and provider checks.

After sharing depth and expert operators, the core-1 run again passed all
882 tensor comparisons and matched all 288 expert selections and all six
greedy token IDs. The largest vocabulary logit delta was `9.537e-5`.
The AVX2 Mini replay yielded four byte-identical complete logit rows
(SHA-256 `922b022e4f87193f34cb6c0185b71ba12c010f01bceb1ea8abe4c47829000d87`).
The Small comparison report is `cached-vs-native-text-shared.json`.
Local `make check` passed, including the architecture gate.

### Routing traces and cache sizing

Routing mode accepts explicit token IDs and holds one native sequence per
case across prompt and continuation. Each record contains the case, phase,
position, token ID and eight selected experts from each of the 48 layers.
It supports up to 1,024 positions and omits the vocabulary head because
continuation tokens are supplied by the workload. Only a completed trace is
published as `routes.jsonl`. A partial run stays in `routes.partial.jsonl`.

Use the same probe build above, then run:

```sh
ionice -c3 nice -n 19 python3 test/inkling2_small_text.py \
  "$MODEL" "$VERIFIED" "$WORK/small-text.so" "$ROUTES" \
  --trace-cases test/fixtures/inkling2-small-route-smoke.json
python3 tools/analyze_small_routes.py "$ROUTES" \
  --vram-gib 8 24 48 --ram-gib 48 96 192
```

The smoke fixture uses the SHA-256-pinned Small tokenizer with
`tokenizers==0.22.1` and special-token insertion disabled. It encodes
`def add(a, b):` followed by a newline and `    return a + b` plus a final
newline, and `Why do roads freeze?` followed by
` Water freezes when temperatures fall below zero.`. For each case,
encode the prompt and the full text, verify the prompt IDs are a prefix
of the full IDs, and use the remaining IDs as the continuation. A real
workload capture should use diverse, substantially longer sequences and
an arrival order representative of the intended serving workload.

Replay simulates byte-bounded inclusive LRU for the two tiers. RAM hits
include accesses also served from VRAM. A RAM miss estimates expert tensor
payload fetched from backing storage. The calculation excludes OS page
cache, read amplification, shared tensor overhead, and concurrency.
These estimates describe the recorded access sequence. Cold-device disk
I/O and production cache effectiveness require separate measurements.

The core-1 smoke run captured 29 positions, including 16 continuation
positions, across both cases. It recorded 11,136 expert accesses and
4,587 distinct layer/expert pairs, with 87.48 GiB of unique expert payload.
The two cases ran independently on CPU and completed in 16:16 and 15:14,
respectively, each below 470 MiB peak RSS. The combined replay starts with
empty caches and processes code followed by prose.

| Expert VRAM | Expert RAM | Host-to-device payload | SSD payload |
| ---: | ---: | ---: | ---: |
| 8 GiB | 48 GiB | 142.51 GiB | 89.97 GiB |
| 24 GiB | 96 GiB | 105.28 GiB | 87.48 GiB |
| 48 GiB | 96 GiB | 89.97 GiB | 87.48 GiB |

These figures come from the simulated cache replay in
`routing-smoke-cache-replay.json`. Cache budgets exclude shared weights,
KV, and workspace. Two short sequences establish the trace and replay
pipeline. Production sizing requires a broader workload and sustained
reuse measurements.

### Longer workloads and replay order

The [workload fixture](../../test/fixtures/inkling2-small-route-workloads.json)
contains controlled code, prose and document extraction cases. Each reference
continuation is supplied as text and tokenized with the pinned Small tokenizer,
so repeated traces see the same inputs. Capture continues from each prompt's
native cache. To compare profiles and repeat the workload on a Linux AVX2 host,
use the same standalone build above with this additional object:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -fPIC -mavx2 -Iinclude -Isrc -Isrc/core -Isrc/model \
  -c src/cpu/avx2.c -o "$WORK/small-avx2.o"
```

Add `-DIFN_CPU_HAVE_AVX2` and `"$WORK/small-avx2.o"` to the standalone
link command, and pass `--profile cpu-avx2-fp32-v1` to the diagnostic
driver. It selects the existing CPU SIMD profile and keeps the model
assembly, checked checkpoint reader and routing semantics shared with the
scalar capture. Run the existing pinned comparison with the same profile
before using its traces for sizing.

With `tokenizers==0.22.1` installed in the qualification environment:

```sh
python3 tools/tokenize_small_routes.py "$MODEL/tokenizer.json" \
  test/fixtures/inkling2-small-route-workloads.json "$WORK/token-ids"
for workload in code prose document; do
  ionice -c3 nice -n 19 python3 test/inkling2_small_text.py \
    "$MODEL" "$VERIFIED" "$WORK/small-text.so" "$WORK/trace-$workload" \
    --profile cpu-avx2-fp32-v1 --trace-cases "$WORK/token-ids/$workload.json"
done
python3 tools/analyze_small_routes.py "$WORK/trace-code" "$WORK/trace-prose" \
  "$WORK/trace-document" --order both > "$WORK/workload-cache-replay.json"
```

Serial replay processes complete requests in the supplied order, starting with
empty expert caches. Interleaved replay advances one token per active request
per turn in the same initial order. The order of experts within each layer is
the order the CPU loader actually requested them. There is no grouped execution
or coalescing of expert loads in this simulation. Reuse distance counts the
compressed payload of distinct experts touched since the previous access to the
same layer/expert pair. The report separates estimated SSD payload per prompt
and continuation token and reports cumulative RAM hits including VRAM hits.

On core-1, the AVX2 profile passed all 882 pinned FP32 tensor comparisons,
all 288 expert selections, and all six greedy token checks. The captured
tensors are byte-identical to the previous native scalar capture. The first
eight complete route records in each longer case also matched a separate
scalar prefix capture byte for byte. The independent replay tests check
weighted reuse against a distinct-set oracle and verify a schedule where
interleaving causes evictions absent from the serial replay.

```sh
python3 test/inkling2_small_route_replay.py
```

The completed core-1 run captured 208 positions across code (25 prompt,
49 continuation), prose (27 and 35), and document extraction (38 and 34).
The three CPU captures took 18:05 to 21:32 in parallel. Across all cases,
79,872 expert requests touched 12,010 distinct layer/expert pairs, totaling
226.87 GiB of unique compressed expert payload. Median reuse distance rose
from 17.19 GiB in serial replay to 33.61 GiB under interleaving. The 90th
percentile rose from 87.70 to 114.72 GiB.

| Replay order | Expert VRAM | Expert RAM | VRAM hit rate | RAM hit rate including VRAM | Host-to-device payload | SSD payload | SSD payload per continuation token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 48 GiB | 192 GiB | 65.9% | 84.4% | 513.73 GiB | 235.11 GiB | 856 MiB |
| Interleaved | 48 GiB | 128 GiB | 53.1% | 78.8% | 709.87 GiB | 318.61 GiB | 1,360 MiB |
| Interleaved | 48 GiB | 192 GiB | 53.1% | 84.6% | 709.87 GiB | 232.70 GiB | 655 MiB |
| Interleaved | 48 GiB | 256 GiB | 53.1% | 85.0% | 709.87 GiB | 226.87 GiB | 604 MiB |
| Interleaved | 64 GiB | 192 GiB | 60.5% | 84.6% | 597.38 GiB | 232.70 GiB | 655 MiB |

Start the cache prototype with configurable **48 GiB expert VRAM and
192 GiB expert RAM**. The interleaved replay incurred only 5.83 GiB of SSD
rereads at 192 GiB, compared with 91.74 GiB at 128 GiB. Keep 256 GiB as a
cold-read control and test 64 GiB expert VRAM if the model's shared weights,
KV, and workspace fit in the remaining device memory. The cold-start
continuation estimates leave a substantial storage-bandwidth requirement.
Measure physical SSD reads, host-to-device traffic, and token latency in
the cache prototype before choosing a serving policy or production budget.
Keep cache ownership and eviction in the loader.

The external evidence directory is
`ifn-inkling2-small-reference-20261213/workload-routing`. It includes the
three completed traces, individual cold-cache replays, and
`cache-replay.json` for the serial/interleaved sweep. These results cover
three teacher-forced sequences and a simulated cache, with no measured
GPU transfers or device-level SSD traffic.

### First loader cache prototype

The standalone Small weight loader can retain compressed expert payloads in
a byte-bounded host RAM LRU. The layer and vocabulary weights keep their
existing mappings. On an expert miss, the loader reads just the validated
weight, scale and amax extents from the pinned shards with `preadv`. The C
operators borrow those bytes until the next expert request. An expert
larger than the configured capacity is served through one transient buffer
and is ineligible for admission. The cache budget covers retained expert
payload, excluding the transient buffer, Python metadata, layer mappings
and filesystem page cache.

Use the same pinned standalone build and add `--expert-ram-mib 24576` to
exercise the 24 GiB qualification configuration. A value of zero uses
bounded positional reads with no retained experts. Omitting the flag
keeps the existing mmap path. The output's `expert-cache.json` distinguishes
payload returned by `preadv` from process-level storage reads reported by
Linux `/proc/self/io`. The latter includes reads elsewhere in the process
and cannot establish cold-device behavior on a warm host. The report also
records load time and each native step's wall time.

```sh
python3 test/inkling2_small_expert_ram.py
```

This prototype feeds the Small CPU qualification driver. Small GPU
execution and VRAM cache qualification require a separate native loader
integration and a reserved GPU. Both GPUs on core-1 had roughly 10 GiB
free when running the host cache qualification. The existing GPU workloads
continued during this check.

Both core-1 cache runs passed all 882 pinned FP32 tensor comparisons and
matched all 288 expert selections and all six greedy token IDs. Their
complete tensor captures were byte-identical to the prior native AVX2
capture that used mmap. The short qualification comprised seven native
steps and 2,688 expert requests per run.

| Expert RAM | Hits | Evictions | Expert payload read | Linux process storage reads | Elapsed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 GiB | 0 | 2,502 | 51.08 GiB | 19.77 GiB | 2:13 |
| 24 GiB | 1,161 (43.2%) | 270 | 29.28 GiB | 3.49 GiB | 2:05 |

The 24 GiB run peaked at 25.93 GiB process RSS and its median native step
was 17.69 seconds. The configurations ran on a shared host with overlapping
execution and uncontrolled filesystem page cache, so use the expert payload
and hit counts for direct comparison. The Linux storage counters are
observations for those runs. Artifacts are `ram-cache-4g`, `ram-cache-24g`,
and their comparison JSON files in the reference evidence directory.

### GPU expert-tier transport qualification

The standalone trace client exercises three actual tiers without invoking
Small's numerical GPU kernels. It serves a device hit from a CUDA allocation
on one selected GPU, transfers a host hit from the pinned checkpoint's
compressed byte representation in RAM, and loads a cold expert from the
original SafeTensors extents with positional reads. RAM includes copies of
device-resident entries, so the two configured budgets describe their
respective tiers. It verifies a full byte-for-byte device round trip for
each expert format. NVFP4 layer-wide outer-scale denominators remain in the
checkpoint metadata, outside the per-expert allocations.

On a reserved GPU, run:

```sh
python3 test/inkling2_small_tier_replay.py "$MODEL" "$VERIFIED" "$REPORT" \
  "$WORK/trace-code" "$WORK/trace-prose" "$WORK/trace-document" \
  --gpu 0 --vram-mib 98304 --ram-mib 196608 --reserve-mib 2048
```

The client clamps the requested device budget against CUDA-reported free
memory after context creation. It also checks free memory before each
allocation and leaves the configured reserve plus an allocation granularity
guard. The process owns the CUDA context and releases device allocations
when the context closes. The reserve is for this transfer-only test.
A Small GPU runtime must budget shared weights, KV histories, activations
and workspaces before deciding the production expert capacity.

Per-position timings measure storage and transfer handling for an existing
route trace. Linux process storage counters include all reads charged to
the replay and reflect the filesystem cache state of the host.

On core-1, `hsctl` stopped the idle vLLM service before qualification.
Both RTX PRO 6000 cards were free of compute processes. GPU 0 had
97,309 MiB free before CUDA context creation. The replay used GPU 0
only, 192 GiB of expert RAM, and a 2 GiB device reserve.

| Requested expert VRAM | Trace positions | Peak expert VRAM payload | VRAM hits | Host-to-device payload | SSD backing payload |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 GiB | 29 | 48.00 GiB | 5,952 / 11,136 | 99.14 GiB | 87.48 GiB |
| 64 GiB | 29 | 64.00 GiB | 6,412 / 11,136 | 90.41 GiB | 87.48 GiB |
| 96 GiB | 208 | 88.56 GiB | 55,468 / 79,872 | 459.82 GiB | 232.70 GiB |

At the 96 GiB target, CUDA reported 95.03 GiB total and 94.48 GiB
free after context creation. The 2 GiB reserve capped the configured
payload budget at 92.48 GiB. Allocation granularity and the physical
free-memory guard limited the observed peak to 88.56 GiB. The RAM tier
served 12,093 of the 24,404 device misses, while 12,311 expert requests
read from the checkpoint backing files. Peak cached RAM payload was
192.00 GiB. Linux charged 44.77 GiB of process storage reads in that run.
The replay took 90.75 seconds, with a median transfer-only step of
278 ms. Both NVFP4 and MXFP8 passed the GPU round-trip check at every
capacity. The first two rows use the same smoke trace. The maximum row
uses the longer interleaved trace and has a different working set.

The evidence directory `gpu-tier-replay` contains the exact-byte transfer
reports, process timing, and paused GPU inventory.

### Two-GPU placement and engine comparison

[Strata's multi-GPU documentation](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md)
describes layer splits and a host-resident expert complement that excludes
device-cached experts. Its [second-GPU guide](https://github.com/Niko1221/Strata/blob/main/docs/SECOND_GPU.md)
also describes peer and helper cache placement. Basalt, a Strata fork,
exposes peer, layer-split and serving pool modes. It sizes the expert cache
after weights, session buffers and device reserve. Its adaptive controls are
model-specific. See [Basalt configuration](https://github.com/jesdga95/basalt/blob/main/docs/configuration/index.md).
Both projects document Inkling 2 Mini. These mechanisms inform Small's
design and their Mini results do not give Small throughput.

The first Small GPU benchmark should pin the 10.67 GiB of dense layer and
output-head weights, keep KV and convolution history on each layer's
owning GPU, and split at the 24-layer block boundary. Carry Small's depth
residual inputs across the boundary with the current activation. Keep
the SafeTensors backing reader and host cache outside GPU execution, with
unchanged routes and quantization.

The 208-position interleaved replay used two separate 80 GiB expert LRUs
and one shared 192 GiB inclusive host LRU. The cut is the number of layers
on GPU 0.

| Cut | GPU 0 transfers | GPU 1 transfers | Combined transfers |
| ---: | ---: | ---: | ---: |
| 24 | 120.20 GiB | 141.89 GiB | 262.10 GiB |
| 25 | 126.71 GiB | 135.56 GiB | 262.27 GiB |
| 26 | 134.94 GiB | 127.71 GiB | 262.65 GiB |
| 30 | 169.66 GiB | 100.80 GiB | 270.46 GiB |

At the measured single-device rate of about 23 GiB/s, the 24-layer cut
implies an expert-transfer ceiling of about 18 positions/s with serialized
copies and about 34 aggregate positions/s with ideal overlap at that rate
per card. GPU compute, synchronization, peer transfers and SSD reads are
outside these ceilings. The first hardware run should measure independent
and concurrent PCIe bandwidth, handoff cost, and single-stream token latency
before adding bounded transfer staging, prefetch, or a more compact
host-resident complement.

### Split boundary qualification

The standalone text driver accepts `--layer-cut 24` to run split assembly
on the CPU against the pinned checkpoint. Each stage allocates only its
layer range's KV and convolution history. At the cut it copies one hidden
row and four completed residual rows into a separate frame (92,160 bytes
in FP32). Global layer IDs and position stay with the execution plan.
No KV or convolution history crosses the boundary. The original invocation
uses `--layer-cut 48` and runs a single stage.

For the next GPU reservation, build the handoff probe on core-1:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -I/usr/local/cuda/include \
  test/inkling2_small_cuda_handoff.c -L/usr/local/cuda/lib64 \
  -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o "$WORK/small-handoff"
"$WORK/small-handoff" --p2p
"$WORK/small-handoff" --staged
```

The probe times completed copies of the shared frame layout and compares
the destination bytes. The staged mode uses pinned host memory so it
can serve as a baseline if the direct path is unavailable. The driver
reported peer-read capability in both directions on core-1.

Use the same trace and checkpoint as the preceding replay for a two-card
expert placement run:

```sh
python3 test/inkling2_small_tier_replay.py "$MODEL" "$VERIFIED" "$REPORT" \
  "$WORK/trace-code" "$WORK/trace-prose" "$WORK/trace-document" \
  --gpu 0 --second-gpu 1 --layer-cut 24 --vram-mib 81920 --ram-mib 196608
```

Each GPU has a separate context and expert cache. The RAM tier is shared
and can evict a copy while an independent device cache still holds the
expert. The report attributes exact transferred bytes to each GPU. This
replay issues copies in trace order. A concurrent-copy bandwidth test
and the native Small GPU operators are still required to measure
two-GPU decode throughput.

On core-1, the 24/24 CPU split matched all 882 pinned FP32 tensor checks
and produced a byte-identical capture to single-stage AVX2, including
routes and logits. The comparison is `cached-vs-split-24.json` in the
reference evidence directory. The CUDA probe compiled and linked against
CUDA 13. The mocked replay test verified context selection, cache hits,
and teardown across both owners. vLLM stayed available throughout.
The subsequent reserved-GPU run is reported below.

### Live 24/24 transport results

With both RTX PRO 6000 cards reserved on core-1, the 92,160-byte handoff
passed byte-for-byte verification in both modes. The mean over 1,000
completed copies was **8.106 µs direct peer-to-peer** and **13.327 µs
through pinned host RAM**. The cards sit behind separate PCIe host
bridges in the same NUMA node. A separate pinned 64 MiB asynchronous
copy benchmark sustained 53.797 GiB/s on GPU 0, 53.564 GiB/s on GPU 1,
and **107.087 GiB/s aggregate** with both streams active.

The interleaved 208-position expert replay requested 80 GiB of expert
VRAM per card, with 8 GiB device reserve per card and 192 GiB expert RAM
shared. Both expert formats passed device round trips across the split.
The hit and payload counts matched the independent cache replay exactly.

| GPU | Peak expert VRAM | Expert hits | Host-to-device payload | Copy API wall time |
| --- | ---: | ---: | ---: | ---: |
| 0, layers 0–23 | 79.990 GiB | 32,732 | 120.202 GiB | 4.877 s |
| 1, layers 24–47 | 79.999 GiB | 33,312 | 141.893 GiB | 5.837 s |

Of 79,872 expert requests, 66,044 hit VRAM, 1,517 hit RAM after a VRAM
miss, and 12,311 read from the backing files. The loader requested
232.696 GiB using positional reads; Linux charged 106.52 GiB in process
storage reads with the existing filesystem cache. Total replay took
98.81 seconds. The same trace transferred 459.82 GiB to one GPU at its
maximum tested budget, so this split moved 43.0% fewer bytes.
The median transfer-and-lookup time for a continuation
position was 187 ms, with a 648 ms p95.

Using the measured per-card pinned bulk rates and each card's observed
byte share gives copy-only ceilings of about 43 positions/s for serialized
copies and 79 aggregate positions/s with full overlap. The replay itself
uses pageable RAM and performs serialized copies and allocations, including
SSD reads. Timing GPU inference requires integrating Small's native
operators and measuring the complete execution path.

The raw results are under `dual-gpu-replay` in the reference evidence
directory. To repeat the bulk copy test, run `"$WORK/small-handoff"
--bandwidth` during the same two-device reservation.

### Configurable expert budgets

Set GPU 0's expert budget with `--vram-mib` and independently override
GPU 1 with `--second-vram-mib`. If omitted, GPU 1 uses the first GPU's
requested budget. Each request is capped against its device's own free
memory and reserve. Set the shared host retention budget with
`--ram-mib`, including zero to exercise GPU plus SSD with transient host
staging. Host retention is independent of the sum of the device budgets.

Replaying the same 208 positions at 192, 224 and 256 GiB RAM requested
232.696, 226.884 and 226.867 GiB from the backing files, respectively.
The remaining 226.867 GiB at 256 GiB was all first touches. A full preload
would need about 350.26 GiB of compressed expert payload plus metadata
and host working memory. It would shift first-touch reads to startup,
subject to the operator's host budget and the actual available memory.
The previous token's top-eight routes covered 25.7% of the next token's
experts for code, 34.5% for prose, and 25.8% for document extraction.
These figures describe prediction before excluding experts already on
device and motivate measuring prefetch utility before enabling it.

### Bounded pinned expert staging

Add `--staging-mib 32` to the expert tier replay command to enable two
32 MiB page-locked slots and two independent copy streams per GPU.
This adds 128 MiB of pinned host allocation in a two-GPU run, accounted
for separately from `--ram-mib`. A 32 MiB slot fits the largest
compressed expert in the pinned checkpoint. A larger payload fails
before copying. Omitting the flag keeps the pageable baseline.

Each slot waits before reuse, and eviction waits for the destination's
pending copy before freeing it. Byte checks wait for the applicable
upload. Both devices drain before the report is published. With staging
enabled, individual position times cover enqueue and backpressure,
while total elapsed time includes the final drain. Per-device staging
wait counts and duration are recorded separately from copy API wall time.
Allocation and eviction can still limit overlap. This is a demand-copy
baseline for evaluating routing prefetch and longer traces.

```sh
python3 test/inkling2_small_tier_split.py
```

The test exercises two independent devices, an in-flight slot reuse,
explicit destination retirement, size rejection, and teardown using
deferred fake transfers. The CUDA entry points were checked on core-1
with vLLM online. The staged path still needs a reserved-GPU comparison
against the pageable replay.

### Pageable versus pinned staging on core-1

At source revision `b9d37ee`, the 24/24 split replay ran 208 interleaved
positions in pageable, pinned, pinned, pageable order. All runs used
80 GiB expert VRAM per GPU, an 8 GiB device reserve, and 192 GiB shared
expert RAM. Pinned runs added two 32 MiB slots per GPU. Each run started
with fresh application caches. The OS page cache was left in its normal
state.

| Run | Total replay | Process storage reads | Time in positional reads | Copy path API and packing time |
| --- | ---: | ---: | ---: | ---: |
| Pageable 1 | 96.19 s | 122.66 GiB | 44.56 s | 10.61 s |
| Pinned 1 | 106.46 s | 106.27 GiB | 42.93 s | 13.22 s |
| Pinned 2 | 109.99 s | 85.62 GiB | 47.15 s | 13.17 s |
| Pageable 2 | 108.78 s | 89.75 GiB | 48.68 s | 11.18 s |

All four runs matched in VRAM hits, RAM hits, backing payload, and
device transfer bytes. Each copied 262.10 GiB to the GPUs and requested
232.70 GiB from the backing files. Both expert formats passed byte
round trips on every run. Total elapsed includes the final drain.
Copy path timing includes different work for the two modes and is not
a physical DMA duration. The pinned mean was 108.23 seconds, 5.6% above
the pageable mean of 102.48 seconds. The differing physical storage
counts and elapsed times limit causal attribution. Retain the pageable
default.

For the next loader experiment, isolate warm RAM-to-GPU transfer from
storage reads and measure device allocation and eviction separately.
Compare direct pageable upload and staged upload with the same reusable
device buffers before adding routing-based prefetch. The external
`pinned-staging-abba` evidence directory holds the raw reports and
process timings.

### Warm RAM uploads into reusable allocations

On the reserved core-1 GPUs, run:

```sh
python3 test/inkling2_small_warm_upload.py "$MODEL" "$VERIFIED" "$REPORT" --rounds 512
```

The benchmark reads four representative expert payloads before timing,
two per GPU. GPU 0 alternates two NVFP4 experts and GPU 1 alternates
NVFP4 and MXFP8. Both paths reuse two 32 MiB destinations per device.
The staged path also uses two 32 MiB pinned sources per GPU. Each timed
pass completes its queued copies before stopping the clock. Full
destination bytes are compared afterward. SSD reads, CUDA allocation,
and verification are outside the timed interval. The test reuses a
small warm payload set, with one host thread supplying both cards.

Three independent process runs each measured pageable, pinned, pinned,
pageable on GPU 0, on GPU 1, and across both GPUs. There are six results
per table cell.

| Devices | Pageable median (min–max), GiB/s | Pinned staging median (min–max), GiB/s |
| --- | ---: | ---: |
| GPU 0 | 25.88 (25.47–26.15) | 21.43 (21.35–21.64) |
| GPU 1 | 25.13 (24.72–25.56) | 19.68 (19.41–19.82) |
| Both, aggregate | 23.34 (23.28–23.49) | 17.69 (17.61–17.70) |

Retain pageable uploads for this loader. Pinned staging was about 24%
slower in aggregate even after removing SSD and allocation from the
timed interval. The staging measurement includes packing expert chunks
into pinned slots and host submission. The earlier 107.09 GiB/s
measurement used already-pinned contiguous buffers and is a separate
copy-engine ceiling. A follow-up should compare already-pinned expert
sources and independent per-GPU submission with the same payloads before
adding routing prefetch. The external `warm-upload` evidence directory
contains the three reports, timings, and GPU inventory.

### Adaptive expert admission

The qualification replayer compares two 80 GiB device caches using a
24/24 split. Both consume the same routes in token order. LRU admits
every expert. The adaptive policy reserves 10% for recent accesses
and uses the remainder for frequency-based admission. When an expert
leaves the recency window, the policy compares its recent frequency
times bytes with that of all the protected entries it would displace.
Both tiers within each device enforce their byte limits. Frequency
counts decay by half every 8,192 or 32,768 accesses per device.

The experiment compares cold starts, repeated arrival sequences, and
a workload change after warming on the original code, prose and document
cases. It counts bytes transferred, resident evictions, and p95 bytes
per continuation position. The latter is a transfer-demand proxy.
Observed stalls depend on storage state, upload scheduling and GPU
execution. The adaptive policy has no access to future routes and no
production cache policy is selected by the replayer.

```sh
python3 test/inkling2_small_route_replay.py
python3 tools/compare_small_admission.py \
  "$WORK/trace-code" "$WORK/trace-prose" "$WORK/trace-document" \
  --epochs 20 --decay-every 32768
```

Generate independent inputs from
`test/fixtures/inkling2-small-route-holdout.json` using the pinned
tokenizer command above. Capture SQL, dispatch and calendar traces
with the same CPU profile. To test a stream change, pass those three
capture directories as positional arguments, then pass the original
capture directories to `--warmup-trace` with `--warmup-epochs 5`.
Warmup requests affect the cache state and their bytes are excluded
from the measured holdout results.

The three new core-1 CPU captures added 219 positions (75 SQL, 65
dispatch, 79 calendar), giving 427 distinct positions across six
requests. The CPU jobs ran in parallel for up to 22:47 and left vLLM
online. The repeated stress run covered 8,540 positions by replaying
those six requests 20 times and rotating their arrival priority.

| Scenario | LRU mean MiB per continuation | Adaptive mean MiB, 8,192 decay | Adaptive mean MiB, 32,768 decay |
| --- | ---: | ---: | ---: |
| Fresh holdout, cold cache | 709.50 | 756.26 | 963.56 |
| Fresh holdout, after five original epochs | 696.26 | 765.61 | 899.19 |
| Original workload, repeated warm epochs | 893.34 | 914.80 | 557.73 |
| Six-workload mix, repeated warm epochs | 894.33 | 893.40 | 792.91 |

Warm rows exclude the first epoch. On the repeated six-workload mix,
slow decay raised continuation hits from 88.14% to 89.50%, reduced
transfer payload by 11.3%, and cut evictions per epoch by 17.2%.
The median per-epoch p95 continuation payload declined from 1,600.38
to 1,435.22 MiB. On the independent cold holdout, slow decay increased
payload by 35.8%. It also increased payload by 29.1% after switching
from the original workloads. Keep LRU as the default. Slow decay is
a candidate for a stable, known workload after qualification with
longer independent sequences and live transfer measurements.

The raw captures and replay results are under `adaptive-admission`
in the pinned reference evidence directory.

### CUDA projection qualification

The standalone split driver can use a separate CUDA projection library through
its private, synchronous projection callbacks. It runs the attention and router
BF16 matrix projections and the eight selected experts on GPU. The caller
retains top-k ranking, expert accumulation, attention scores and convolution
state, depth mixing, and the output head. The existing Mini BF16 projection and packed weight
decode helpers are shared. Small's reference NVFP4 and MXFP8 expert
matrices accumulate in FP32, with FP32 activations between the two
matrices. Host scratch and device scratch stay local to the qualification
process. Each expert currently uploads through a temporary device buffer.

The initial use of Mini's general NVFP4 linear path kept expert choices
and argmax tokens but exceeded the existing FP32 layer tolerances. That
path converts activation terms to FP16 inside its dot products. The
Small qualification path keeps the operations in FP32 and reuses the
exact packed-format conversion primitives, with Mini's maintained path
preserved.

From the repo root, after building the standalone probe above:

```sh
/usr/local/cuda/bin/nvcc -std=c++20 -O3 \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Icuda -Isrc test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu \
  -o "$WORK/cuda-projections.so"
python3 test/inkling2_small_text.py "$MODEL" "$VERIFIED" "$WORK/small-text.so" \
  "$NATIVE_CAPTURE" --layer-cut 24 --cuda-projections "$WORK/cuda-projections.so"
python3 tools/inkling2_small_reference.py compare "$CACHED_REFERENCE" "$NATIVE_CAPTURE" \
  --rms 0.001 --max-abs 0.02 > "$COMPARISON"
```

This gate exercises GPU projections across both layer ranges on one GPU. CUDA
attention state, a device-resident frame across layer calls, and
integration with the tiered loader are required for an end-to-end
two-GPU decode benchmark.

On core-1, the final GPU projection run passed all 882 pinned FP32 tensor
checks, all 288 expert route lists, and all six greedy token checks.
The worst vocabulary logit delta was 7.06e-5. The complete short
qualification took 14.82 seconds, including host and checkpoint work.
It is a teacher-forced fixture using a single GPU and does not measure
serving throughput. The report is `cached-vs-cuda-projections.json`.
The original approximate NVFP4 comparison is retained as
`cached-vs-cuda-experts.json` in the same external evidence directory.

The 29-position mixed CPU/CUDA route replay also matched all 1,392 CPU
route lists. The standalone CPU-only rerun remained byte-identical to
the prior split reference. These checks ran on core-1 with vLLM online,
and the service health endpoint returned HTTP 200 after qualification.

### Device-resident attention and sequence state

The standalone driver accepts `--cuda-attention` alongside the existing
`--cuda-projections` flag. The device sequence handle owns FP32 K/V,
key and value convolution rings, and the post-attention and post-MLP
convolution rings for every layer. The corresponding host history
allocations are skipped. The handle enforces position order and capacity
per layer and per convolution branch, and the driver destroys it with
its lane. A failed operation invalidates the device sequence.

The reference CUDA attention path reuses Inkleberry's BF16 matrix
projection. The Small-specific kernel applies query and relative
clipping, grouped-query head mapping, the sink-normalized causal
attention score, and the output gate against FP32 device state. It
also handles static and dynamic key and value convolution. The
qualification kernel favors clear numerical behavior over throughput.
The existing CPU assembly still computes depth mixing, normalization,
expert ranking and accumulation, and the vocabulary head. The device
history stays on one selected GPU. The CPU 24/24 handoff still copies
its activations on the host.

On core-1, use the CUDA 13 toolkit and the same CPU and CUDA projection
builds as above:

```sh
/usr/local/cuda/bin/nvcc -std=c++20 -O3 --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Icuda -Isrc test/inkling2_small_cuda_attention.cu cuda/kernels_gemv.cu \
  -o "$WORK/cuda-attention.so"
python3 test/inkling2_small_cuda_state.py "$WORK/cuda-attention.so"
python3 test/inkling2_small_text.py "$MODEL" "$VERIFIED" "$WORK/small-text.so" \
  "$NATIVE_CAPTURE" --layer-cut 24 --cuda-projections "$WORK/cuda-projections.so" \
  --cuda-attention "$WORK/cuda-attention.so"
python3 tools/inkling2_small_reference.py compare "$CACHED_REFERENCE" "$NATIVE_CAPTURE" \
  --rms 0.001 --max-abs 0.02 > "$COMPARISON"
```

The driver currently limits a sequence to the allocated capacity and
a maximum of 1,024 positions. Long-context window rollover and native
two-device execution require separate qualification.

On core-1, the device-state capture passed all 882 pinned FP32 tensor
checks, all 288 expert route lists, and all six greedy token checks.
The maximum absolute logit difference was 7.82e-5. A separate
29-position replay matched all 1,392 CPU route lists. The standalone
CPU-only capture stayed byte-identical to the earlier split capture.
The device test interleaved two live sequence handles and checked K/V
isolation, independent convolution branches, position bounds,
duplicate rejection and fresh state after recreation. vLLM stayed
online and returned HTTP 200 after qualification. The comparison files
are `cached-vs-cuda-attention.json` and
`cuda-attention-route-comparison.json` in the reference evidence
directory.

### Live two-GPU tiered greedy decode

The standalone driver can assign layer ranges to two physical GPUs and
hold each range's K/V and convolution history on its owner. Attention
projection matrices stay resident for the sequence with
`--resident-dense`. `--device-head` keeps the BF16 output head resident
on the second GPU. A per-device LRU retains compressed expert matrices
and scales. Device misses consult the shared host LRU, then the pinned
SafeTensors files. VRAM and RAM budgets remain independent and
configurable. The device reserve protects free memory on insertions.

The 24/24 handoff invokes an actual CUDA peer copy for the 90 KiB frame.
The current driver still assembles the frame and performs depth mixing,
normalization, routing top-k, expert accumulation, and greedy selection
on the host. The handoff therefore includes upload and download around
the peer copy. Expert weights continue to use their original quantization.

Build the current standalone probe as above. Build the combined CUDA
qualification library using the existing kernels and both Small adapter
translation units:

```sh
/usr/local/cuda/bin/nvcc -std=c++20 -O3 --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu \
  -o "$WORK/cuda-tiered.so"
python3 test/inkling2_small_text.py "$MODEL" "$VERIFIED" "$WORK/small-text.so" \
  "$NATIVE_CAPTURE" --profile cpu-avx2-fp32-v1 --layer-cut 24 \
  --cuda-projections "$WORK/cuda-tiered.so" --cuda-attention "$WORK/cuda-tiered.so" \
  --cuda-gpu 0 --second-gpu 1 --resident-dense --device-head \
  --expert-vram-mib 81920 --expert-ram-mib 196608 --reserve-vram-mib 8192
```

With no generation flags, this runs the two pinned reference cases.
Use `--prompt-ids` with token IDs from the pinned tokenizer, plus
`--generate 48 --repeat 2` to measure a greedy request and its repeat.
The prefill interval includes the first generated token, attention
matrix upload, and the first output-head use. Decode measures greedy
tokens after the first token. The repeat starts with fresh sequence
state and keeps expert caches and the output head. State and attention
weights are reallocated for the new sequence. The JSON reports
per-step latency and cache counters.

The core-1 numerical gate used 2 GiB of expert VRAM per GPU and
16 GiB of expert RAM to exercise eviction and reload. All 882 tensor
checks, 288 expert route lists and six greedy token checks passed.
The maximum logit delta was 6.32e-5. This run observed 861 RAM hits
after device misses and 1,827 backing-file requests.

The 80 GiB per-GPU, 192 GiB RAM generation run used a 25-token code
prompt and produced the same 48 tokens twice. Each decode timing
covers 47 tokens after prefill.

| Request | Prefill including first token | Decode | Decode tok/s | p95 inter-token latency |
| --- | ---: | ---: | ---: | ---: |
| First, cold expert cache | 35.55 s | 24.50 s | 1.92 | 900 ms |
| Repeated prompt, expert cache retained | 2.72 s | 5.40 s | 8.70 | 136 ms |

The first request uploaded 111.27 GiB of compressed expert data and
the host loader requested the same payload from the backing files.
Linux charged 40.19 GiB of process storage reads and the loader spent
18.96 seconds in positional reads across the run. The GPU expert
payload peaked at 56.70 and 54.57 GiB on GPU 0 and GPU 1 respectively.
The repeated prompt hit VRAM on every expert lookup. The comparison
is a single-request benchmark with a specific cold and warm cache
state. It does not characterize a new prompt on a warmed service or
multi-request serving.

The raw reports are under `tiered-split-decode` in the reference
evidence directory.

### Warm decode profile on core-1

Nsight Systems 2026.5.2 captured 47 decode steps after prefill for the
same 25-token code prompt. This used the same two GPUs, layer split and
cache budgets as the generation run above. Six unprofiled warm repeats
measured **9.02 tok/s median** (8.87–9.02). The traced repeat measured
8.44 tok/s, 6.4% below the control median. All seven warm runs produced
the same 48 tokens and uploaded zero expert bytes.

| Trace component | Time | Share of traced decode |
| --- | ---: | ---: |
| Attention state kernel | 2.640 s | 47.4% |
| Expert linear kernels | 0.574 s | 10.3% |
| BF16 linear kernels | 0.391 s | 7.0% |
| Other GPU kernels | 0.037 s | 0.7% |
| GPU copy engines | 0.378 s | 6.8% |
| Neither GPU work nor CUDA runtime call active | 0.994 s | 17.8% |

Total traced wall time was 5.570 s. Either GPU was active for 4.020 s.
The kernel and copy intervals did not overlap. The host spent
4.552 s inside CUDA runtime calls, including 4.336 s in
`cudaMemcpyAsync` and 0.012 s in explicit stream synchronization.
Host API time overlaps device execution. The combined interval union
was 4.576 s, so CUDA API time cannot be added to GPU time or taken
as isolated transfer cost. The 0.994 s outside both intervals includes
CPU work and possible scheduling gaps.

The trace recorded 8.88 GB host-to-device, 0.50 GB device-to-host and
4.33 MB peer-to-peer. The next experiment should parallelize the
one-block attention state kernel while holding expert placement
constant. A 2× speedup for that kernel alone would remove about 24%
of this traced step time if the rest stays constant. Verify attention
states, expert routes, logits and greedy output against the pinned
reference before measuring speed with interleaved unprofiled controls.

The control runs, annotated harness, SQLite trace, Nsight summaries
and interval analysis are in `warm-decode-profile` in the reference
evidence directory.

### Parallel FP32 attention A/B on core-1

The Small CUDA probe now uses Mini's head-wise block decomposition.
Each block computes one attention head. Threads compute scores for
different positions and accumulate different output channels. Each
score dot product, softmax sum and per-channel value sum keeps its
original FP32 accumulation order. KV stays FP32 and the probe is
built with `--fmad=false`. Define `IFN_SMALL_SCALAR_ATTENTION` when
building the CUDA qualification library to select the scalar control.

The parallel capture matched the prior scalar capture byte for byte
across the pinned tensors and had the same manifest. It also passed the
882 comparisons against the pinned reference, matched all 288 expert
route lists and all six greedy checks. Maximum absolute logit
difference against the independent reference was 6.32e-5.

The same 25-token prompt and 48-token output were used for each group.
Each group loaded the expert cache once and measured six warm repeats
with 47 timed decode steps. The CUDA projection and CPU libraries,
layer split, and expert budgets stayed fixed.

| Run order | Warm decode median | Min–max | Median per-run p95 token interval |
| --- | ---: | ---: | ---: |
| Scalar before | 9.078 tok/s | 9.073–9.084 | 131.57 ms |
| Parallel | 16.738 tok/s | 16.709–16.787 | 60.30 ms |
| Scalar after | 9.099 tok/s | 9.082–9.108 | 131.21 ms |

Parallel decode was 84% faster against the faster scalar median.
Every warm run produced the same 48 tokens with zero expert uploads.
This tests short-context, warm-cache decode on two Blackwell GPUs.
It leaves long context, window rollover on the parallel GPU path,
cold-cache comparisons and post-change kernel attribution open.

Capture manifests, raw generation timings, and comparison results are
in `attention-parallel-ab` in the reference evidence directory.

### Parallel attention follow-up trace

The 25-token prompt and 47 timed decode steps from the previous profile
were repeated after the parallel attention change. The trace matched the
prior 48 output tokens. Traced wall time was 2.995 s.

| Component | Total time across the trace |
| --- | ---: |
| Attention state kernel | 0.078 s |
| Expert linear kernels | 0.573 s |
| BF16 linear kernels | 0.391 s |
| GPU copy engines | 0.370 s |
| Neither GPU work nor CUDA runtime call active | 0.991 s |

The trace still recorded 76,798 asynchronous copy calls and 8.88 GB of
host-to-device traffic. The BF16 router matrix is re-uploaded in the
generic projection path. At 384 × 4,608 BF16 values per layer and 2,256
layer invocations, router matrices alone account for approximately
7.98 GB of expected transfers. The CUDA API time includes time waiting
for prior GPU work and overlaps the interval of device execution.

The cache-hit experiment keeps the input, intermediate vectors and
ordered FP32 expert sum on the GPU for the full selected group. Enable
it in the qualification driver with `--resident-group`. The host
continues to rank the route and own cache residency and eviction. Any
missing expert keeps the complete group on the existing per-expert
path. This isolates the synchronization and activation-transfer effect
from a router or cache-policy change.

The warm resident-group control/candidate/control run used six samples
per group. The two controls measured 16.612 and 16.682 tok/s median,
and the candidate measured 17.505 tok/s. Median per-request p95 token
latency changed from 60.8 ms in the trailing control to 57.9 ms.
All 18 runs matched all 48 output tokens. Each warm candidate request
used the grouped path for every layer visit in prefill and decode
(3,456 groups) and uploaded zero expert bytes. The paired controls
used the same libraries and disabled only grouping.

The existing qualification capture matched its scalar predecessor
byte for byte and passed all 882 pinned numerical comparisons. This
capture uses a smaller cache to exercise the fallback. The warm
generation sample exercises the grouped path. Neither sample is a
qualification of GPU top-k ranking or CUDA graph replay.

The next device-residency experiment should keep router matrices
resident while retaining host ranking. That separates weight-transfer
savings from a numerical change to ranking. A graph for the expert
group needs stream-ordered descriptor updates and cache pointers
that remain live through replay completion. Capturing a graph per
expert combination would couple graph lifetime to cache eviction.

A code/prose/code/prose replay used 48 GiB of expert VRAM per GPU to
exercise misses. Both modes matched all 192 generated tokens and
uploaded the same expert bytes per request (111.86, 86.80, 84.40 and
86.80 GiB, including prefill). The candidate used 988–1,176 resident
groups per request and retained the fallback for the remaining visits.
Decode wall time varied materially across the runs, so this replay
qualifies mixed hit/miss behavior without a throughput claim.

### Local window rollover and longer-context traces

The diagnostic GPU path accepts up to 4,096 positions. Each local layer
uses a ring capped at 1,024 positions. Every sixth layer keeps full FP32
history for the request. The CPU diagnostic cap remains 1,024.
The long prompts repeat the same code token fixture and execute real
prefill followed by 47 timed decode steps.

| Prompt tokens | Traced decode wall | Attention kernel time | GPU copy time | Expert uploads, prefill and decode |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 2.995 s | 0.078 s | 0.370 s | 0 GiB |
| 1,010 | 4.374 s | 1.131 s | 0.531 s | 113.37 GiB |
| 2,048 | 4.634 s | 1.320 s | 0.563 s | 248.82 GiB |

At 1,010 prompt tokens, the scalar comparison ran parallel attention
through position 1007 and switched to scalar FP32 at position 1008.
All 48 output tokens matched both parallel runs across the local
window rollover. Both 2,048-token runs matched all 48 output tokens.
These are greedy agreement checks for the fixed fixture. Long-context
retrieval quality and the full 4,096-position cap were outside this run.

The SQLite traces, qualification comparisons, raw timings and run
commands are in `parallel-attention-reprofile` in the reference
evidence directory.

### Router residency and comparison with Strata and Basalt

[Strata's Inkling CUDA runner](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/inkling2/cuda/ink_runner.cuh)
takes device pointers to the router weights and biases from its placed
trunk. The CUDA router computes top-k on the device. Its peer path can
send activations and routing metadata to the second device with stream
events. The separate hybrid path uses a CPU work queue for experts
outside device memory.

[Basalt's Inkling session](https://github.com/jesdga95/basalt/blob/cd902c868f0fd4c909e325a3002ba929ee2e254a/src/models/inkling2/session_forward.cpp)
keeps routing and expert planning on the device. The device plan
uses a table of expert locations and can hand selected RAM experts
to a CPU pool alongside GPU work. Its runner can also estimate
the next visit's route on a separate stream for prefetch. Basalt's
[Inkling notes](https://github.com/jesdga95/basalt/blob/cd902c868f0fd4c909e325a3002ba929ee2e254a/docs/models/inkling2.md)
describe decode-window graphs and compact KV formats for Mini. These
source observations cover engine structure. We did not benchmark
either engine on this Small checkpoint.

Small's `--resident-router` experiment keeps one immutable BF16
matrix per layer on the assigned GPU. This adds 81 MiB per device
for a 24/24 split. The existing GEMV, host ranking, cache policy,
expert ordering, and FP32 KV are shared by both arms of the A/B.
The router allocations live for the probe process and count toward
the memory used alongside the expert cache.

The A/B on core-1 used the same 25-token code prompt and 48 greedy
output tokens as the resident expert group benchmark. All three arms
enabled resident expert grouping. Each arm ran six warm samples after
a cache-filling request.

| Run order | Warm decode median | Min–max | Median per-run p95 token interval |
| --- | ---: | ---: | ---: |
| Router streamed before | 17.263 tok/s | 17.210–17.323 | 58.47 ms |
| Router resident | 20.911 tok/s | 20.758–20.924 | 48.43 ms |
| Router streamed after | 16.699 tok/s | 16.586–16.778 | 60.40 ms |

Router residency improved decode by 21.1% against the faster control.
The 18 warm samples and two traced samples matched every output token
and uploaded zero expert bytes. The pinned layer, route and logit
capture matched the earlier capture byte for byte and passed all 882
reference comparisons. The paired traces each covered 47 decode steps.
Host-to-device copies fell by 2,256 calls, from 8.589 GB to 0.605 GB.
Summed device-side time for those copies fell from 392.8 ms to 33.1 ms.
Device-to-host traffic stayed at 211.7 MB, reflecting the remaining
host boundaries. Both traces recorded 104,575 kernel launches across
47 token steps. The resident trace spent 230.8 ms in launch API calls
and 1.103 s in asynchronous copy API calls. The latter includes waits
for preceding GPU work. This result measures a short prompt with a
warm expert cache.

The next device change worth measuring is a router-to-expert path that
reads an on-device residency table and returns only miss information
to the existing loader. Keep ordered accumulation through device
completion and exercise eviction while the table is active. Once the
metadata lifetimes and miss path are qualified, capture a stable layer
group in a CUDA graph and measure its incremental gain.

### GPU top-k with a stream-ordered expert table

The standalone CUDA probe exposes `--device-route` with resident router
weights and a bounded device expert cache. It computes the existing BF16
router GEMV and FP32 sigmoid, bias, top-k and coefficient normalization
on the owning device. Selection uses the same tie rule as the CPU
reference. Expert accumulation runs in ascending ID order. A captured
row includes router logits for comparison. Generation returns selected
IDs, coefficients and a miss mask while keeping the MLP input on-device.

The table contains descriptors for the 384 experts of each layer.
The host owns residency and LRU order. It publishes a descriptor after
the upload completes. It clears the descriptor on the owning stream
and waits before freeing the weight allocation. The all-hit path uses
the table directly. The miss path runs the existing synchronous expert
loop, using the existing RAM and backing-file cache for entries that
are absent from VRAM.

The first version reads a compact route packet before launching the
all-hit group. This avoids launching a full expert group on a miss and
keeps the existing cache policy testable. It leaves one host decision
per layer even when all experts are resident. A conditional CUDA graph
can move that decision onto the GPU later while preserving the explicit
miss and eviction protocol.

On core-1, all 882 pinned comparisons passed with identical expert
route lists. The maximum absolute logit difference against the pinned
reference was 6.94e-5. The 2 GiB expert-cache qualification forced
misses and eviction on both devices.

| Run order | Warm decode median | Min–max |
| --- | ---: | ---: |
| Host routing before | 21.925 tok/s | 21.871–21.963 |
| Device routing and lookup | 19.557 tok/s | 19.521–19.588 |
| Host routing after | 21.952 tok/s | 21.876–21.977 |

All 18 timed warm runs agreed on the complete 48-token output. The
device route is 10.9% slower against the faster control and stays
opt-in. This A/B changes both route selection and descriptor lookup.
It does not attribute the regression to an individual kernel or API
call. The default probe keeps the host-ranked path.

The mixed code/prose replay used 48 GiB of expert VRAM per GPU and
matched all 192 output tokens. Host and device routing reported
identical expert hit, miss, eviction, and upload counts for every
request. The device arm took the resident path for 988–1,176 groups
and the fallback for 2,325–2,468 groups per request. Mixed wall times
varied, so this run qualifies behavior rather than throughput.

Raw timings, cache counters, reference comparison, and reproduction
commands are in `device-route-ab` in the reference evidence directory.

### Parallel expert selection on the Small CUDA probe

The optional device route now uses one warp to select the eight experts
from 384 candidates. Each lane examines twelve candidates. The reduction
compares rank first and breaks ties by lower expert ID. All lanes add the
winning sigmoid scores in rank order, then the eight winners scatter to
ascending expert IDs. Bias affects rank alone. The driver still waits for
the route packet before dispatch and owns eviction. There is no change
to Mini, the public provider or the default Small routing policy.

Run the checkpoint-free tie and empty-table regression with the
projection library above on a reserved idle GPU.

```sh
python3 tools/run_cuda_smoke.py "$CUDA_HOME/lib64" python3 -B \
  test/inkling2_small_cuda_route.py "$WORK/cuda-projections.so"
```

The two RTX PRO 6000 Max-Q GPUs on core-1 ran the same pinned model
with layer cut 24, 192 GiB expert RAM, 80 GiB expert VRAM per GPU and
8 GiB reserve per GPU. Both arms used resident dense projections,
router and expert groups, device attention and the device head. The
serial selector came from `c9b0e1e`. Both builds used CUDA 13.5 for
`sm_120a` with `--fmad=false`. The pinned comparison with a smaller
2 GiB expert budget passed all 882 rows, with zero route differences
and maximum absolute logit error 6.94e-5.

Each Nsight Systems capture covers the second generation's 47 decode
steps, excluding prefill and the first output token. All times below
are summed milliseconds over 2,256 layer visits.

| Region | Serial selection | Warp selection |
| --- | ---: | ---: |
| Selection, ordered scatter and residency lookup | 169.871 | 9.405 |
| Device transfer of 68-byte route packets | 1.363 | 1.357 |
| Host time in route copy API, including waits | 194.339 | 43.209 |
| Explicit stream sync after route copies | 0.873 | 0.885 |
| Expert linear kernels including descriptor access | 693.990 | 693.079 |

Host and device times overlap. The selector fell from 75.30 to
4.17 microseconds per layer. The copy call still waits for preceding
work. The trace cannot separate pointer lookup from the surrounding
kernel arithmetic. A conditional graph could remove the host decision
on hits, but its maximum benefit depends on how much waiting overlaps
with useful GPU work.

The unprofiled runs used a 25-token code prompt and 48 greedy output
tokens. The first run warmed the weight caches in each process. The six
measured requests each started a new sequence. TTFT includes setting up
lane-local weights during execution and predicting the first token.
Decode excludes that token. p95 pools the remaining 282 intervals per arm.

| Routing in run order | Median tok/s | Range | p95 ms | Median TTFT s |
| --- | ---: | ---: | ---: | ---: |
| Host | 21.516 | 21.479–21.712 | 46.97 | 1.594 |
| Serial device | 19.196 | 19.073–19.220 | 52.64 | 1.732 |
| Warp device | 20.560 | 20.488–20.593 | 49.31 | 1.644 |
| Serial device | 19.106 | 19.074–19.151 | 52.91 | 1.736 |
| Host | 21.199 | 21.189–21.218 | 47.76 | 1.609 |

All 30 warm generations agreed on all 48 tokens. Warp selection improved
decode by 7.1% against the faster serial device control. The bootstrap
95% interval for the median rate ratio was 1.067–1.075 (10,000 resamples,
seed 384). Both host controls remained faster. Keep host ranking as the
default. These numbers characterize a short, warm, fully resident working
set. They do not measure throughput under sustained expert misses.

At 48 GiB of expert VRAM per GPU the alternating code and prose
replay matched all 192 generated tokens and per-device hit, miss,
eviction and upload counters. Sampled GPU memory across the profile
and timing runs peaked at 66,540 and 65,222 MiB. The raw traces remain
on core-1 under `warp-route-ab.iO4QOv` in the CUDA expert workspace.
The local reference evidence directory contains `warp-route-ab` with
the commands, summaries, timing samples, GPU telemetry and library hashes.

### Small MTP target input sensitivity

The separate `mtp.safetensors` on core-1 has SHA-256
`3b265640ec84ba66e928a2844c4c022c94be731336b0f63755a20a247bfd2a36`.
Pin it independently because the main shard index excludes this file.
The Small configuration specifies five draft layers, an eight-position
block, a rank-256 Markov head and eight target taps. Its BF16 fuse matrix
has six rows and eight columns. Mini's CUDA kernel specializes four rows
and four columns. Keep Mini's launch and layout unchanged.

```sh
python3 -B test/inkling2_small_mtp.py "$MODEL" "$CACHED_REFERENCE" "$NATIVE_CAPTURE"
```

This standalone test applies the same high-precision mix to the pinned
Transformers target capture and the Small CUDA target capture. It assumes
visit inputs at 5, 11, 17, 23, 29, 35 and 41 (outputs of zero-based layers
4 through 40 at intervals of six), plus the final normalized state at 48.
That assumption follows the visit-input convention used in Basalt's
`src/models/inkling2/session_forward.cpp`. Each row uses softmax over
taps followed by RMS normalization and the corresponding checkpoint
scale. The existing target capture contains only the last position of
each probe. It cannot reconstruct an entire draft KV history.

Across six probes and six mixes all 36 comparisons passed. Maximum RMS
error was 1.85e-5 and maximum absolute error was 7.26e-5 (rounded up).
A corrupted draft file was rejected and substituting zeros for a layer-4
row failed the comparison. This bounds the effect of target drift under
the assumed formula. Independent draft traces must still establish tap
placement, normalization, proposal logits and verification semantics before
claiming MTP support.

### Small generation driver and parallel expert grids

Build the standalone probe with the AVX2 object and define above. Configure the
CUDA build with both the attention and projection translation units, the
shared BF16 kernels, `--fmad=false` and the target architecture. The generation
driver takes the first maximum of the same post-softcap FP32 logits in C,
rejects nonfinite values, and keeps validated layer views for the loader's
lifetime when an explicit RAM tier handles the expert reads. Direct mapped
experts retain the earlier per-layer mapping lifetime. Rebuild the fixture
shared library together with the Python driver.

With `--resident-router --resident-group --device-route`, one 2D grid now
projects all eight selected experts. The second grid dimension indexes
expert slots. Up projection, activation, down projection and reduction
require four launches per resident group, down from 32. Each expert has
private intermediate storage. The final FP32 sum still visits slots in
ascending expert ID order. Any missing expert keeps the entire group on
the existing fallback. The three scratch buffers grow from 51 to 360 KiB
per GPU. This is parallelism within one token.

The paired core-1 run used two RTX PRO 6000 Blackwell Max-Q GPUs, CUDA 13.5,
`sm_120a`, a 24/24 split, 192 GiB expert RAM, 80 GiB expert VRAM per GPU,
8 GiB reserve and resident dense weights, routers, expert groups and head.
All arms used the same 25-token code prompt and a new lane per generation.
First run discarded per process. Reported rates cover 47 tokens after
the first output, six runs per arm. TTFT includes per-lane setup during
prefill and the first prediction. These are native probe measurements,
without HTTP or tokenization.

| Run order | Median tok/s | Range | p95 interval ms | Median TTFT s |
| --- | ---: | ---: | ---: | ---: |
| Host baseline | 21.270 | 21.008–21.378 | 48.70 | 1.483 |
| Native greedy | 23.741 | 23.727–23.771 | 42.64 | 1.488 |
| Native greedy and cached views | 25.932 | 25.906–25.939 | 39.13 | 1.234 |
| Native greedy | 23.751 | 23.736–23.772 | 42.62 | 1.486 |
| Host baseline | 21.115 | 21.091–21.178 | 47.90 | 1.508 |
| Both host changes, warp selector | 24.996 | 24.587–25.019 | 40.92 | 1.273 |
| Same with parallel expert grids | 29.859 | 29.752–29.868 | 34.01 | 1.109 |
| Both host changes, warp selector | 25.001 | 24.647–25.025 | 40.69 | 1.274 |

The two driver changes improved decode 21.9% over the faster host baseline.
The grid change improved decode 19.4% over the faster warp control (95%
bootstrap ratio interval 1.192–1.207, 10,000 resamples). The combined
device route was 15.1% faster than the improved host route. Keep it
explicit while testing additional contexts and workloads.

All 48 measured generations matched every token, expert hit, miss, group
hit, eviction and upload count. The grid and warp captures each passed
882 reference comparisons with identical routes and a maximum logit
difference of 6.94e-5. All captured FP32 files matched byte for byte
between arms. Just nine layer visits in that capture used a complete
resident group. The generation runs exercise fully warm groups but
compare tokens and counters only. A 32 GiB per-device budget was used
for the short reference capture.

### Two-request layer pipeline

The Small qualification driver can advance one request through layers
0–23 while a second request advances through 24–47. One lock per GPU
protects the stage, including its expert cache, lazy weight uploads and
scratch. The two sequences share a dense weight bank per device and keep
separate attention, convolution and residual state. The first stage copies
the host-visible frame before releasing its lock and acquiring the next.
Both workers join before teardown. RAM is split evenly into two independent
expert caches. This is pipeline parallelism across two requests. Neither
the matrix row count nor the serving scheduler changes.

Use the same dual-GPU command above with `--resident-router --resident-group`
and these arguments in a fresh directory per run. Set `code` and `prose`
to Bash arrays of pinned prompt IDs. Run once with `--repeat 2` and no
pipeline option to obtain the independent greedy sequences.

```sh
--prompt-ids "${code[@]}" --alternate-prompt-ids "${prose[@]}" \
--generate 16 --repeat 7 --pipeline overlap
```

Bracket overlap with two `--pipeline serial` controls using the same frame
copy, weight sharing and fresh histories. Compare both token arrays from
every pair against the two independent runs. The 25-token code and 27-token
prose prompts produce 52 prefill tokens divided by elapsed time through
both first predictions. A barrier starts the decode measurement covering
30 subsequent tokens divided by wall time until both finish. Discard the
first pair in each arm. Intervals below are per-request decode steps.
Stage overlap measures simultaneous ownership, including host and transfer
work. A GPU timeline would be required to infer concurrent kernel time.

| Router and schedule | Median prefill tok/s | Median decode tok/s | Decode min–max | p95 code / prose ms |
| --- | ---: | ---: | ---: | ---: |
| Host serial | 23.58 | 26.18 | 26.07–26.21 | 38.35 / 38.70 |
| Host overlap | 36.32 | 42.71 | 42.45–42.87 | 46.64 / 61.05 |
| Host serial repeat | 23.88 | 26.08 | 26.02–26.17 | 38.86 / 38.68 |
| Device grid serial | 27.03 | 29.72 | 29.61–29.80 | 33.81 / 34.26 |
| Device grid overlap | 40.82 | 48.75 | 48.69–48.92 | 40.72 / 53.39 |
| Device grid serial repeat | 26.95 | 29.70 | 29.65–29.72 | 33.86 / 34.03 |

The last three arms add `--device-route`. Against the faster device serial
control, overlap improved aggregate prefill by 51% and decode by 64%
(95% bootstrap ratio intervals 1.507–1.547 and 1.635–1.645, respectively).
It increased individual decode intervals. Median first predictions arrived
at 1.19 and 1.27 seconds versus 1.12 and 1.92 in the first serial arm.
All 42 pairs including the cold runs matched both independent sequences
for all 16 outputs. Replay the checks with:

```sh
python3 -B test/inkling2_small_pipeline_test.py
python3 -B test/inkling2_small_pipeline.py "$SOLO/generation.json" \
  "$SERIAL/pipeline.json" "$OVERLAP/pipeline.json" "$REPEAT/pipeline.json"
```

All measured pairs had zero incremental expert misses. The cold device
overlap pair spent 31.99 seconds through both first tokens and another
6.19 seconds on decode. First use includes expert admission. Replaying
two prompts measures a favorable working set and cannot predict sustained
performance on changing prompts or concurrent serving latency.
### Small MTP proposal qualification

Use the complete one-token-prompt capture for this test. Each step needs
all committed positions. The other fixture omits an earlier prompt row.
The CPU oracle uses PyTorch 2.11.0+cu130 on CPU and safetensors 0.7.0.
Its inputs are the pinned Transformers capture, the BF16 MTP checkpoint
checked by `inkling2_small_mtp.py` and the target embedding and head.
The CUDA probe reuses Inkleberry's BF16 projection and RMS primitives.
The draft topology and recurrent update were cross-checked against
[Maya's draft description](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_draft.hpp)
and [state update](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_kernels.cu#L5881).

```sh
python3 test/inkling2_small_draft.py "$MODEL" "$VERIFIED" "$REFERENCE" "$WORK/draft"
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Itest -Icuda -Isrc test/inkling2_small_cuda_draft.cu cuda/kernels_inkling.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu -o "$WORK/draft.so"
for source in "$REFERENCE" "$NATIVE_CAPTURE"; do
  python3 test/inkling2_small_cuda_draft.py "$MODEL" "$VERIFIED" "$source" \
    "$WORK/draft" "$WORK/draft.so" || exit 1
done
```

The first comparison fixes the target rows and varies draft arithmetic.
The second also includes drift from the CUDA target. Each compares
three anchors (90, 30, 92) at committed lengths one through three, five
eight-row hidden tensors and seven raw vocabulary vectors per anchor.
Require RMS error at most 0.001, maximum absolute error at most 0.02 and
exact greedy proposals. This test assumes the same draft topology in
both implementations. It cannot independently establish the model
author's intended semantics or the target's acceptance rate.

| Inputs on core-1 | Tensors passed | Proposals matched | Worst RMS | Worst absolute |
| --- | ---: | ---: | ---: | ---: |
| Transformers target | 36/36 | 21/21 | 8.52e-6 | 1.23e-4 |
| CUDA grid target | 36/36 | 21/21 | 1.94e-5 | 2.14e-4 |

The original CUDA probe permitted eight committed positions. These
short captures use full context uploads and host logit copies. The
following section covers live verification with the expanded probe.

### Live greedy verification probe

The standalone target now supports an optional caller-owned archive of the
eight draft inputs per committed position. Each lane captures the seven
visit inputs before their layers execute and the last row after final
normalization. A prompt position needs no vocabulary projection unless it
predicts the first output. Rebuild both fixture libraries. The CUDA draft
accepts up to 128 committed positions with context projections tiled into
at most eight rows. The target and draft can leave different CUDA devices
current, so the draft selects its own weight device at each call.

Use the two-GPU generation command with `--verify-mtp "$WORK/draft.so"`,
`--generate 48 --repeat 14` and the two prompt arrays above. Omit
`--pipeline`. Keep prompt plus generation within 128 positions. The
output directory must be new. After the run, check the first blocks
against the CPU reference with:

```sh
python3 -B test/inkling2_small_verify_test.py
python3 test/inkling2_small_draft.py "$MODEL" "$VERIFIED" "$NATIVE_CAPTURE" \
  "$WORK/live-replay" --replay
```

Each repetition brackets verification with two fresh greedy controls.
Compare the output sequence and a SHA-256 digest covering all post-softcap
target logit vectors. Only the target's confirmed token can advance the
lane. A mismatch discards the suffix and the target correction anchors
the next draft. Full agreement earns one extra target prediction when
the budget and EOS permit. In this serial oracle, no tentative token enters KV or convolution
state. The temporal verifier below has a separate rollback contract.

This serial oracle still pays for every target step plus draft execution,
host logit copies and hashing. Its purpose is to measure acceptance and
bound the speedup available to a grouped verifier. Each block contains
seven proposals. A rejection censors later positions, and the final
block may be truncated by EOS or the output budget.

The expanded draft passed both pinned three-position CUDA comparisons
on core-1. The model-free tests exercise rejection at each offset, full
agreement, EOS, truncation and a changed non-winning target score.
On core-1 at `18c2d6b`, the live comparison used the 24/24 split,
80 GiB expert VRAM per GPU, 192 GiB expert RAM, device routing and the
existing parallel grids with refill disabled. Each of 14 trials started
three new lanes in order, first greedy, then serial verification, then
greedy again. Trials alternated code and prose. All 42 runs produced 48 tokens.
Every prediction matched within its triple, including the SHA-256 over
the complete post-softcap FP32 logit vectors. Both prompts matched the
previous 16-token standalone runs. Code matched its earlier 48-token
grid run. All seven first-block proposal IDs per prompt matched the
independent FP32 PyTorch replay at 25 and 27 committed positions.

| Prompt | Leading greedy tok/s | Serial verification tok/s | Trailing greedy tok/s | Median draft ms/block |
| --- | ---: | ---: | ---: | ---: |
| Code | 14.50 | 24.09 | 28.97 | 19.40 |
| Prose | 14.05 | 23.98 | 28.93 | 19.54 |

Medians cover six measured runs of each arm per prompt after discarding
its first triple. Decode covers 47 steps after the initial prediction.
The leading control pays for switching workloads. The trailing warm
control is faster than verification. No speculative speedup is established.

Each prompt consumed 17 proposal blocks, with 31 accepted IDs. Code
needed 15 corrections and one bonus token, prose needed 16 corrections.
Both final blocks ended at the token limit. Across the first 16 complete
blocks per prompt, 22 of 32 matched the first proposal, 16 matched the
first two and seven matched the first three. Only one matched all seven.
These are repeated greedy sequences on two prompts. A target verifier
should test short widths before paying for eight target rows. Shortening
the block also changes the next anchor, so these counts cannot predict
the performance of a new width.

### Expert reuse across target positions

Replay six pinned AVX2 teacher-forced traces in the order code, document,
prose, calendar, dispatch and SQL. There are 190 prompt positions and
237 continuation positions. Split layers at 24 and give each device an
80 GiB expert LRU. Start cold and repeat once without clearing the caches.

```sh
python3 tools/inkling2_small_blocks.py \
  "$ROUTES"/avx2-fixed-{code,document,prose} \
  "$HOLDOUT"/holdout-{calendar,dispatch,sql} --vram-gib 80 80 --width 1 2 4 8
python3 -B test/inkling2_small_route_replay.py
python3 -B test/inkling2_small_refill.py
```

Group consecutive positions within a phase and request, then visit layers
in order and rows in causal order within each layer. Count each selected
expert once per layer per block to estimate how much repeated weight
traffic a fused kernel could avoid. Independently simulate every LRU
access in execution order, including repeated selections. GPU payloads
exclude the two NVFP4 FP32 denominators held on the host.

| Width | Repeated prompt bytes | Repeated continuation bytes | Second-pass prompt uploads GiB | Second-pass continuation uploads GiB |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0% | 0% | 185.19 | 155.39 |
| 2 | 16.42% | 13.89% | 185.21 | 155.19 |
| 4 | 29.80% | 26.19% | 185.83 | 155.22 |
| 8 | 41.22% | 38.99% | 185.18 | 155.43 |

Repeated weight selections give a potential reduction in GPU reads.
Changing visit order alone barely moves host-to-device traffic. The
continuation replay assumes known inputs. It does not account for
discarded speculative rows or measure kernel bandwidth.

At width one, all eight experts were resident at entry for just 38.05%
of prompt groups and 51.95% of continuation groups on the second pass.
The experimental `--device-route --refill-group` path resolves the group
in scalar LRU order, then retries the existing GPU route and grid once.
It checks IDs and coefficients byte for byte and rejects a remaining miss.
A group that exceeds the budget or available memory takes the original
fallback. Initial misses remain in `route_misses`, with successful retries
reported separately in `refilled_groups`. A full hit still needs one pass.

A host simulation of the CUDA calls exercised the actual cache driver
over both passes. All 23,409 initial misses out of 40,992 groups could
refill. Total uploads matched the LRU model at 827,069,792,256 bytes,
as did hit and eviction counts and final order. This excludes real
allocation pressure, CUDA arithmetic and timing. A fully warm working set cannot measure this change.

#### CUDA refill decision on core-1

Keep refill disabled by default. At `18c2d6b`, a 2 GiB expert budget
per GPU with 16 GiB RAM forced all 336 route groups to miss. Both
arms passed 882 pinned comparisons with zero route differences. Every
captured FP32 file matched byte for byte. All 336 retries succeeded.

For timing, use the same GPU grid generation setup and code prompt as
above, with 32 GiB of expert VRAM per GPU and 192 GiB expert RAM.
Run `--generate 16 --repeat 7` three times in fresh processes, adding
`--refill-group` only to the middle arm. Each rate covers six runs
after the first. Prefill counts 25 inputs through the first prediction,
decode counts the remaining 15 outputs.

| Arm | Prefill tok/s median [range] | Decode tok/s median [range] |
| --- | ---: | ---: |
| Fallback | 4.84 [4.60–4.93] | 6.93 [6.59–7.52] |
| Refill | 5.16 [4.95–5.42] | 6.49 [6.03–7.64] |
| Fallback repeat | 5.49 [5.44–5.51] | 7.30 [7.26–7.32] |

All 21 generations matched their corresponding greedy controls and
cache counts. Each measured run uploaded 69.95 GiB across both GPUs.
All 1,593 missed groups per measured refill run used the grid. The
prefill ratio intervals against the two controls were 1.034–1.122 and
0.908–0.974, showing substantial control drift. Decode ratio intervals
were 0.839–1.045 and 0.836–0.992. The retry adds another routing pass
and leaves transfer volume unchanged. Neither phase cleared both controls.
All reported ratio intervals use 10,000 bootstrap resamples at 95%.

### Mixed prefill and decode qualification

The original paired runs above measured decode once both prompts were
ready. Their interval timer started at the beginning of each decode
step. Replaying the six warm GPU-routed overlap pairs shows the faster
lane waited a median 79.47 ms between its first prediction and the end
of the prefill phase. The median lower bound on its first output gap
was 113.17 ms, including the first decode step. These values come from
the per-run prefill duration minus that lane's TTFT, then adding its
first step duration before taking the second median. The earlier p95
step durations exclude this stall.

Use `--pipeline mixed` with the same two prompts and cache settings.
Each lane starts decoding after its own first token. The stage locks,
shared weights, private sequence histories and cohort teardown remain
unchanged. No lane is replaced during the run. The two barrier modes
still report separate prefill and decode rates. Mixed execution has
no disjoint phases, so it only reports end-to-end throughput.

New captures record `wall.seconds` from dispatch through both completions
and count both first outputs in `wall.tokens`. Each lane's intervals now
measure consecutive emissions, including scheduling waits. Compare
`overlap → mixed → overlap` on wall throughput, both TTFTs, first gaps
and subsequent per-lane intervals. Require exact standalone outputs and
verify the complete timelines with `test/inkling2_small_pipeline.py`.
Use fresh captures for all three arms. Legacy files lack wall timing.

The host regression holds the longer prompt on stage two until the
other lane begins decoding on stage one. It exercises unequal output
lengths and EOS. On core-1 with the same two prompts, 24/24 split,
80 GiB expert VRAM per GPU, device routing and refill off, all 21 pairs
at `18c2d6b` matched both independent 16-token sequences. Each arm
discards its first pair. The six remaining pairs had zero device misses.

| Schedule | Wall tok/s median [range] | Median TTFT code / prose ms | Median first gap ms | p95 all gaps ms |
| --- | ---: | ---: | ---: | ---: |
| Overlap | 16.26 [15.96–16.69] | 1250 / 1330 | 116 / 56 | 115 / 55 |
| Mixed | 16.28 [14.16–17.00] | 1254 / 1358 | 37 / 41 | 50 / 49 |
| Overlap repeat | 15.77 [13.48–16.74] | 1285 / 1372 | 122 / 56 | 115 / 55 |

Wall rates include both prompts and count 32 output tokens. First gap
means the elapsed time between the first and second output of one lane.
Mixed execution reduced this gap on both lanes. The 95% bootstrap
intervals for median wall throughput ratios against the two controls
were 0.911–1.042 and 0.934–1.187. Neither establishes a throughput gain.
Keep this an option in the Small qualification driver. Two short prompts
do not establish fairness under sustained or asymmetric load.


## Temporal target verification for Small

Use the serial verification command above with `--target-width 2`,
`3` or `4` and a separate output directory for each width. Rebuild the
Small text and CUDA fixtures together. The default width of one keeps
the serial oracle. Width counts positions in **one sequence**. It has
no effect on Mini, serving, or the two-request pipeline.

Each block takes the last emitted token and up to width minus one
proposed tokens. The native driver loads each layer once, advancing
its rows in causal order before moving to the next layer. Each position
has its own activation frame and depth residuals. Attention and expert
math still run per row. The output head shares a BF16 weight read
across rows using the existing CUDA projection kernel. FP32 softcap
and greedy selection use the same code as the controls.

A mismatch commits the input that predicted the correction. The
correction itself becomes the next anchor. A fully accepted prefix
earns the last target prediction as a bonus. EOS and the output budget
truncate the block. The draft sees only committed taps. Hash only the
committed logit vectors, including the anchor prediction from prefill.

The fixture permits at most 128 positions, below the first KV window
rollover. Replaying a rejected suffix overwrites its KV and tap rows.
Both convolution branches and K/V retain six slots, enough for three
live lags after discarding up to three tentative inputs. Each stage
checks all layer cursors after synchronous completion. Commit advances
a monotonic floor. Any failed stage commit aborts the entire lane.
This does not qualify rollback across a sliding-window wrap.

### Two-GPU qualification on core-1, 2026-12-13

The same pinned Small checkpoint, CUDA draft, two RTX PRO 6000 cards,
24/24 split, 80 GiB expert budget per GPU and 192 GiB host cache as the
serial qualification. Device routing enabled, refill disabled. Each width
started a fresh process. Fourteen trials alternated code and prose with
fresh lanes in greedy → grouped → greedy order. All 42 triples matched
the prior serial capture and both adjacent controls for all 48 output
IDs and the digest of all committed FP32 score vectors. Width four
exercised rejection of three tentative inputs in both workloads.

Drop the first triple per prompt per width. The table shows six measured
trials per row. Rates count 47 emitted tokens after the first token,
including draft, verification, rollback, host copies and digest time.
Rows count target inputs including discarded work. The last column
uses 10,000 paired bootstrap resamples of the median rate ratio to
the trailing greedy control. The leading control switches prompts
and pays more cache misses, so using it alone exaggerates the gain.

| Width | Prompt | Blocks | Rows | Leading greedy tok/s | Grouped tok/s median [range] | Trailing greedy tok/s | Relative rate 95% interval |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Code | 26 | 52 | 14.68 | 19.57 [19.48–19.62] | 29.66 | 0.659–0.673 |
| 2 | Prose | 27 | 54 | 14.26 | 18.26 [18.21–18.28] | 29.62 | 0.615–0.617 |
| 3 | Code | 21 | 61 | 14.73 | 17.01 [16.30–17.04] | 29.67 | 0.572–0.586 |
| 3 | Prose | 20 | 59 | 14.29 | 17.35 [14.22–17.45] | 29.57 | 0.518–0.595 |
| 4 | Code | 18 | 72 | 14.73 | 14.62 [14.51–14.63] | 29.65 | 0.491–0.494 |
| 4 | Prose | 19 | 76 | 14.31 | 12.38 [12.34–12.39] | 29.61 | 0.417–0.436 |

Width two spent a median 1.86 / 2.01 seconds in native target calls
and 0.49 / 0.52 seconds proposing tokens on code / prose. The warm
greedy controls finished the entire decode in about 1.59 seconds.
Even free proposals would leave this implementation behind. Increasing
width to four cut proposal time to 0.34 / 0.37 seconds but raised target
time to 2.82 / 3.37 seconds. Median verification TTFT stayed near
1.12 / 1.18 seconds with unchanged serial prompt ingestion.

Keep greedy as the performance baseline. Investigate sharing the
per-layer dense projections across target rows before widening the
verifier. Check expert traffic separately with per-arm counters.
The existing upload counts span all three arms. Captures, hashes,
commands and timing analysis are in `mtp-width.Dcteko` under the local
reference archive. This is a short, single-sequence experiment.

After capture the host launcher dropped a redundant width check after
the same argument had already been validated. The rebuilt CUDA library
had identical device instruction lines under cuobjdump. Only the
original build ran the full GPU sweep.

## Sharing dense projections across prompt and verification rows

Rebuild the Small CUDA and text fixtures together. The Small driver
now packs normalized inputs by projection and then by time. It reuses
the BF16 kernel for Q, K, V, dynamic taps, relative position, gate,
sink and output projections. Each attention query uses its own causal
position. Convolution updates and expert evaluation stay ordered.
For a windowed layer, a chunk writing beyond the window could evict
keys needed by the first query. Reject it before advancing any cursor.
The four-row scratch belongs to one lane. No Mini kernel or public
provider interface changes.

For plain greedy generation, add `--prefill-width 4` to process up to
four prompt positions together, leaving the last one on the ordinary
prediction path. The default is one. Chunked prompt ingestion is
limited to 1,024 prompt tokens per lane. The two-request pipeline also
supports chunks. MTP verification remains single-sequence with its
stricter 128-position limit.

To reproduce the projection comparison, use the previous two-GPU
command with a fresh output directory and these options.

```sh
--generate 48 --repeat 14 --verify-mtp "$WORK/draft.so" \
  --target-width 2 --prefill-width 4 --compare-dense
```

Each trial runs six fresh lanes against the same loaded weights.

1. Greedy with scalar prompt ingestion after the prompt switch.
2. MTP with per-row projections to prime the expert working set.
3. MTP with per-row projections.
4. MTP with shared projections.
5. Repeat the per-row MTP control.
6. Repeat greedy with scalar prompt ingestion.

Steps 3–5 keep the same layer order, prompt chunks, temporal target
width, output head, and proposal generator. Record per-device expert
upload bytes during decode and require all draft IDs to agree, even
those discarded after a correction. Compare committed token IDs and
post-softcap logit digests with both greedy controls. Without
`--compare-dense`, a prefill width above one selects shared projections
for both prompt chunks and any grouped targets.

### Measured on core-1, 2026-12-13

Same hardware and configuration as the temporal sweep above. All 84
runs matched the previous committed outputs and FP32 score digests.
Every MTP arm agreed on all seven proposals per block. The separate
device test compared scalar attention with consecutive chunks of two,
four and three mixed-sign inputs. Invalid lengths, positions and
capacity overruns were rejected.

Discard one trial per prompt. For the six remaining trials per prompt,
the three MTP measurement arms and the last greedy control recorded zero
expert uploads during decode. The priming MTP pass uploaded 2,571 MiB
on code and 3,844 MiB on prose during decode. Exclude that pass from
the comparison. The table shows median rates and the grouped range.

| Workload | Per-row before | Shared dense [min–max] | Per-row after | Warm greedy |
| --- | ---: | ---: | ---: | ---: |
| Code decode tok/s | 21.11 | 23.54 [22.27–23.56] | 21.06 | 29.52 |
| Prose decode tok/s | 20.32 | 22.65 [21.71–22.68] | 20.30 | 29.55 |
| Code prompt tok/s | 22.37 | 25.91 [25.69–25.99] | 22.35 | 22.33 |
| Prose prompt tok/s | 22.95 | 26.57 [26.55–26.62] | 22.93 | 22.95 |

Prompt throughput divides 25 or 27 actual prompt tokens by time to
first token with fresh sequence state and warm weights. Shared dense
TTFT was 965 ms on code and 1,016 ms on prose. Decode counts 47
subsequent committed tokens. Paired bootstrap 95% intervals for the
ratio of medians (10,000 resamples) against the preceding and following
MTP controls were 1.079–1.122 and 1.083–1.140 on code, 1.091–1.119
and 1.093–1.117 on prose. All four corresponding prompt interval
lower bounds exceeded 1.15.

The target portion of the grouped verifier took 1.46 / 1.52 seconds
for code / prose, compared with about 1.55 seconds of native target
work in warm greedy. Drafting still took 0.49 / 0.51 seconds, so greedy
remains faster overall. The two-row verifier consumes only the first
proposal. A follow-up can limit the recurrent correction and vocabulary
projection to the requested proposal count while retaining all eight
mutually attending draft rows. Keep full capture as the reference.

The local reference archive contains the measurements, hashes, run
script and analysis in `mtp-dense.IVIp7C`. This comparison covers short
single-sequence prompts with a warm expert cache. It does not measure
concurrent throughput, long prompts or a cold expert working set.

### Bounded draft output on core-1, 2026-12-13

The MTP transformer still computes all eight mutually attending rows
in all five layers. Only the recurrent correction and vocabulary head
can stop early. With `--draft-prefix`, the target verifier requests
one fewer proposal than the number of input rows in the block. The
first input is already the committed anchor. A one-row tail therefore
runs the target alone. Full seven-output capture remains the default.

Rebuild the CUDA draft library and run the two draft checks above.
For each of three positions from each source, all prefix lengths from
one to six matched the full CUDA draft byte for byte on every retained
FP32 logit and all five hidden-state snapshots. Proposal IDs matched
in all 36 comparisons. Both full captures also passed the independent
reference checks.

For the live A/B/A comparison, replace `--compare-dense` in the
previous command with `--compare-draft`. Retain `--target-width 2`
and `--prefill-width 4`. Both adjacent MTP controls compute seven
outputs, the middle arm computes the requested prefix, and all MTP
arms use shared dense projections. Keep separate greedy controls
around the four MTP arms, including the priming arm.

All 84 executions matched the previous token sequences and SHA-256
digests over committed FP32 target scores. Prefix IDs, accepted lengths,
corrections and discarded rows matched full drafting. Each prompt had
six measured trials after warm-up, each with 47 timed output tokens.
All three measured MTP arms and the last greedy control recorded zero
expert uploads during decode.

| Prompt | Full before tok/s | Prefix tok/s median [range] | Full after tok/s | Warm greedy tok/s | Draft seconds full → prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 23.39 | 27.22 [27.05–27.33] | 23.39 | 29.41 | 0.494 → 0.214 |
| Prose | 22.47 | 26.12 [26.03–26.16] | 22.48 | 29.40 | 0.517 → 0.226 |

Using the same paired bootstrap procedure, the 95% intervals for
prefix throughput relative to the preceding and following full drafts
were 1.159–1.164 and 1.160–1.165 on code, 1.161–1.164 and 1.159–1.164
on prose. Median native target time stayed within 2 ms of both controls
on each prompt. Prompt throughput was unchanged within measurement
noise. Median prefix TTFT was 974 ms on code and 1,025 ms on prose.

Keep greedy as the decode baseline. The shorter draft still trails
warm greedy by 7.5% and 11.2% on these prompts. Measurements include
host copies of layer states, logits and diagnostic hashing. The local
reference archive contains `mtp-prefix.hg76i4` with run configuration,
source and library hashes, captures and timing analysis.

### Concurrent prompt chunks on core-1, 2026-12-13/14

The two-stage Small pipeline can now process a prompt chunk on each
GPU concurrently. Dense projections share weights across consecutive
positions within a lane. The two requests retain separate histories,
activation frames and cursors. Each stage owns one GPU and one expert
RAM bank. The first stage releases its lock only after copying the last
frame of a chunk. A short or extra handoff fails the lane. The last
prompt token and all generated tokens continue to run one at a time
per lane. This experiment measures pipelined concurrency across two
GPUs. It does not group independent requests in the same projection.

Use the same 25-token code and 27-token prose prompts, 24/24 split,
80 GiB expert VRAM per GPU, 192 GiB expert RAM, resident dense weights,
resident routers, device routing and device head as the mixed scheduling
run above. Include `--generate 16 --logit-digest` in all commands.
First capture two independent generations with `--repeat 2` and no
pipeline option. For each combination of `--pipeline overlap` or
`--pipeline mixed` and `--prefill-width 2` or `--prefill-width 4`,
use a fresh directory with `--repeat 7 --compare-prefill`.
Each repetition runs single-row, chunked and single-row again with
new lanes on the same loaded model. Check each directory with

```sh
python3 -B test/inkling2_small_pipeline.py "$SOLO/generation.json" \
  "$PAIR/before.json" "$PAIR/pipeline.json" "$PAIR/after.json"
```

All 84 pairs matched both independent runs for every emitted token
and the SHA-256 over all FP32 post-softcap predictions in each lane.
The independent runs also reproduced the previous 16-token sequences.
Discard the first triple of each configuration. The six remaining
triples had zero additional expert misses. Wall rates count 32
outputs over the whole request pair including prefill. The intervals
below use 10,000 paired bootstrap resamples of the ratio of medians
against the controls immediately before and after the candidate.

| Schedule | Rows | Before tok/s | Chunked tok/s median [range] | After tok/s | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | ---: | --- |
| Overlap | 2 | 16.82 | 17.92 [17.51–17.94] | 16.88 | 1.050–1.068 / 1.056–1.063 |
| Overlap | 4 | 16.80 | 18.28 [18.21–18.32] | 16.85 | 1.079–1.113 / 1.081–1.088 |
| Mixed | 2 | 16.86 | 18.02 [17.98–18.07] | 16.93 | 1.063–1.082 / 1.060–1.067 |
| Mixed | 4 | 16.97 | 18.52 [18.31–18.56] | 17.03 | 1.083–1.099 / 1.079–1.099 |

Overlap waits for both first tokens. Aggregate prefill (52 tokens)
improved from 40.57 / 40.75 tok/s to 46.02 with four rows. Two rows
reached 44.64 tok/s. Aggregate decode (30 subsequent tokens) stayed
near 48.2 tok/s. Both widths' decode intervals included parity with
both controls. Mixed scheduling has no separate decode barrier.

| Mixed schedule | Median TTFT code / prose ms | Median first gap ms | p95 all gaps ms |
| --- | ---: | ---: | ---: |
| Single row before four | 1,198 / 1,292 | 37 / 40 | 41 / 42 |
| Four rows | 1,058 / 1,128 | 51 / 41 | 50 / 42 |
| Single row after four | 1,193 / 1,285 | 36 / 40 | 41 / 41 |
| Two rows | 1,101 / 1,173 | 51 / 41 | 51 / 41 |

Four rows gave the best wall throughput on this short prompt pair.
The shorter lane received its first token sooner but waited about
14 ms longer for its second token. Two rows did not recover that gap.
Keep one row as default until asymmetric workloads qualify the
scheduling trade-off. The archive `pair-chunks.QjjrDK` contains the
captures, analysis, launch commands, hashes and sampled GPU telemetry.

## Sharing dense projections between independent Small requests

The two-stage CUDA experiment now supports `--compare-decode` with
`--pipeline overlap --logit-digest --pipeline-requests 2` or
`--pipeline-requests 4`. One pair advances one token per request.
The requests share dense attention projections and the output head.
Each keeps its own position, KV, convolution history and output digest.
Each GPU stage processes one group at a time. When one request reaches
EOS, the surviving request continues alone. The fixture leaves the
Mini runtime and the serving scheduler unchanged.

On core-1, use the same two RTX PRO 6000 Max-Q cards, 24/24 split,
80 GiB expert budget per GPU and 192 GiB total RAM tier as the prompt
experiment. Keep four-row prompt chunks fixed. Compare independent
decode, paired decode and independent decode again in seven triples,
discarding the first triple from timing. All requests finish prefill
before decode. Two requests use the 25-token code and 27-token prose
prompts. Four use those prompts again in reverse order for the second
pair. This controls the working set while testing placement in both
rows. It does not measure four distinct workloads.

Rates below are aggregate tokens per second. Decode counts 15 tokens
per request after the first token. Wall throughput counts all 16
outputs per request including time spent on prefill. Intervals use
10,000 paired bootstrap resamples of the ratio of medians against
each neighboring control.

| Requests | Phase | Before | Paired median [range] | After | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 2 | Decode | 48.35 | 34.36 [33.89–34.40] | 48.26 | 0.705–0.711 / 0.703–0.714 |
| 2 | Wall | 18.37 | 16.07 [15.85–16.08] | 18.39 | 0.869–0.876 / 0.865–0.878 |
| 4 | Decode | 48.80 | 55.59 [55.03–55.81] | 48.64 | 1.131–1.147 / 1.134–1.151 |
| 4 | Wall | 21.17 | 22.25 [21.52–22.32] | 21.15 | 1.024–1.055 / 1.033–1.057 |

With two requests, one pair serializes the two GPU stages. Keep the
requests independent. With four requests, two pairs can occupy different
stages. Paired decode gained 14% over the independent pipeline and
end-to-end throughput gained 5%. Median prompt throughput was essentially
unchanged at 46.5 and 57.9 tok/s for two and four requests respectively.

| Requests | Schedule | Median TTFT by lane (ms) | p95 token gap by lane (ms) | p95 excluding first gap (ms) |
| ---: | --- | --- | --- | --- |
| 2 | Independent before | 1057 / 1121 | 97 / 54 | 41 / 41 |
| 2 | Paired | 1054 / 1118 | 122 / 59 | 59 / 59 |
| 4 | Independent before | 1677 / 1774 / 1794 / 1754 | 150 / 82 / 82 / 134 | 82 / 82 / 82 / 82 |
| 4 | Paired | 1679 / 1776 / 1795 / 1756 | 174 / 78 / 92 / 132 | 72 / 72 / 72 / 72 |

The first gap includes waiting at the prefill barrier. At four requests
the first lane's median first gap grew from 151 to 175 ms even as
subsequent token intervals improved. Each lane contributes 90 intervals
(84 after dropping the first gap of each run). Keep this opt-in until
longer, distinct prompts and cache misses have been measured.

All 126 request histories across 42 cohorts including warm-up reproduced
the independent greedy tokens and SHA-256 digests of the full FP32
post-softcap predictions. Synthetic CUDA cases covered different
positions and capacities, swapped rows, invalid positions, alias rejection
and independent continuation. Early EOS and handoff failure were tested
in the host scheduler. Neither expert cache incurred further misses
during warm measurements. Peak sampled GPU usage across the experiment
was 76,910 / 82,114 MiB at one-second resolution. The archive
`pair-decode.2EU3yp` contains launch commands, hashes, captures,
telemetry and the analysis script.

### Four different requests with cache turnover

At `dd5574e`, tokenize the `code`, `prose` and `document` prompts in
`test/fixtures/inkling2-small-route-workloads.json` and `sql` in
`test/fixtures/inkling2-small-route-holdout.json` with the pinned
`tools/tokenize_small_routes.py` command above. Use just the prompt IDs,
in that order (25, 27, 38 and 28 inputs). Generate 64 greedy outputs per
request. The supplied continuations play no role in this experiment.

Use the 24/24 split and resident CUDA options from the preceding test.
Keep 80 GiB of expert VRAM per GPU and reserve 8 GiB per GPU. Set the
RAM cache to 256 GiB total (128 GiB per pipeline stage). With the
token IDs in Bash arrays and the paths below set to the model,
verified identity and compiled libraries, run from the project root.

```bash
common=(--expert-vram-mib 81920 --expert-ram-mib 262144 --generate 64 --logit-digest
        --prompt-ids "${code[@]}" --alternate-prompt-ids "${prose[@]}"
        --extra-prompt-ids "${document[@]}" --extra-prompt-ids "${sql[@]}")
driver=(python3 -B test/inkling2_small_text.py "$MODEL" "$VERIFIED" "$NATIVE")
gpu=(--profile cpu-avx2-fp32-v1 --layer-cut 24 --cuda-projections "$CUDA"
     --cuda-attention "$CUDA" --cuda-gpu 0 --second-gpu 1 --reserve-vram-mib 8192
     --resident-dense --device-head --resident-router --resident-group --device-route)
"${driver[@]}" "$WORK/solo" "${gpu[@]}" "${common[@]}" --repeat 4
"${driver[@]}" "$WORK/distinct" "${gpu[@]}" "${common[@]}" --repeat 7 \
    --pipeline overlap --prefill-width 4 --compare-decode --pipeline-requests 4
python3 -B test/inkling2_small_pipeline.py "$WORK/solo/generation.json" \
    "$WORK/distinct/"{before,pipeline,after}.json
```

The driver samples expert counters when both stages are quiescent.
The upload counter measures expert payloads sent to the GPUs.
The pread counter measures bytes read through the file interface,
including reads served from the OS page cache. Physical SSD traffic
cannot be inferred from that counter alone.

All 84 lane runs across seven triples matched their solo controls for
all 5,376 emitted tokens and the full FP32 logit digests. Both schedules
used four-row prefill throughout. Only decode pairing changed. One
triple warmed the caches. The six remaining triples include a period
of host memory pressure with another large CPU workload. Host swap
usage reached 19 GiB during the final triple. Retain all samples and
treat the throughput numbers as shared-host observations.

| Phase | Before median tok/s | Paired median [range] | After median tok/s | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | --- |
| Prefill | 13.81 | 14.34 [8.03–14.75] | 13.62 | 0.840–1.078 / 1.020–1.528 |
| Decode | 14.70 | 14.08 [8.21–15.21] | 14.24 | 0.896–1.000 / 0.948–1.048 |
| Wall | 10.02 | 9.75 [5.64–10.41] | 9.71 | 0.916–1.015 / 0.974–1.192 |

Each measured paired run had identical traffic counts. Across 118
prompt positions the device hit rate was 88.33%, with 99.05 GiB of
expert uploads and 13.72 GiB of file reads. Across 252 subsequent
decode positions the GPUs served 85,136 of 96,768 expert selections.
RAM served 10,622 of the 11,632 misses. This left 1,010 file lookups
and 21.61 GiB read through the file interface. Decode uploaded
218.06 GiB (0.865 GiB per token), versus 217.91 GiB for each control.

Median paired TTFT was 7.05 / 7.56 / 8.23 / 7.80 seconds. Per-lane
p95 token gaps including the barrier were 537 / 537 / 527 / 578 ms,
versus 502 / 521 / 465 / 533 ms before and 542 / 534 / 515 / 547 ms
after. Pairing did not reproduce its warm-cache throughput gain. Leave
it opt-in. The archive `distinct-decode.hh5hm4` contains the exact
inputs, telemetry, hashes, captures and paired analysis.

### Reusing retired expert allocations

The opt-in `--reuse-slots` experiment keeps the existing VRAM, RAM and
file tiers, LRU order and expert arithmetic. Under eviction pressure the
stage owner can reuse the oldest allocation if the incoming expert fits
exactly and the free-space reserve remains available. It first clears
the old device descriptor and waits for completion. It checks all four
chunk sizes before copying and publishes the new descriptor only after
the upload. Copy failure frees the retired allocation. Different sizes
follow the original free/allocate path. No spare pool is reserved.

On core-1 use the driver and GPU arrays from the previous section with
the 25-token code prompt. This is a single-request stress test. Reducing
the VRAM budget forces repeated replacement while the expert payloads
fit in host RAM. Each arm starts a fresh process.

```bash
stress=(--expert-ram-mib 196608 --prompt-ids "${code[@]}" --generate 16
        --logit-digest --expert-vram-mib 32768 --repeat 7)
"${driver[@]}" "$WORK/before" "${gpu[@]}" "${stress[@]}"
"${driver[@]}" "$WORK/recycled" "${gpu[@]}" "${stress[@]}" --reuse-slots
"${driver[@]}" "$WORK/after" "${gpu[@]}" "${stress[@]}"
```

All 21 generations matched the earlier independent code reference for
the 16 output IDs and the SHA-256 digest of every FP32 prediction.
Per-GPU hit, miss, eviction, group and upload counters matched by run.
Each measured generation uploaded 75,106,455,552 bytes. Reuse avoided
2,909 of 3,738 free/allocate cycles (77.8%). Host tests check LRU order,
invalidation before overwrite, cleanup after failure, unequal sizes
and the memory reserve.

| Phase | Before tok/s | Reuse median [range] | After tok/s | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | --- |
| Prefill | 5.30 | 6.02 [5.93–6.25] | 5.65 | 1.104–1.162 / 1.058–1.083 |
| Decode | 6.99 | 8.03 [7.91–8.20] | 7.36 | 1.126–1.180 / 1.068–1.108 |
| Wall | 2.33 | 2.66 [2.63–2.74] | 2.48 | 1.114–1.166 / 1.060–1.088 |

Exclude the first generation of each arm. Prefill counts 25 inputs
through first prediction and decode counts the next 15 outputs. Wall
counts 16 outputs over the sum of those durations. The p95 decode
interval across 90 steps fell from 209 / 201 ms to 186 ms. Intervals
use 10,000 paired bootstrap resamples by repetition index. Control
drift is visible. Against the faster control the median gains were
6.5% for prefill and 9.1% for decode. This measures allocation reuse
at 32 GiB per GPU. Its impact on concurrent requests at 80 GiB per
GPU remains open. See archive `reuse-decode.1EBMP2`.

### Which expert sources are worth pinning?

The earlier warm upload comparison used one submission thread for two
cards. On core-1, repeat with a thread per device and two 32 MiB slots
per device. Each pass moves 256 alternating payloads per GPU and counts
both devices' bytes over a single elapsed interval through the final
drain. Clear the destinations before timing, then compare both slots
on both cards byte for byte after timing. All 36 passes passed. Six
triples per candidate bracket it with pageable controls. Each column
below reports aggregate GiB/s. Intervals use 10,000 paired resamples
of median ratios.

```bash
python3 -B test/inkling2_small_warm_upload.py "$MODEL" "$VERIFIED" \
    "$WORK/upload.json" --parallel --rounds 256
```

| Source | Before | Candidate median [range] | After | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | --- |
| Pack into pinned slots per upload | 23.29 | 15.00 [14.94–15.42] | 23.29 | 0.638–0.659 / 0.639–0.661 |
| Already packed and pinned | 23.35 | 90.52 [89.68–90.88] | 23.16 | 3.843–3.930 / 3.864–3.924 |

Keep pageable transfers as the control. Packing on every upload cost
36% of throughput even with independent submission. The 90.52 GiB/s
result excludes filling pinned memory, allocation, storage access,
expert computation and routing. It is a transfer ceiling for this
small repeatedly accessed set.

Replay the earlier interleaved teacher-forced traces with one 80 GiB
LRU per GPU, a 24/24 split and no state reset at the workload change.
The static list ranks experts by training upload count with ID tie
breaks. The second policy keeps the most recently evicted payloads in
a bounded per-device list and removes them on promotion. Both assume
the source bytes are available in RAM and ignore pinning, copying and
registration costs. Neither pins real model data during replay.

```bash
python3 -B tools/analyze_small_pinning.py \
    --training "$WORK"/workload-routing/avx2-fixed-{code,prose,document} \
    --holdout "$WORK"/adaptive-admission/holdout-{sql,dispatch,calendar}
```

The held-out requests uploaded 91.70 GiB for prompts and 80.93 GiB
for continuations in the simulation. Values are percentages of these
upload bytes served from the modeled pinned tier.

| GiB per GPU | Static prompt | Recent prompt | Static continuation | Recent continuation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.52 | 1.49 | 0.60 | 2.21 |
| 4 | 2.40 | 7.71 | 2.39 | 10.10 |
| 8 | 4.62 | 15.97 | 4.85 | 19.13 |
| 16 | 8.02 | 31.45 | 10.23 | 34.45 |
| 32 | 19.08 | 63.39 | 20.11 | 61.40 |

At 8 GiB per GPU, even cost-free placement would reduce the transfer
time by about 14% for continuations under a simple serial mixture of
the measured 23.35 and 90.52 GiB/s rates. A design that recopies every
evicted payload needs to account for that CPU cost before claiming a
benefit. No inference speedup is implied.

### Allocation reuse with four requests at 80 GiB per GPU

Use the four distinct prompt arrays and CUDA driver from the cache
turnover experiment in a fresh directory. Set 224 GiB of host RAM
(112 GiB per stage) and generate 32 tokens per request to reduce
memory pressure on the shared machine. Use independent decode lanes
and four-row prompt chunks throughout. Only the middle arm reuses
retired slots. The LRUs persist across arms and the execution mode
changes only after all request threads join.

```bash
common=(--expert-vram-mib 81920 --expert-ram-mib 229376 --generate 32 --logit-digest
        --prompt-ids "${code[@]}" --alternate-prompt-ids "${prose[@]}"
        --extra-prompt-ids "${document[@]}" --extra-prompt-ids "${sql[@]}")
"${driver[@]}" "$WORK/solo" "${gpu[@]}" "${common[@]}" --repeat 4
"${driver[@]}" "$WORK/distinct" "${gpu[@]}" "${common[@]}" --repeat 7 \
    --pipeline overlap --prefill-width 4 --compare-reuse --pipeline-requests 4
python3 -B test/inkling2_small_pipeline.py "$WORK/solo/generation.json" \
    "$WORK/distinct/"{before,pipeline,after}.json
```

All four solo sequences matched the first 32 tokens of the prior
64-token controls. All 84 pipeline histories (2,688 output tokens)
matched their corresponding new solo tokens and FP32 logit digests.
Exclude the first triple from timing. The remaining six triples give
these aggregate rates with 10,000 paired bootstrap resamples.

| Phase | Before tok/s | Reuse median [range] | After tok/s | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | --- |
| Prefill | 13.49 | 14.22 [12.37–14.64] | 13.47 | 1.031–1.090 / 1.023–1.118 |
| Decode | 13.95 | 14.65 [11.92–15.01] | 14.10 | 0.993–1.070 / 0.963–1.052 |
| Wall | 7.26 | 7.58 [6.42–7.82] | 7.27 | 1.015–1.069 / 1.002–1.059 |

TTFT medians with reuse were 7.00 / 7.65 / 8.30 / 7.89 seconds.
Per-lane p95 gaps including the barrier were 445 / 413 / 370 / 418 ms,
versus 419 / 407 / 370 / 408 before and 402 / 351 / 353 / 378 after.
Keep reuse optional. Both prefill and whole-request throughput improved,
but decode alone did not clear both controls and tail latency varied.

The median candidate avoided 7,759 of 10,771 allocation cycles.
The device payload peaks were 78.97 and 78.76 GiB with the 8 GiB
reserve. Each measured candidate uploaded 201.89–201.94 GiB across
both GPUs and read 39.30 GiB through the file interface. All 1,841
host misses per measured cohort remained. Reuse changes allocation
work without removing the need for the transfer. Host swap stayed
near 127 MiB at sampled checkpoints. The archive `reuse-pipeline.d5cKr8`
contains both the concurrent upload comparison and the model results,
including launch commands, hashes, telemetry and analysis.

### Reading expert sources directly into bounded pinned RAM

The Small qualification driver accepts `--expert-pinned-mib N` with
CUDA projections and an expert VRAM cache. The default is zero.
The pinned allowance comes out of `--expert-ram-mib`. A single request
shares this allowance between devices. The pipeline divides it evenly
between the two RAM caches.

On first admission to RAM, allocate portable page-locked memory for
the two compressed matrices and their scales if all four extents fit
the remaining pin allowance. Read from the original shard offsets
directly into slices of that buffer. NVFP4 amax values stay pageable.
Other entries follow the ordinary RAM path. Existing CUDA consumers
finish using a borrowed source before the next RAM lookup. RAM eviction
releases the pinned allocation. Short reads unwind the allocation
without publishing a partial entry. Allocation failure fails the probe.
No admission decision depends on future requests.

On core-1 use the driver and GPU arrays from the four-request
experiment. In each comparison use a fresh process for every arm,
with `--reuse-slots` enabled throughout. Time six repetitions after
one warm-up per process. Report medians and ranges with 10,000
bootstrap resamples paired by repetition index. Pinning setup, shard
reads and cold initialization occur during the first generation, so
these are steady-state measurements.

```bash
one=(--expert-ram-mib 196608 --expert-vram-mib 32768 --prompt-ids "${code[@]}"
     --generate 16 --logit-digest --repeat 7 --reuse-slots)
four=(--expert-ram-mib 229376 --expert-vram-mib 81920 --prompt-ids "${code[@]}"
      --alternate-prompt-ids "${prose[@]}" --extra-prompt-ids "${document[@]}"
      --extra-prompt-ids "${sql[@]}" --generate 16 --logit-digest --reuse-slots)
for arm in before pinned after; do
    pin=0
    if [[ $arm = pinned ]]; then pin=16384; fi
    "${driver[@]}" "$WORK/$arm" "${gpu[@]}" "${one[@]}" --expert-pinned-mib "$pin"
done
"${driver[@]}" "$WORK/solo" "${gpu[@]}" "${four[@]}" --repeat 4
for arm in before pinned after; do
    pin=0
    if [[ $arm = pinned ]]; then pin=16384; fi
    "${driver[@]}" "$WORK/four-$arm" "${gpu[@]}" "${four[@]}" --expert-pinned-mib "$pin" \
        --repeat 7 --pipeline overlap --prefill-width 4 --pipeline-requests 4
done
python3 -B test/inkling2_small_pipeline.py "$WORK/solo/generation.json" \
    "$WORK"/four-{before,pinned,after}/pipeline.json
```

All 21 singleton runs matched the earlier allocation-reuse reference
for greedy tokens, full FP32 logit digests and per-GPU cache counts.
The driver pinned 852 expert payloads (17,175,379,968 bytes). Each
warm request uploaded 75,106,455,552 bytes, of which 12,347,043,840
bytes (16.4%) came from pinned memory. Decode p95 intervals were
172 / 169 / 171 ms in arm order.

| Requests | Phase | Before tok/s | Pinned median [range] | After tok/s | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Prefill | 6.75 | 7.13 [7.05–7.20] | 6.85 | 1.047–1.062 / 1.034–1.047 |
| 1 | Decode | 8.79 | 8.77 [8.72–8.85] | 8.82 | 0.991–1.029 / 0.990–1.004 |
| 1 | Wall | 2.96 | 3.06 [3.05–3.10] | 2.99 | 1.031–1.050 / 1.020–1.033 |
| 4 | Prefill | 19.46 | 19.96 [18.57–20.43] | 19.40 | 1.013–1.115 / 1.017–1.077 |
| 4 | Decode | 17.45 | 17.96 [17.50–18.27] | 17.65 | 0.995–1.041 / 0.989–1.042 |
| 4 | Wall | 6.75 | 6.91 [6.60–7.06] | 6.73 | 1.011–1.087 / 1.015–1.053 |

All 84 lane runs matched solo tokens and FP32 logit digests. The solo
tokens also matched the first 16 outputs of the previous 32-token
reference. Four-request rates are aggregate. Each cohort processed
118 input tokens and generated 64 tokens, including four first tokens.
With pinning, median time to first token by lane was 4.98, 5.41,
5.91 and 5.57 s. Per-lane p95 token intervals were 1049, 689, 262 and
619 ms, including stalls while other prompts finished. These intervals
remain a concern for interactive use.

The pinned arm uploaded a median 89.11 GiB during prefill and 52.56 GiB
during decode. Pinned sources supplied only 6.30% and 4.61% respectively.
No warm cohort issued expert shard reads. Both stages stayed within
8 GiB pinned each. First admissions consume the budget without regard
to subsequent GPU misses.

Keep pinning opt-in. Against the faster control, prefill improved 4.1%
for one request and 2.6% for four. Overall output throughput improved
2.5% and 2.3%. Both decode intervals include parity at each concurrency.
Six warm repetitions on short repeated prompts give limited evidence
about novel traffic. Measure which experts need repeated uploads before
increasing the locked RAM budget. Local evidence bundle
`pinned-source.412J7X` contains the run script, source hashes, GPU
samples, generation and pipeline reports, and bootstrap analysis.

### Cost of moving repeatedly evicted experts into pinned RAM

Replayed the same 427 teacher-forced positions. The three original
requests warm the GPU and host policies, then three unseen requests
(SQL, dispatch, calendar) supply the measurements. Sequential finishes
each request before the next. Interleaved alternates one position at
a time. Both are simulations with sufficient backing RAM and 8 GiB
pinned per GPU. The two devices own separate LRUs and pin budgets.

```bash
for order in sequential interleaved; do
    for vram in 32 80; do
        for threshold in 1 2 3; do
            python3 -B tools/analyze_small_pinning.py \
                --training "$WORK"/workload-routing/avx2-fixed-{code,prose,document} \
                --holdout "$WORK"/adaptive-admission/holdout-{sql,dispatch,calendar} \
                --order "$order" --vram-gib "$vram" --pinned-gib 8 \
                --eviction-threshold "$threshold" > "$WORK/$order-$vram-$threshold.json"
        done
    done
done
```

The first-fit control pins sources once on initial load. The candidate
starts placing an expert in a pinned LRU on its Nth GPU eviction and
every subsequent eviction. GPU promotion frees its pinned slot. Count
every placement, including sources never read again. Sum both holdout
phases before calculating the cost. All payload columns are GiB.

| Order | VRAM per GPU | N | First-fit uploads from pins | Candidate uploads from pins | Placed | Break-even GiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 32 | 1 | 38.98 | 76.04 | 432.91 | 368 |
| Sequential | 32 | 2 | 38.98 | 77.21 | 386.21 | 318 |
| Sequential | 32 | 3 | 38.98 | 77.69 | 294.00 | 239 |
| Interleaved | 80 | 1 | 9.85 | 30.13 | 172.62 | 268 |
| Interleaved | 80 | 2 | 9.85 | 19.92 | 65.79 | 206 |
| Interleaved | 80 | 3 | 9.85 | 1.17 | 5.03 | No gain |

For serialized RAM copies, divide placed GiB by the additional pinned
upload GiB times `(1/23.35 - 1/90.52)` seconds per GiB from the dual
upload experiment. This estimates the placement rate needed to break
even, assuming the measured copy rates transfer to these workloads.
It excludes registration overhead and overlap. Even the lowest positive
threshold across all twelve configurations was 163 GiB/s (interleaved,
32 GiB, N=3). At 80 GiB, N=3 served fewer bytes from pinned memory
than first fit in both orders.

Keep the existing opt-in first-fit implementation. Copying evictions
synchronously has a high break-even cost. A future alternative could
register existing pages in place or overlap placement with computation.
The replay supplies no GPU timing for either alternative.

### Register existing host pages on demand

The dual-device warm upload probe can time in-place registration. Give
both arms the same page-aligned anonymous mappings, filled from the
checkpoint before timing. Each candidate transfer registers the region,
copies it synchronously to VRAM, then unregisters it. This avoids a
host staging copy. It still transfers the weights to the GPU. The
resident comparison uses the existing pair of preloaded asynchronous
slots per GPU. Its setup and packing costs are excluded.

```bash
PYTHONPATH=tools python3 -B test/inkling2_small_warm_upload.py \
    "$MODEL" "$VERIFIED" "$WORK/register.json" --parallel --registration --rounds 128
```

All 36 passes on the two RTX PRO 6000 cards matched the source data
byte for byte at both destinations per GPU. Each row summarizes six
pageable / candidate / pageable triples. Rates are aggregate GiB/s.
Intervals use 10,000 paired bootstrap resamples of the median ratio.

| Source | Before | Candidate [range] | After | Ratio 95% intervals before / after |
| --- | ---: | ---: | ---: | --- |
| Register per upload | 28.08 | 19.65 [18.84–20.09] | 28.02 | 0.679–0.707 / 0.638–0.711 |
| Preloaded pinned slots | 27.87 | 90.61 [89.73–91.32] | 28.03 | 3.215–3.288 / 3.199–3.277 |

Reject per-upload registration for this path. Even with one contiguous
region and no extra host copy, throughput fell by about 30%. The
resident row combines long-lived pinning and asynchronous submission.
Both rows retain the earlier microbenchmark payload including two
four-byte amax values for NVFP4. The inference driver keeps those
scalars on the host. The probe's optional `--coalescing` experiment
compares four synchronous transfers with one over the exact same
range of weights and scales, excluding the amax values.

### Larger directly pinned allowance under the same RAM cap

Repeat the bounded pinned RAM experiment above on core-1 with both
`pin=16384` assignments changed to `pin=61440`. Keep both pageable
controls at zero. The measured process locked-memory limit was
67,511,156,736 bytes. Peak pinned payload was 64,407,674,880 bytes
for the single request, and 32,194,879,488 and 32,206,823,424 bytes
for the two concurrent stages. These are allocator payload counters.
The RAM budgets remained 192 and 224 GiB respectively.

Each arm runs in its own process. Discard its first generation and
report six warm repetitions of short repeated inputs. The single case
reserves only 32 GiB of expert VRAM per GPU to force misses. Concurrent
rates combine four requests with 80 GiB of expert VRAM per GPU.
Compare within each row. The two configurations have different inputs,
memory pressure and scheduling.

| Requests | Phase | Before tok/s | Pinned median [range] | After tok/s | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Prefill | 6.84 | 9.13 [8.89–9.17] | 6.79 | 1.301–1.339 / 1.305–1.351 |
| 1 | Decode | 8.88 | 9.09 [8.89–9.11] | 8.84 | 1.006–1.026 / 1.011–1.053 |
| 1 | Wall | 2.99 | 3.64 [3.56–3.66] | 2.97 | 1.194–1.221 / 1.198–1.239 |
| 4 | Prefill | 19.22 | 20.53 [18.87–20.65] | 18.94 | 1.064–1.087 / 1.052–1.162 |
| 4 | Decode | 17.35 | 17.83 [17.70–17.88] | 17.15 | 1.016–1.049 / 1.005–1.062 |
| 4 | Wall | 6.65 | 7.02 [6.64–7.05] | 6.56 | 1.051–1.065 / 1.033–1.121 |

All 21 singleton runs matched the earlier greedy tokens, FP32 logit
digests and per-GPU cache counts. Pinned memory supplied 58.7% of warm
upload bytes. All 84 concurrent lane runs matched the four solo references
for tokens and logit digests. Those references also matched the earlier
16 GiB experiment. The pinned concurrent arm supplied 23.8% of prefill
and 15.8% of decode upload bytes from pinned memory. Its median total
traffic was 141.94 GiB per cohort versus 141.50 GiB for both controls.
Warm cohorts issued no expert shard reads.

Median time to first token with four requests was 4.79, 5.23, 5.75 and
5.40 s by lane. The corresponding p95 token intervals were 1091, 715,
272 and 638 ms. Throughput rose while the worst lane still waited over
a second between tokens at p95. The paired bootstrap intervals describe
repetitions within this reservation. They exclude machine-to-machine
variation and different prompt mixes.

Retain the configurable allowance for dedicated hosts with enough
headroom. Keep the default at zero. Pinning 60 GiB for these modest
decode gains warrants separate evaluation on long and novel requests.
The local `placement.Wj9BTB` bundle includes the launch script, source
hashes, transfer and inference reports, GPU samples and bootstrap analysis.

### Contiguous uploads and one-group expert lookahead

On core-1, run the two-card pageable comparison first. For each
card, then measure one copy stream alongside the existing Small
projection stream. Use the same CUDA library as the pinned-source
benchmark, the verified checkpoint and an empty output directory.

```bash
PYTHONPATH=tools python3 -B test/inkling2_small_warm_upload.py \
    "$MODEL" "$VERIFIED" "$WORK/coalescing.json" --parallel --coalescing --rounds 256
for gpu in 0 1; do
    python3 -B test/inkling2_small_overlap.py "$MODEL" "$VERIFIED" \
        "$LIB/cohort.so" /usr/local/cuda/lib64/libcudart.so \
        "$WORK/overlap-$gpu.json" --gpu "$gpu" --rounds 64
done
```

All 18 pageable passes reproduced the checkpoint bytes. With identical
page-aligned source ranges, the four-copy / one-copy / four-copy medians
were 29.32 / 28.04 / 27.62 GiB/s aggregate. One-copy throughput ranged
from 27.56 to 39.14 GiB/s. The two paired 95% ratio intervals were
0.911–1.034 and 1.011–1.393. Retain the current upload interface.
The evidence does not establish a consistent benefit from coalescing.

The lookahead probe fixes the selected experts to IDs 0–7 in execution
order. It uses actual layer 0 NVFP4 and layer 40 MXFP8 payloads, a
deterministic sine input and synthetic miss positions. Both schedules
use the same pinned host sources, two alternating scratch destinations,
and eight preloaded hit destinations. The serial control submits each
missing expert immediately before waiting for it. Lookahead submits the
first miss at group entry, then submits the following miss after the
previous copy completes and before its projection. The projection
returns synchronously, so the destination two misses behind is reusable.
No route prediction, reduction reordering or cross-group ownership is
involved. Host tests enumerate all 256 masks in both schedules.

For each pattern and format discard one warm-up triple, then measure
six serial / lookahead / serial triples of 64 groups each. All 184,320
measured FP32 projection vectors matched the existing synchronous
projection byte for byte. The table shows median microseconds per
eight-expert group in arm order. Each GPU ran separately.

| Format | Missing slots (zero-based) | GPU 0 before / overlap / after | GPU 1 before / overlap / after |
| --- | --- | ---: | ---: |
| NVFP4 | 0 | 634 / 634 / 634 | 634 / 634 / 634 |
| NVFP4 | 7 | 620 / 375 / 620 | 620 / 372 / 620 |
| NVFP4 | 0, 4 | 935 / 785 / 935 | 934 / 785 / 935 |
| NVFP4 | 0, 2, 4, 6 | 1554 / 1337 / 1556 | 1547 / 1337 / 1547 |
| NVFP4 | All | 2805 / 2562 / 2807 | 2789 / 2561 / 2789 |
| MXFP8 | 0 | 1093 / 1093 / 1093 | 1093 / 1093 / 1093 |
| MXFP8 | 7 | 1094 / 643 / 1094 | 1093 / 643 / 1093 |
| MXFP8 | 0, 4 | 1668 / 1409 / 1668 | 1669 / 1410 / 1669 |
| MXFP8 | 0, 2, 4, 6 | 2784 / 2417 / 2783 | 2764 / 2417 / 2764 |
| MXFP8 | All | 4990 / 4642 / 4990 | 4990 / 4642 / 4990 |

The slot-zero control leaves no preceding work to overlap and showed
no consistent gain. For every other tested mask, both 95% paired
bootstrap intervals for serial time divided by lookahead time lie above
one on both GPUs (10,000 resamples). The largest gain was 1.70× with a
single last-slot miss. Group timings exclude route selection, cache
maintenance, descriptor updates and final weighted reduction. They
cannot establish a token rate.

Replay the earlier six teacher-forced traces in ascending expert order,
warming on code, prose and document before SQL, dispatch and calendar.
Count positions 1–7 that are absent from VRAM but already pinned at
group entry. Use first-fit pinning with 60 GiB total, the same RAM and
VRAM limits as the previous experiment, and refresh RAM recency on
GPU hits. Each holdout has 4,800 prompt and 5,712 continuation groups.

| Order | Phase | Groups with a later miss | With a later pinned miss | Eligible share of all upload bytes |
| --- | --- | ---: | ---: | ---: |
| Sequential | Prompt | 4,121 | 2,222 | 30.39% |
| Sequential | Continuation | 4,538 | 1,809 | 19.76% |
| Interleaved | Prompt | 2,673 | 630 | 16.42% |
| Interleaved | Continuation | 2,603 | 456 | 11.15% |

This is an opportunity estimate. Eligibility alone does not ensure the
source survives until its copy completes. Five initially resident
selections across the two replays were evicted by earlier misses within
the same group. A driver experiment needs a retained source until DMA
completion, budgeted destinations and a fresh residency check at each
slot. Preserve the existing all-resident grouped kernel and compare
the mixed path with normal decoding before enabling it.
Local evidence bundle `overlap.iNguDX` includes the source hashes,
launch command, timing samples, bootstrap and trace analysis.

### Mixed-residency lookahead in real Small generation

Use `--expert-lookahead` in the CUDA qualification driver with
`--device-route --reuse-slots --expert-pinned-mib 61440 --logit-digest`.
Leave `--refill-group` off. This experiment loads `libcudart.so` on
Linux. No change to Mini, public serving, numerical kernels or the
all-resident grouped projection is required.

After resolving the current expert, scan ahead to the next missing
expert in the router's ascending order. Only start a copy when that
source is already pinned and the usual eviction check calls for
replacement. The oldest slot must have the same size, be safe to
recycle above the free-memory reserve, and be unused by the current
projection and any hits before the target. Unlink the old descriptor
before submission. The slot stays charged to the same physical
allocation. Only one copy per GPU can be pending. No new scratch
allocation or extra host packing is needed.

The stage lock protects the borrowed source. Intervening hits only
update recency. The next miss must match the pending key and source
extent. Wait for the nonblocking copy stream before publishing the new
descriptor. Rescan residency after each projection, since the oldest
slot can belong to a later expert in the same group. On failure drain
the copy and discard its unpublished destination before releasing RAM.
Run `python3 -B test/inkling2_small_refill.py` for adversarial schedules.

The first concurrent experiment submitted zero bytes ahead. Physical
free memory reached the safety reserve before the nominal 80 GiB cap,
and the initial eligibility test considered only the cap. Discard
those timings. Both paths now share the same eviction predicate.
Require positive lookahead traffic in every warm candidate run for
this pressure workload and zero in both controls. In pipeline mode
check prefill and decode separately. Other workloads can legitimately
remain fully resident.

Repeat the larger directly pinned experiment with 60 GiB in **all**
arms. Run control, lookahead and control in separate processes with
the same arguments except the lookahead flag in the middle. Reuse
the earlier four solo reference digests. As before use six warm
repetitions after one cold generation per arm, with paired 95% ratio
intervals from 10,000 bootstrap resamples.

| Requests | Phase | Before tok/s | Lookahead median [range] | After tok/s | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Prefill | 9.09 | 9.76 [9.42–9.78] | 9.24 | 1.062–1.098 / 1.037–1.059 |
| 1 | Decode | 9.14 | 9.21 [9.15–9.23] | 9.26 | 1.004–1.022 / 0.990–0.998 |
| 1 | Wall | 3.63 | 3.82 [3.74–3.82] | 3.70 | 1.041–1.063 / 1.022–1.034 |
| 4 | Prefill | 21.27 | 21.32 [21.06–21.53] | 21.13 | 0.992–1.013 / 0.994–1.027 |
| 4 | Decode | 18.39 | 18.21 [18.09–18.53] | 18.11 | 0.977–1.048 / 0.987–1.026 |
| 4 | Wall | 7.23 | 7.24 [7.18–7.32] | 7.21 | 0.991–1.019 / 0.996–1.027 |

All 21 singleton runs preserved greedy tokens, full FP32 logit digests
and cache counters other than the new transfer attribution. Lookahead
covered 27,787,567,104 of 75,106,455,552 uploaded bytes per warm
request. Relative to the faster control, prefill improved 5.6% and wall
throughput improved 3.2%. Decode fell between the controls.

All 84 concurrent lane runs matched solo tokens and logit digests.
Lookahead covered a median 11.2% of prefill and 10.5% of decode upload
bytes. All three arms uploaded a median 141.94 GiB per warm cohort
without expert shard reads. Median first-token times for the candidate
were 4.61, 5.04, 5.54 and 5.20 s. Per-lane p95 token intervals were
1025, 672, 265 and 605 ms. Every concurrent throughput interval spans
parity. Traffic attributed to lookahead counts bytes submitted ahead,
regardless of how much copy time overlapped computation.

Keep this qualification switch off by default. The short repeated
singleton prefill under forced eviction benefited. The operator gains
did not translate into a reliable decode or four-request improvement.
Before investing in deeper prefetch, measure the remaining synchronous
miss path, including route retries, residency bookkeeping and projection
launches. Local evidence `reserve-lookahead.Mfl6FI` contains the corrected
run script, hashes, GPU samples, reports and analysis.

### Where synchronous Small misses spend time

On 2026-12-14, profile the preceding two-card setup at `7ee8437` on
core-1 with lookahead off. Keep slot reuse and 60 GiB of pinned sources
in both arms. Compare scalar fallback against `--refill-group` in fresh
processes. Use `--repeat 3` and discard the cold run. The singleton
uses the 25-token code prompt and 32 GiB of expert VRAM per GPU. The
four-request pipeline uses code, prose, document and SQL (118 inputs),
80 GiB per GPU subject to the 8 GiB reserve and width-four prefill.
Each request generates 16 tokens, with 15 counted in decode.

The table reports mean milliseconds over two warm runs. A disposable
driver measured host elapsed time around calls with `perf_counter_ns`.
Expert time sums selection and scalar projection across the two stage
owners. Uploads include overwrites and fresh allocations with copies.
They are part of expert time and include waits. The two owners overlap
in the pipeline, so their times can exceed wall time. These measurements
locate work. They cannot isolate PCIe bandwidth or establish a speedup.

| Requests | Phase | Wall scalar / refill | Expert scalar / refill | Upload scalar / refill |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prefill | 2743 / 2628 | 1900 / 1797 | 1230 / 1234 |
| 1 | Decode | 1637 / 1607 | 1293 / 1266 | 916 / 932 |
| 4 | Prefill | 5655 / 5441 | 6947 / 6663 | 4358 / 4382 |
| 4 | Decode | 3333 / 3213 | 4090 / 3942 | 2648 / 2680 |

The scalar singleton spent 56% of decode wall time in the upload calls.
Of 1,176 uploads, 920 reused a slot. The RAM loader took 18 ms, the
569 missed route calls took 16 ms and 4,552 scalar expert projections
took 202 ms. With four requests, uploads consumed 65% of summed scalar
expert decode time. Refill replaced 13,528 scalar projections with
1,691 additional successful route/grid calls per warm cohort. Both
paths uploaded 2,776 experts during decode. All six singleton generations
matched saved tokens, FP32 logit digests and cache counters. All 24
pipeline lane generations matched solo tokens and logit digests.
Keep the defaults pending an uninstrumented comparison with both controls.

### Bounded search for retired allocations

Small's two expert sizes can force a free and a fresh allocation when
the oldest slot has the wrong size. The qualification driver now accepts
`--reuse-slots --slot-window 32`. Search oldest first for an exact byte
match within that window, leaving the newest seven entries out of the
search so a partial eight-expert refill retains its earlier selections.
Fall back to the oldest victim when no match is available. The free-space
reserve, descriptor retirement, upload and publication rules still apply.
The default window of one retains strict LRU. The wider search is limited
to 64 entries and excludes lookahead, which assumes a specific victim.

Replay recorded routes through `DeviceExperts.access` with host stand-ins
for device allocations, ample physical free space and the nominal caps.
Warm with code, prose and document. Measure SQL, dispatch and calendar
in order, or interleave one position per active trace. Process experts in
sorted order within each layer. Check live allocation sizes against the
byte budget after each position and require full release at close.

| Schedule | GiB/GPU | Phase | Fresh allocations 1 / 32 | Upload GiB 1 / 32 |
| --- | ---: | --- | ---: | ---: |
| Sequential | 32 | Prompt | 2806 / 419 | 224.65 / 224.76 |
| Sequential | 32 | Continuation | 2719 / 255 | 208.26 / 208.27 |
| Interleaved | 80 | Prompt | 1305 / 155 | 91.70 / 91.71 |
| Interleaved | 80 | Continuation | 1120 / 173 | 80.93 / 80.84 |

This removes most allocation churn in replay while leaving the larger
copy cost. A separate simulation spreading pinned admissions at 33% of
cold payload bytes changed sequential holdout pinned coverage from
39.79% to 31.04% for prompts and 26.60% to 32.13% for continuations.
Keep first-fit pinning. For GPU qualification, repeat the earlier
control/candidate/control run changing only the slot window. Require
exact tokens and FP32 logit digests, record upload bytes and allocation
counts separately, and check both phases. Victim changes may change
hit counts. Local evidence `miss-profile.LWP4MK` includes the instrumenter,
raw timings, driver hashes, launch script and host replay scripts.

### Two-card slot search qualification, 2026-12-14

On core-1 at `af4ccdf`, a 32-entry search improved four-request
throughput across both controls. Keep the singleton default at one.
The singleton controls differed by 7% in decode and 15% in prefill,
and the candidate landed between them.

Repeat the preceding dual RTX PRO 6000 experiment with the uninstrumented
driver, slot reuse, 60 GiB pinned, an 8 GiB reserve per card, no lookahead
and scalar fallback on a missed group. Use fresh processes in the order
below. The four independent solo references use the same prompts, model,
FP32 profile and 16 output tokens. Use the earlier driver and GPU arrays
with layer cut 24, resident dense, router and grouped experts, device
head and device routing.

```bash
base=(--generate 16 --repeat 7 --logit-digest --expert-pinned-mib 61440
      --reuse-slots --prompt-ids "${code[@]}")
for arm in before window after; do
    extra=()
    if [[ $arm == window ]]; then extra=(--slot-window 32); fi
    "${driver[@]}" "$WORK/$arm" "${gpu[@]}" "${base[@]}" "${extra[@]}" \
        --expert-ram-mib 196608 --expert-vram-mib 32768
    "${driver[@]}" "$WORK/four-$arm" "${gpu[@]}" "${base[@]}" "${extra[@]}" \
        --expert-ram-mib 229376 --expert-vram-mib 81920 --alternate-prompt-ids "${prose[@]}" \
        --extra-prompt-ids "${document[@]}" --extra-prompt-ids "${sql[@]}" \
        --pipeline overlap --pipeline-requests 4 --prefill-width 4
    python3 -B test/inkling2_small_pipeline.py "$WORK/solo/generation.json" \
        "$WORK/four-$arm/pipeline.json"
done
```

All 21 singleton and 84 pipeline lane generations matched the saved
greedy tokens and FP32 logit digests, including cold runs. Device history
isolation and reset passed. Exclude the first run in each process.
Report six warm repetitions with repeated prompts, independent sequence
state and retained expert caches. Prefill counts 25 or 118 input tokens
through first predictions. Decode counts 15 or 60 subsequent tokens.
Wall counts all 16 or 64 output tokens over the whole generation.
Intervals use 10,000 paired bootstrap resamples of the median rate ratio
by repetition index. They do not capture drift between reservations.

| Requests | Phase | Before tok/s | Window 32 median [range] | After tok/s | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Prefill | 8.04 | 8.88 [8.83–8.95] | 9.22 | 1.029–1.120 / 0.959–0.970 |
| 1 | Decode | 8.54 | 8.63 [8.57–8.72] | 9.15 | 0.977–1.159 / 0.936–0.953 |
| 1 | Wall | 3.30 | 3.52 [3.49–3.54] | 3.67 | 1.030–1.120 / 0.952–0.962 |
| 4 | Prefill | 21.74 | 22.63 [20.80–22.98] | 20.97 | 1.025–1.136 / 1.027–1.093 |
| 4 | Decode | 18.77 | 19.80 [19.02–19.84] | 18.22 | 1.050–1.192 / 1.046–1.099 |
| 4 | Wall | 7.43 | 7.72 [7.25–7.83] | 7.18 | 1.034–1.135 / 1.040–1.091 |

For four requests the candidate gained 4.1% prefill, 5.5% decode and
4.0% wall throughput over the faster control. Median first-token times
by lane were 4.33, 4.72, 5.21 and 4.88 s. The p95 token intervals were
995, 674, 250 and 594 ms. Short repeated prompts still show uneven
service across lanes. No warm cohort issued expert shard reads.

Count fresh expert allocations as misses minus reused slots. The median
fell from 829 to 39 for one request and from 2,145 to 562 for four.
Median four-request uploads rose from 141.94 to 142.35 GiB. Singleton
uploads rose from 69.95 to 70.08 GiB. The benefit comes with slightly
more traffic. One-second samples peaked at 89,194 and 90,858 MiB used
on the two devices. Keep the switch opt-in for longer workload tests.
Local evidence `slot-window.FYrmgH` contains the hashes, launch script,
GPU samples, raw reports, solo references and analysis.

#### Should eviction favor experts with pinned sources?

An offline sensitivity check used the same six routing traces in all
six cyclic rotations of code, prose, document, SQL, dispatch and calendar.
Run the first three once, then the last three twice. For each pass, total
prompt and continuation bytes separately. This gives 36 correlated
observations per schedule. Use the same RAM, pin and nominal VRAM limits
as above with shared RAM for sequential replay and equal per-stage RAM
for interleaving. The simulation tracks real payload sizes and assumes
no device reserve pressure. It uses strict LRU as its control.

For each GPU count expert accesses since last use. Prefer the oldest
expert backed by pinned memory when its age reaches half the age of
the oldest resident. Otherwise evict the oldest resident. This moved
more bytes overall, a median increase of 3.1% sequentially and 2.9%
interleaved. Estimated copy time depends on the ratio of pinned to
pageable bandwidth. Weight pageable bytes by one and pinned bytes by
the inverse ratio before comparing totals with LRU.

| Assumed bandwidth ratio | Sequential median cost ratio | Interleaved median cost ratio |
| ---: | ---: | ---: |
| 1.5 | 1.008 | 0.991 |
| 2.0 | 0.993 | 0.965 |
| 3.88 | 0.968 | 0.923 |

The optimistic 3.88 comes from the earlier two-card transfer microbenchmark.
It excludes host scheduling and expert computation. Measure actual upload
costs by source and size under inference before changing the eviction policy.
The replay scripts and sensitivity results are in the same local bundle.

### Transfer costs during Small generation, 2026-12-14

On core-1, repeat the slot search workload at `0516657` with window one
for the singleton and 32 for four requests. Keep the existing CUDA
libraries and use a disposable copy of the qualification driver. Time
each cache overwrite and fresh upload around its synchronous host call
with `perf_counter_ns`. Tag the source from the host pin registry after
loading. Record hits too, in per-stage execution order. Exclude the
first generation per process and reconcile bytes, pinned bytes, misses,
reused slots and hits with the ordinary counters. All seven singleton
generations and 28 concurrent lanes retained the solo tokens and FP32
logit digests. The profiler is excluded from throughput comparisons.

The six warm runs recorded 67,768 uploads across 502,272 expert
selections. Divide bytes by summed call durations within each source
and run, then take medians. These rates include host waits and scheduling.
They describe time spent in calls, so overlapping stages do not add up
to aggregate bus bandwidth. Restrict the first two rate columns to
existing allocations. The last column also includes fresh allocations.

| Requests | Phase | Pageable GiB/s | Pinned GiB/s | Reused ratio [range] | All calls ratio |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Prefill | 22.80 | 50.00 | 2.19 [2.18–2.20] | 2.16 |
| 1 | Decode | 22.83 | 49.32 | 2.16 [2.15–2.16] | 2.10 |
| 4 | Prefill | 17.94 | 49.31 | 2.75 [2.74–2.77] | 2.62 |
| 4 | Decode | 18.34 | 48.40 | 2.64 [2.62–2.65] | 2.62 |

For four-request decode on GPU 1, median overwrite times for 17.09 MiB
NVFP4 experts were 899 µs pageable and 347 µs pinned. For 31.32 MiB
MXFP8 experts they were 1,317 and 605 µs. Fresh allocations with copies
took 1,111 and 467 µs for NVFP4, 1,496 and 817 µs for MXFP8. Pageable
calls accounted for 93% of decode upload time in both configurations.

#### Candidate for a controlled eviction comparison

Substitute the measured overwrite ratios in the earlier six-rotation
simulation. At the half-age threshold, the median estimated combined
transfer cost fell 1.8% sequentially and 5.4% interleaved. Repeat each
rotation's first trace alone or first four interleaved for seven passes.
After the cold pass the median estimated changes were −0.3% and −4.9%.
Repeated singleton prefill alone cost 4.3% more at the median. These
are sensitivity estimates for the simplified policy with nominal VRAM
caps. The model omits cache management, allocation and compute costs.

The opt-in `--prefer-pinned-victim` qualification switch requires
`--reuse-slots`, pinned RAM, logit digests and no lookahead. It favors
a slot backed by a cheaper host source when the oldest slot has a
pageable source. Check the oldest pinned slot of the exact requested
size. Require at least half the age of the oldest slot and at least
eight accesses since use to protect partial refills. Recheck host
residency because RAM eviction can invalidate this preference. Otherwise
keep the existing slot search. No additional expert payload is retained.
The `pinned_victims` counter tracks selections by the preference rule.

Replay the captured accesses through the candidate with host stand-ins
and nominal VRAM caps. Median singleton uploads changed from 47.92 to
56.39 GiB for prefill and from 22.03 to 17.53 GiB for decode. For four
requests the corresponding changes were 82.74 to 90.09 GiB and 47.47
to 49.65 GiB. Free-space pressure on the real devices can reduce usable
capacity. Check actual GPU performance against both neighboring controls
before recommending this option. Leave the default unchanged.

Local evidence `transfer-detail.xGjQ2W` includes the instrumenter, run
script, hashes, raw traces, timing summaries and offline replays.

### Pinned-source eviction on two RTX cards, 2026-12-14

At `f555f89` on core-1, repeat the slot search qualification above with
two changes. Fix the slot window at one for every singleton process
and 32 for every four-request process. Use `--prefer-pinned-victim` as
the only candidate flag. Keep the two surrounding controls, cold run
exclusion, six warm repetitions, separate processes and paired bootstrap
procedure. The 25-input singleton code prompt uses 32 GiB per device
to force evictions. The four-request pipeline uses 80 GiB per device
subject to the free-space reserve. Compare within each row.

| Requests | Phase | Before tok/s | Prefer pinned median [range] | After tok/s | Ratio 95% intervals before / after |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Prefill | 9.15 | 8.90 [8.72–8.92] | 9.03 | 0.965–0.993 / 0.975–0.991 |
| 1 | Decode | 9.08 | 11.77 [11.60–11.79] | 8.99 | 1.285–1.300 / 1.299–1.311 |
| 1 | Wall | 3.65 | 3.92 [3.86–3.92] | 3.60 | 1.064–1.087 / 1.077–1.092 |
| 4 | Prefill | 22.07 | 22.48 [21.47–22.72] | 22.09 | 1.010–1.169 / 0.989–1.146 |
| 4 | Decode | 19.21 | 19.34 [19.17–19.58] | 19.04 | 0.997–1.021 / 0.990–1.025 |
| 4 | Wall | 7.54 | 7.68 [7.45–7.71] | 7.53 | 1.011–1.118 / 0.991–1.107 |

All 21 singleton and 84 pipeline lane generations matched their saved
tokens and FP32 logit digests. Both controls made zero preferential
selections. The candidate made 16,722 in the singleton process and
18,968 in the concurrent process including cold runs. Peak GPU usage
sampled once per second was 89,306 and 90,864 MiB. Both configurations
stayed under the 60 GiB pin allowance. No warm cohort issued expert
shard reads.

On the repeated singleton prompt, decode improved 29.7% and wall
throughput improved 7.3% over the faster control. Prefill slowed 2.8%.
Median TTFT rose from 2.73 to 2.81 s. The p95 decode interval fell
from 169 to 162 ms. Total warm expert traffic rose from 69.95 to
73.92 GiB and the pinned share rose from 58.7% to 77.3%. Median fresh
allocations fell from 829 to 246.

The singleton report now includes `prefill_expert_tiers` and
`decode_expert_tiers` alongside the original whole-request totals.
The boundary follows the first prediction, outside the two timers.
To check the split after the GPU run, replay the previous captured
singleton routes through the updated driver with host stand-ins for
the GPU. Hits, misses, evictions, reused slots, uploaded bytes and
pinned bytes reconciled with all 21 GPU totals on each card. In this
replay prefill uploads rose from 47.92 to 56.39 GiB while decode uploads
fell from 22.03 to 17.53 GiB. Pageable decode traffic fell from 19.04
to 10.13 GiB.

For four requests, median uploads rose from 142.35 to 152.78 GiB and
the pinned share rose from about 21% to 36.1%. Candidate p95 intervals
by lane were 971, 640, 246 and 564 ms. No phase cleared both controls.
Keep the 32-slot search alone as the concurrent comparison point.

A separate host replay used the actual cache driver and RAM accounting
with nominal device capacities, six cyclic rotations of the earlier
teacher-forced traces and the preceding measured overwrite rates.
After one warm-up pass, repeating the first trace alone gave a median
estimated transfer cost ratio of 0.999 across rotations. Repeating the
first four interleaved gave 0.944. Switching from three training traces
to the remaining three gave 0.983 sequentially and 0.942 interleaved.
These estimates omit allocation, overlap and computation. The live
results show why a lower modeled transfer cost alone cannot justify
a default change.

Keep the preference opt-in. Test longer, distinct prompts and outputs
under the intended memory budget before recommending it for general use.
Local evidence `pinned-victim.sTwqUm` contains the hashes, launch script,
GPU samples, raw reports, timing analysis and host replay checks.

### Rotating prompts under RAM pressure, 2026-12-14

Does preferring a GPU eviction victim whose host copy is pinned still
help when the working set changes on every request? On core's two RTX
PRO 6000 Blackwell Max-Q cards, repeat the previous comparison using the
driver at `16ab6d3` and checkpoint `885d78bfca61`. Tokenize the new panel
with the same pinned tokenizer and tokenizers 0.22.1.

```sh
python3 tools/tokenize_small_routes.py "$model/tokenizer.json" \
  test/fixtures/inkling2-small-route-rotation.json rotation
```

Pass only the prompt arrays for merge, harbor, ledger and inventory in
that order to `--prompt-ids`, `--alternate-prompt-ids` and two instances
of `--extra-prompt-ids`. The inputs contain 79, 86, 97 and 88 tokens.
Use greedy generation throughout. The fixture continuations are partial
examples for trace collection and play no role in generation or scoring.

Keep the resident dense, router, group and head configuration, device
routing and FP32 attention. Split the 48 layers equally across GPUs.
Use `--expert-vram-mib 81920 --reserve-vram-mib 8192` per GPU and
`--expert-ram-mib 229376 --expert-pinned-mib 61440` across the host.
Pinned memory counts towards the RAM budget. Use `--reuse-slots
--prefill-width 4 --generate 64 --logit-digest`. Run singleton then
four-request overlap in separate processes for each of control,
candidate and control. Only the candidate sets `--prefer-pinned-victim`.

- Singleton uses `--repeat 12` and the default one-slot search. Discard
  the first rotation. Report eight warm requests, two per prompt.
- Four requests use `--repeat 7 --slot-window 32 --pipeline overlap
  --pipeline-requests 4`. Discard the first cohort. Report six warm
  cohorts with distinct prompts and independent sequence state.

Prefill divides input count by time through first prediction for the
request or cohort. Decode excludes the first prediction per request.
Wall rate counts all generated tokens over both phases. Cohort rates
use elapsed time across the four requests. For each phase, bootstrap
the ratio of medians against each control using 10,000 paired resamples
(seed 137), stratifying singleton pairs by prompt. The intervals describe
this panel and cannot account for variation between process launches.

Warm token rates are median [min, max]. Ratios are candidate/control
with paired 95% bootstrap intervals.

| Requests | Phase | Before | Prefer pinned | After | vs before | vs after |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Prefill | 5.95 [4.86, 8.09] | 6.11 [4.92, 8.83] | 8.79 [5.45, 11.13] | 1.027 [1.013, 1.029] | 0.695 [0.686, 0.753] |
| 1 | Decode | 8.46 [6.12, 11.23] | 8.42 [6.14, 11.86] | 11.34 [6.84, 14.24] | 0.995 [0.995, 1.008] | 0.743 [0.737, 0.751] |
| 1 | Wall | 2.82 [2.41, 3.86] | 2.85 [2.43, 4.18] | 3.97 [2.70, 5.19] | 1.012 [1.005, 1.023] | 0.719 [0.705, 0.763] |
| 4 | Prefill | 10.31 [7.51, 10.60] | 11.79 [7.37, 14.40] | 11.97 [10.41, 13.63] | 1.144 [1.004, 1.356] | 0.985 [0.650, 1.195] |
| 4 | Decode | 10.86 [9.86, 10.97] | 12.83 [10.17, 14.30] | 12.48 [12.18, 13.36] | 1.181 [1.009, 1.277] | 1.028 [0.808, 1.123] |
| 4 | Wall | 4.47 [3.55, 4.56] | 5.28 [3.54, 5.93] | 5.17 [4.81, 5.75] | 1.182 [1.014, 1.290] | 1.022 [0.714, 1.135] |

All 36 solo generations and 84 cohort lanes reached 64 tokens each.
Using the first four solo runs as references, the remaining 116 matched
their tokens and full logit digests exactly. All phase access counts
reconciled. This checks execution consistency on 7,680 generated tokens.
Task quality was not graded. Peak sampled GPU usage was 89,298 MiB on
each card at one-second resolution.

Four-request median logical checkpoint reads were 136.03 GiB per warm
cohort in all three runs. Median uploads rose from 440.32 to 457.36 GiB.
The candidate's 2.8% decode advantage over the faster control is within
the observed variation. Its per-lane p95 token intervals were 509–541 ms
against 467–489 ms in the final control. Keep the preference opt-in.

The singleton LRU made 17,620 host evictions and requested 557.76 GiB
of expert payloads in **each** process, including warm-up. Time inside
checkpoint reads was 127.25, 121.34 and 74.07 seconds. Linux process
storage read counters over the same runs were 586.32, 536.95 and
201.69 GiB. Those counters include other reads and readahead. Logical
expert reads may hit the filesystem cache. Comparing the identical
controls shows why the time difference cannot be attributed to victim
selection. Mean warm decode uploads actually increased from 27.52 to
31.04 GiB per request, including 4.68 and 11.32 GiB from pinned memory
respectively. The earlier repeated-prompt 29.7% gain did not generalize.

#### Sizing the two host caches

The two stages own different amounts of expert data. With a 24/24 split
the first needs 153.774 GiB and the second 196.488 GiB including scales
and amax values. Dividing 352 GiB equally wastes 22.226 GiB on the first
stage and leaves the second 20.488 GiB short.

The test driver now computes each bank's capacity from checkpoint tensor
extents. It keeps equal shares wherever usable, transfers unused budget
to the other bank and caps the combined allocation at the payload size.
It applies the same rule to pinned allowances inside those shares. The
pipeline records per-bank budgets, peak payloads, cumulative evictions
and logical read counts in bytes. Qualification checks both stage peaks
and the overall host limits.

A separate host test used real checkpoint headers and placeholder
payloads in the actual LRU. Two ascending sweeps visited all 18,432
experts. At 352 GiB the second sweep at the midpoint split missed 9,216
times with equal shares and zero times with capacity-aware shares. All
seven layer cuts from 6 to 42 in steps of six had zero second-pass
misses with the new split at 352 GiB. The 224 GiB midpoint configuration
retains 112 GiB per bank. The GPU measurements above used the previous
driver. Full residency still needs a physical RAM and GPU run.

Local evidence `rotation.LrHYel` includes the run script, hashes, raw
reports, GPU samples, bootstrap analysis and cache sizing replay.

### Keeping Small's active experts in host RAM, 2026-12-14

Use the preceding rotation protocol at `a014715` with the same model,
prompts, hardware, binaries, repetition counts and timing definitions.
Keep the eviction preference off throughout. The only parameter varied
was `--expert-ram-mib` (229376, 360448, 229376). Require 448 GiB of
available host RAM before each process on this machine. Keep 60 GiB
pinned within the RAM tier and 80 GiB of expert VRAM per GPU. Each run
starts with empty application caches and fresh sequence state. The OS
filesystem cache persists between runs.

The larger budget can hold all 350.26 GiB of expert payloads. Loading
remains demand-driven. These prompts touched 266.26 GiB across 14,215
experts. The pipeline used 127.86 GiB in stage one and 138.40 GiB in
stage two. Neither stage evicted a host entry. This workload does not
exercise the full checkpoint or require the entire 352 GiB allowance.

Run the additional residency check on the repeated pipeline report
with a four-prompt independent control as above.

```sh
python3 -B test/inkling2_small_pipeline.py --require-warm-ram \
  "$d/solo.json" "$d/four-resident/pipeline.json"
```

This checks cold fill against both banks, rejects host evictions and
requires zero additional logical expert reads or host misses on every
repeat. GPU misses served by RAM are expected. This check is optional
because smaller budgets explicitly permit reloads and streaming.

Warm token rates are median [min, max]. Ratios compare 352 GiB against
each 224 GiB control with paired 95% bootstrap intervals as above.

| Requests | Phase | Before | 352 GiB | After | vs before | vs after |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Prefill | 8.46 [5.02, 10.77] | 15.38 [13.52, 16.01] | 8.65 [5.23, 11.27] | 1.817 [1.767, 2.185] | 1.779 [1.691, 1.987] |
| 1 | Decode | 10.26 [6.15, 14.19] | 16.80 [14.43, 18.87] | 11.09 [7.37, 14.65] | 1.638 [1.585, 1.640] | 1.515 [1.414, 1.569] |
| 1 | Wall | 3.68 [2.46, 5.07] | 6.68 [6.10, 7.22] | 4.00 [2.71, 5.29] | 1.816 [1.729, 2.020] | 1.668 [1.572, 1.870] |
| 4 | Prefill | 13.82 [9.83, 14.55] | 26.52 [25.99, 26.68] | 14.60 [11.16, 14.78] | 1.919 [1.845, 2.268] | 1.816 [1.797, 2.118] |
| 4 | Decode | 13.41 [13.16, 13.90] | 21.25 [21.01, 21.75] | 13.51 [12.44, 14.01] | 1.584 [1.554, 1.615] | 1.573 [1.515, 1.644] |
| 4 | Wall | 5.80 [4.68, 6.07] | 10.22 [10.09, 10.32] | 6.02 [4.96, 6.13] | 1.762 [1.710, 1.961] | 1.699 [1.662, 1.895] |

The first rotation includes cold loads. Singleton median prefill/decode
rates were 3.96/6.98, 4.97/9.65 and 4.45/8.09 tok/s respectively.
The first four-request cohorts took 112.52, 102.31 and 104.49 seconds
with prefill/decode rates of 4.23/8.44, 4.27/12.36 and 4.50/9.45.
The benefit is strongest on a loaded worker.

Warm singleton median TTFT fell from 10.05 s in the faster control to
6.02 s and p95 token interval from 166 to 89 ms. Both controls evicted
17,620 RAM entries across all 12 generations. The candidate evicted
none. Logical reads fell from 557.76 to 266.26 GiB per process. Linux
process storage reads were 212.02, 119.38 and 131.98 GiB respectively.

Each warm four-request cohort avoided 7,107 host misses and 136.03 GiB
of logical expert reads. The residency check passed for the candidate
and rejected both controls. Per-lane median TTFT ranged from 12.29 to
13.20 s and p95 token intervals from 234 to 248 ms. GPU uploads remained
440.32 GiB per warm cohort including 194.99 GiB for decode. This leaves
0.77 GiB of expert uploads per decoded token. Only 34.34 GiB of the
decode uploads came from pinned sources.

All 120 generations (7,680 generated tokens) matched the previous
rotation's independent solo tokens and logit digests. One-second GPU
sampling peaked at 89,302 and 90,858 MiB. Use 352 GiB as the next
comparison point on this host when headroom permits. Keep RAM and VRAM
configurable. These are native greedy measurements on a repeating panel.
Longer unseen traffic and speculative execution need separate tests.

Local evidence `resident.el012l` contains both controls, the candidate,
source and binary hashes, launch commands, GPU samples and timing analysis.

### Delaying first-fit pinning until the host cache fills, 2026-12-14

The earliest experts loaded into VRAM may stay there. Locking their host
copies then consumes scarce pinned memory without accelerating any warm
uploads. Try saving the allowance for later arrivals. This changes only
the Small test loader's choice of destination for a cold read. It never
copies an existing payload to another allocation, changes a device
victim or consults future routing decisions.

Replay six cyclic rotations of the earlier code, prose, document, SQL,
dispatch and calendar traces through the device cache driver with host
stand-ins. Simulate sequential and position-interleaved schedules at
80 GiB per GPU with one and 32 slots searched respectively. Compare
repeating the first four cases three times with running the first three
once and the last three twice. For each distinct host load in arrival
order, simulate skipping the first 10–90 GiB in 10 GiB steps per bank
(double for the shared bank) before pinning up to 30 GiB per bank.
Estimate copy costs with the earlier measured overwrite ratios.

At 70 GiB per stage the median estimated combined cost on the third
repeated pass was 0.940 of immediate pinning sequentially and 0.922
interleaved. On the second pass after switching prompts those ratios
were 0.980 and 0.982. The corresponding prefill-only estimates after
switching were 1.035 and 1.083. These are selection heuristics on
recorded routes. Actual inference uses the separate rotation fixture.

Repeat the preceding 352 GiB qualification on core at `56d3d58` plus
the loader change. Keep 60 GiB pinned within that allowance. Run
control, candidate and control again with fresh processes and identical
GPU binaries. Add only `--pin-after-mib 143360` for the candidate.
One shared RAM cache starts pinning when resident payloads reach 140 GiB.
In the pipeline each stage waits for 70 GiB independently. Small working
sets may never trigger pinning. Require `--require-warm-ram` for every
pipeline process. Use the same warm-up exclusions, phase boundaries
and paired bootstrap as the preceding rotation.

Warm token rates are median [min, max]. Ratios compare delayed pinning
with each immediate control, with 95% intervals.

| Requests | Phase | Before | Delayed | After | vs before | vs after |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Prefill | 15.25 [13.27, 15.95] | 15.03 [13.46, 16.15] | 15.27 [13.00, 16.09] | 0.985 [0.963, 1.010] | 0.984 [0.962, 1.003] |
| 1 | Decode | 16.39 [14.04, 18.88] | 17.58 [15.28, 19.18] | 16.77 [14.47, 18.91] | 1.073 [1.035, 1.080] | 1.048 [1.033, 1.049] |
| 1 | Wall | 6.58 [5.99, 7.23] | 6.90 [6.05, 7.33] | 6.58 [6.06, 7.22] | 1.049 [1.028, 1.066] | 1.049 [1.029, 1.066] |
| 4 | Prefill | 26.51 [25.80, 26.57] | 27.15 [25.07, 27.34] | 26.53 [25.28, 26.58] | 1.024 [0.997, 1.027] | 1.023 [1.007, 1.029] |
| 4 | Decode | 21.32 [21.09, 21.75] | 21.87 [21.67, 22.00] | 21.35 [21.05, 21.57] | 1.026 [1.015, 1.031] | 1.024 [1.016, 1.038] |
| 4 | Wall | 10.21 [10.13, 10.34] | 10.49 [10.05, 10.53] | 10.24 [9.92, 10.30] | 1.027 [1.007, 1.030] | 1.024 [1.018, 1.026] |

For the first singleton rotation median prefill/decode rates were
4.43/8.05, 4.40/8.10 and 4.25/7.99 tok/s. The first four-request
cohorts took 107.92, 107.57 and 107.66 seconds respectively with
prefill/decode rates of 4.08/11.41, 4.06/11.85 and 4.09/11.42.

Warm singleton decode uploads from pinned memory rose from 2.56 to
8.40 GiB per request on average out of 27.52 GiB. Median TTFT was
5.94, 5.68 and 5.98 s and p95 token intervals were 90, 82 and 88 ms.
Across all eight warm requests, dividing 512 outputs by total generation
time gives 6.59, 6.75 and 6.60 tok/s. The 2.3% sustained gain is smaller
than the gain in per-request medians. The code prompt's mean TTFT went
from 5.05 s in the final control to 5.74 s, while the harbor prompt's
fell from 6.55 to 5.68 s. Each mean covers just two requests.

Warm cohort median pinned uploads rose from 88.34 to 126.67 GiB out
of 440.32 GiB. Decode accounted for 34.34 and 50.14 GiB respectively
out of 194.99 GiB. The fourth lane's p95 token interval rose from 248
to 252 ms relative to the final control. Neither prefill comparison
clears both controls. Retain immediate pinning as the default. Delayed
pinning is an experimental option for loaded workers where the arrival
order and working set justify it.

All 120 generations matched the original solo tokens and logit digests.
All 18 warm cohorts passed the residency check. Peak sampled GPU usage
was 89,302 and 89,296 MiB. Evidence in `delay.ta4zGI` includes the
replay, paired analysis, source hashes, GPU samples and raw reports.

### Protecting reused GPU experts, 2026-12-14

Can a stage retain useful experts through a burst of one-off arrivals?
Keep one allocation per expert and separate the eviction order into two
queues. New entries start on probation. A second touch promotes an
entry to the protected queue. Cap that queue by bytes, demoting its
oldest members to the back of probation when necessary. Reuse an
exact-size slot within the oldest eligible queue only. Under free-space
pressure the stage can drain both queues. The CUDA route table and
allocation ownership remain in the existing device cache.

With two simulated 80 GiB caches, replay the previous six trace rotations
using both sequential and position-interleaved schedules. Compare 10, 25,
40, 50, 60, 75 and 90 percent protection against strict LRU. At 75% the
median combined upload ratios on the third pass over four repeated
workloads were 0.967 sequential and 0.922 interleaved. On the first pass
after changing from the first three to the other three workloads those
ratios were 0.946 and 0.942. On the second pass they were 0.888 and
0.860. At 90% the first pass after switching increased continuation
traffic by 6.7% and 10.0%. Select 75% for the independent GPU panel.

Cross-check the actual cache driver with host stand-ins against an
independent two-queue simulation, with the one-slot search. Two complete
passes over six traces in both orders at 0% and 75% gave 1,311,744 matching
access decisions and upload byte deltas. Check queue contents after
every position and release all device stand-ins on close.

Repeat the preceding 352 GiB experiment on core at `4e33e18` plus the
segmented policy. Use immediate pinning throughout. Change only
`--protected-percent 75` for the candidate (60 GiB protected allowance
per device). Keep the one-slot singleton and 32-slot concurrent searches,
the four rotation prompts and 64 greedy outputs each. Leave lookahead,
pinned victim preference and group refill off. These depend on other
victim or lifetime rules and the driver rejects their combination with
segmentation. Use the same timing and paired bootstrap as above.

Warm rates are median [min, max] tok/s. Ratios compare the candidate
with each control with 95% intervals.

| Requests | Phase | Before | Protected | After | vs before | vs after |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Prefill | 15.14 [12.98, 16.09] | 15.49 [14.32, 17.26] | 15.61 [13.44, 16.08] | 1.023 [0.997, 1.049] | 0.992 [0.975, 1.037] |
| 1 | Decode | 16.76 [14.36, 18.89] | 16.26 [14.22, 18.36] | 16.37 [14.47, 18.84] | 0.970 [0.968, 0.971] | 0.993 [0.974, 0.997] |
| 1 | Wall | 6.50 [6.02, 7.23] | 6.69 [6.08, 7.50] | 6.70 [6.04, 7.21] | 1.029 [1.023, 1.034] | 0.998 [0.993, 1.024] |
| 4 | Prefill | 26.54 [22.01, 26.66] | 28.14 [25.93, 28.22] | 26.57 [25.10, 26.65] | 1.060 [1.057, 1.115] | 1.059 [1.045, 1.062] |
| 4 | Decode | 21.31 [21.05, 21.52] | 21.92 [21.70, 22.41] | 21.48 [21.14, 21.89] | 1.029 [1.017, 1.041] | 1.021 [0.999, 1.031] |
| 4 | Wall | 10.24 [9.21, 10.29] | 10.69 [10.27, 10.80] | 10.25 [9.99, 10.37] | 1.044 [1.041, 1.080] | 1.043 [1.031, 1.047] |

First-rotation singleton median prefill/decode rates were 3.94/7.73,
4.05/7.49 and 4.06/7.69 tok/s. The first cohorts took 112.41, 110.83
and 110.28 seconds at 3.91/10.97, 3.96/11.27 and 3.99/11.16 tok/s.

For warm singletons mean prefill uploads fell from 63.45 to 57.21 GiB
but decode uploads increased from 27.52 to 29.38 GiB. Median TTFT was
5.94, 5.66 and 5.93 s. All four prompts decoded more slowly under
protection. Median wall throughput failed to clear both controls.

For four requests median combined transfers fell from 440.32 to
403.56 GiB per warm cohort. Median GPU misses fell from 23,750 to
21,721 and misses requiring fresh allocations from 1,330 to 1,001.
Prefill transfers fell from 245.32 to 225.43 GiB and decode transfers
from 194.99 to 178.13 GiB. Median TTFT by lane fell from 12.26–13.17 s
in the final control to 11.57–12.44 s. P95 intervals by lane fell from
231–248 ms to 228–236 ms. Concurrent prefill and wall rates cleared
both controls. The decode-only interval against the final control
includes 1.0. Keep this policy opt-in for concurrent experiments and
retain global LRU as the default.

All 120 generations (7,680 tokens) matched the original solo tokens and
logit digests. All 18 warm cohorts passed the residency check. Peak GPU
memory sampled at one second was 89,294 and 90,858 MiB. Local evidence
`retain.OGPenW` includes the replay and cross-check, launch script,
hashes, timing analysis, GPU samples and raw reports.

### Delayed pinning with concurrent segmented retention, 2026-12-14

Run the four-request part of the preceding protocol at `0dd09a5` with
`--protected-percent 75` in every process. Add `--pin-after-mib 143360`
only in the middle process. Use the same four solo references. All 84
lanes (5,376 outputs) matched their token sequences and logit digests.
All 18 warm cohorts passed the RAM residency check. Peak GPU usage was
89,292 and 90,862 MiB.

An independent host provisioning job started at 06:28:28 CET, during
the candidate process (GPU allocation observed 06:25:30–06:29:58).
The final control ran under concurrent host activity. Its median wall
rate dropped 21% from the first control. Keep the measurements as
diagnostics and exclude this run from performance promotion. Resampling
within processes cannot correct this external change.

Warm rates are median [min, max] tok/s. Ratios compare the combination
with the two immediate-pinning controls with paired 95% intervals.

| Phase | Before | Combined | After | vs before | vs after |
|---|---:|---:|---:|---:|---:|
| Prefill | 28.15 [23.71, 28.23] | 27.57 [24.75, 28.80] | 21.99 [19.11, 24.08] | 0.980 [0.945, 1.019] | 1.254 [1.207, 1.307] |
| Decode | 21.91 [21.82, 22.12] | 22.59 [22.03, 23.16] | 18.38 [16.61, 19.69] | 1.031 [1.016, 1.040] | 1.229 [1.163, 1.323] |
| Wall | 10.70 [9.79, 10.71] | 10.74 [10.23, 10.97] | 8.48 [8.05, 9.37] | 1.004 [0.973, 1.027] | 1.266 [1.193, 1.327] |

Cold cohorts took 112.81, 112.45 and 126.42 seconds at prefill/decode
rates of 3.87/11.32, 3.85/11.71 and 3.45/10.09 tok/s. Warm median
uploads stayed near 403.56 GiB per cohort, with 21,721 GPU misses.
Pinned uploads rose from about 80 to 114.51 GiB, including 45.48 GiB
during decode. Median TTFT by lane rose from 11.57–12.43 seconds in
the first control to 11.83–12.69 seconds. Keep both switches independent.

#### Singleton phase selection replay

Replay the same six sequential trace rotations as the segmented cache
experiment. Maintain global recency in addition to the two queues.
During prefill select victims from probation. During decode select
victims by global LRU. Compare continuing to promote hits during decode
with limiting promotions to prefill. The host prototype used the
one-slot search. A separate simulation matched 983,808 access decisions
including byte counts and queue order across two sweeps at each of
50%, 75% and 90% protection with continuous promotion.

At 75% with continuous promotion, the median prefill/decode upload
ratios to global LRU were 0.958/0.994 on the third repeated pass and
0.940/0.968 on the first pass after switching. The worst repeated
decode ratio was 1.011. With prefill-only promotion those medians
were 0.927/1.001 and 0.927/1.000. These estimates give little evidence
for a singleton decode benefit. Keep the existing singleton policy.
No GPU phase switching was exercised. Local evidence `combo.GYBGSA`
includes the reports, hashes, GPU timeline, paired analysis and replays.

### MTP with an independent greedy rotation, 2026-12-14

The previous prefix comparison measured a hot target working set. Its
greedy pass ran immediately before verification on the same prompt.
The new `--mtp-reference` option compares against a separate greedy
process so the previous request in each process is a different prompt.
It validates checkpoint identity, prompts, profile, cache settings,
generation budget, repeat count and logit digests. It omits the prompt
tap export from the timed path. The original in-process checks remain
available for comparing draft or dense implementations.

On core at `52620b4` plus this harness change, use the four rotation
prompts in the same order as above. Keep the existing CUDA binaries,
FP32 attention, 24/24 split, resident dense, router, grouped experts
and device head. Leave global LRU and immediate pinning enabled.
Reserve space for draft weights on GPU 0 by using the same reduced
expert budget there in all three processes. The longest prompt is
97 tokens. Limit every generation to 31 to stay within the 128-position
MTP contract. Do not compare absolute rates with the 64-output runs.

For the same `run` wrapper and prompt arrays used for the rotation,
launch three fresh processes. Each retains the weights and cache
across twelve requests.

```bash
common=(--prompt-ids "${code[@]}" --alternate-prompt-ids "${prose[@]}"
        --extra-prompt-ids "${document[@]}" --extra-prompt-ids "${math[@]}"
        --generate 31 --repeat 12 --prefill-width 4 --reuse-slots
        --expert-vram-mib 75776 --second-vram-mib 81920
        --expert-pinned-mib 61440 --expert-ram-mib 360448)
run before "${common[@]}" --logit-digest
run mtp "${common[@]}" --verify-mtp "$p/draft.so" --target-width 2 \
    --draft-prefix --mtp-reference "$d/before/generation.json"
run after "${common[@]}" --logit-digest
```

All 36 runs matched the independent per-prompt tokens and committed
FP32 logit digests. All 1,116 output IDs also matched the corresponding
prefixes from the older 64-token panel. No RAM evictions occurred. Peak
host expert payload was 253.88 GiB for greedy and 257.42 GiB for MTP.
Peak sampled GPU memory was 89,152 and 89,300 MiB. The first rotation's
median prefill/decode rates were 3.99/7.02, 3.84/5.74 and 4.09/7.13
tok/s respectively.

Warm rates are median [min, max] tok/s over the remaining eight requests.
Decode counts 30 outputs after the first token. Ratios compare MTP with
the two greedy controls using the same stratified paired bootstrap as
above. There are only two warm observations per prompt.

| Phase | Before | MTP | After | vs before | vs after |
|---|---:|---:|---:|---:|---:|
| Prefill | 13.93 [12.68, 15.99] | 14.40 [13.18, 15.93] | 14.54 [13.18, 16.21] | 1.033 [1.007, 1.047] | 0.990 [0.976, 0.991] |
| Decode | 14.71 [12.11, 17.15] | 12.08 [11.56, 13.34] | 15.07 [12.60, 17.20] | 0.821 [0.799, 0.842] | 0.802 [0.793, 0.805] |
| Wall | 3.77 [3.34, 4.22] | 3.68 [3.32, 3.90] | 3.89 [3.50, 4.27] | 0.976 [0.966, 1.004] | 0.947 [0.936, 0.957] |

Across the warm rotation 148 blocks produced 240 timed tokens. The
draft proposed 142 tokens, of which 92 were accepted (64.8%). Six
one-row tails required no proposal. Verification evaluated 290 target
rows and discarded 50. The following table divides 60 timed tokens per
prompt by the sum of its two decode times. The fourth column removes
measured proposal time only, holding the rest of the execution fixed.

| Prompt | Greedy after tok/s | MTP tok/s | MTP excluding proposal time | Accepted | Greedy → MTP decode uploads (GiB) |
|---|---:|---:|---:|---:|---:|
| Merge | 12.66 | 12.11 | 12.94 | 28/30 | 41.79 → 45.77 |
| Harbor | 17.13 | 13.34 | 14.70 | 20/38 | 21.52 → 28.09 |
| Ledger | 13.78 | 11.58 | 12.51 | 24/34 | 37.86 → 48.00 |
| Inventory | 16.40 | 12.01 | 13.17 | 20/40 | 25.74 → 37.75 |

Warm decode uploads increased from 126.90 to 159.62 GiB (+25.8%).
Prefill uploads rose from 498.62 to 514.82 GiB across the same requests.
The extra verification work also changes the cache inherited by the
next prompt. Removing all 1.565 seconds of proposal time from 19.635
seconds still leaves 18.070 seconds versus 16.638 and 16.255 for greedy.
Keep greedy as the baseline. Prioritize reducing wasted target work
and transfer cost before widening the speculative block. This test
does not qualify speculative rollback past the first KV window or
independent-request batched MTP.

Local evidence `mtp-rotation.Jawjq6` contains launch commands, hashes,
GPU samples, request reports, paired timing and per-prompt calculations.

### Why Small prefill runs at decode speed, 2026-12-14

The last greedy control processed 700 warm prompt tokens in 47.916 s
including first-token selection. The eight requests averaged 5.99 s to
first token. The four-row attention path in
`test/inkling2_small_text.c` still calls the rest of the layer once per
row. The grouped router in `test/inkling2_small_cuda_projections.cu`
uploads one input, selects eight experts, copies the route to the host
and synchronizes. On a hit it also copies the sum back. In this run
`DeviceExperts.select` falls back to individual expert handling when
any slot is missing. Cached experts on that path still reuse their bytes.

| Warm prompt counters | GPU 0 | GPU 1 |
|---|---:|---:|
| Eight-way groups entirely resident | 7,394 | 9,486 |
| Groups needing fallback | 9,406 | 7,314 |
| Individual misses | 15,188 | 11,694 |
| Expert uploads (GiB) | 253.42 | 245.20 |

Across 33,600 token-layer visits, just 10.0% of individual picks missed
but 49.8% of groups took the fallback. The two 24-layer stages execute
in sequence for each chunk of this single request. The 498.62 GiB of
uploads include 107.39 GiB from pinned memory. The other 391.24 GiB
came through the pageable path. Dividing all uploads by wall time gives
10.41 GiB/s of application traffic. The earlier reused-slot rates of
22.80 and 50.00 GiB/s would imply about 19.3 seconds of copy calls
at this mix. This is a scale estimate only. Allocations, synchronization,
CPU work, GPU computation and overlap need a timeline for attribution.

#### Other engines

Source inspection only. The formats, hardware paths and prompt lengths
differ, so no relative throughput follows from these examples.

- [Maya Small](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/README.md#L87)
  uses an IQ2_XXS mix. Its [layer sweep](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L12354-L12360)
  separates attention tiles from a combined expert pass. Eligible
  [prompts over 64 tokens](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L18624-L18642)
  can use a 4,096–16,384 token workspace. The [GPU split](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L5474-L5480)
  assigns host experts by estimated finish time and combines outputs in a fixed order.
- [Basalt Mini](https://github.com/jesdga95/basalt/blob/7bef9ec3416f0efc8afefed55cce26d8d8ca0963/docs/models/inkling2.md#L193-L202)
  stages selected spilled experts for up to 1,024 rows, overlaps whole-layer
  copies for larger chunks and retains decode windows for short turns.
- [Strata Mini](https://github.com/Niko1221/Strata/blob/68d642db54d4e41054f74ff09d9d173dbcaa446d/engine/src/inkling2/cuda/ink_runner.cuh#L6680-L6703)
  gates its 2,048–4,096 token sweep on format, hardware, workspace and
  prompt length. The compact host path requires pinned SF4 staging.

#### How much might grouping save?

Replay the six recorded traces in code, prose, document, SQL, dispatch,
calendar order with two byte LRUs (74/80 GiB, layer cut 24,
`resident_bytes`). Repeat three times without clearing, reporting the
third cycle. Process prompt tiles layer first, retaining route order
within each row and touching every pick for LRU. Count distinct
(layer, expert) pairs per tile as possible grouped work. Keep final
prompt token and continuations scalar. Include continuation accesses
in cache history only. These 190 prompt tokens are separate from the
700-token timing panel. The longest prompt here has 38 tokens.

| Prompt tile | Potential expert groups | Simulated prompt uploads (GiB) |
|---:|---:|---:|
| 1 | 72,960 | 198.471 |
| 4 | 51,672 | 198.710 |
| 16 | 36,473 | 197.147 |
| 32 | 30,094 | 196.939 |
| 64 | 28,015 | 196.708 |

Going from four to 64 rows cuts potential groups by 45.8% while
saving just 1.0% of uploads. Relative to one group per individual
pick the reduction is 61.6%. These counts describe reuse opportunities,
not measured kernel launches or speedups. The script and output are
in `mtp-rotation.Jawjq6/prompt_replay.{py,txt}`.

First isolate a prompt-only expert pass. Keep attention causal in
small tiles, collect routes across 32 or 64 rows per layer, stage
each missing expert once and apply it to all selected rows. Preserve
each row's original reduction order and keep the last-token path.
Measure router synchronizations, staging stalls, grouped projections,
TTFT and subsequent decode on the same rotation and longer prompts.
Check teacher-forced routing, logits and greedy output before pursuing
dual-GPU expert scheduling. Keep Mini and MTP verification independent.

### Prompt windows independent of attention tiles

The Small qualification driver accepts `--prefill-width` values
1, 2, 3, 4, 8, 16, 32, 64 and 128. The default stays at one. Each
stage sweeps the window one layer at a time. A layer prepares its
causal attention outputs in tiles of up to four positions, then
advances the convolutions and experts in position order. The final
prompt token runs separately. The speculative verifier retains its
four-row limit and paired decode still uses independent cursors.

At 128 rows, the two frame banks occupy 40.5 MiB per lane. The host
attention scratch grows on demand to 140 vectors (2.46 MiB). The
device attention workspace is unchanged. Wider windows hold the
pipeline stage lock longer, so compare concurrent request latency
as well as single-request prefill rate.

Run the scheduler check against the standalone probe built above.

```sh
python3 -B test/inkling2_small_prefill_test.py "$WORK/small-text.so"
python3 -B test/inkling2_small_pipeline_test.py
```

On macOS and Linux x86-64 on core the native probe agreed byte for
byte across all eight saved states per position for 133 prefill rows
and a final scalar step. It covers scratch growth, partial tiles,
both stages, invalid widths and sizes, and a failed tile on the
second stage. It uses deterministic host callbacks for GPU operations.
This checks scheduling only. Expert execution is still per row.
GPU numerical and performance qualification remain open.

### Grouping prompt expert work across rows, 2026-12-14

The opt-in `--prompt-moe` experiment uses the standalone Small probe.
Each layer keeps attention tiles at four rows. Once the first
convolution and depth residual produce each normalized MoE input,
the input occupies the old attention output slot. The frame holds
the residual. One stage owner collects all the routes, touches the
expert cache in the original token and slot order and checks that
the entire selection is resident. The owner keeps the lock through
the final synchronized projection. A transient allocation or eviction
of a required slot aborts the request. Use the regular path for
budgets too small to hold a layer's selected experts.

Routing keeps the one-row BF16 matrix arithmetic. A single selection
grid processes the window and returns all routes together. Up and
down grids schedule adjacent picks of the same expert together.
Each warp still evaluates one output channel for one pick. There
is no explicit multi-row reuse within a warp. Results land in
token and slot order, preserving the existing FP32 weighted sum.
The second convolution advances in position order. Single-row tails,
last-token prediction, decode and speculative verification retain
their ordinary callbacks. The CUDA workspace is allocated on first
use per executor and bounded at 128 rows (about 48 MiB per device).

Build the standalone probe with AVX2 as above. Build the two CUDA
translation units for the Small fixture with the shared GEMV source:

```sh
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Itest -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu -o "$WORK/cohort.so"
```

On the two RTX PRO 6000 Max-Q GPUs use the independent rotation
settings above, including the 24/24 split, 74/80 GiB expert budgets,
352 GiB RAM, 60 GiB immediate pinning and 31 outputs. Use a fresh
process per arm. Pass `--prefill-width 64 --logit-digest` in all arms,
adding `--prompt-moe` only in the middle one. The four prompt lengths
are 79, 86, 97 and 88. For singleton use `--repeat 12`, discarding
the first four requests from warm timing. Each of the 36 requests
matched every token and the complete post-softcap logit digest of
the earlier four-row control. No host expert evictions occurred.

| Warm singleton median [min, max] | Before | Grouped | After |
|---|---:|---:|---:|
| Prefill tok/s | 13.22 [11.44, 14.45] | 16.37 [14.90, 17.82] | 13.87 [12.43, 14.98] |
| First token s | 6.78 [5.50, 7.44] | 5.33 [4.56, 6.13] | 6.39 [5.28, 7.47] |
| Decode tok/s | 13.87 [11.30, 16.17] | 15.05 [12.34, 17.45] | 13.92 [11.48, 16.60] |
| End-to-end output tok/s | 3.59 [3.15, 3.87] | 4.26 [3.71, 4.59] | 3.74 [3.15, 4.00] |

The prefill median ratio was 1.238 [1.202, 1.279] and 1.180
[1.159, 1.237] using 10,000 paired bootstrap draws stratified by
prompt. These intervals describe this rotation with two warm samples
per prompt. The 700 warm prompt tokens took 53.02, 42.83 and 51.18 s.
The corresponding expert uploads were 502.54, 502.84 and 502.54 GiB.
GPU 1 recorded ten more prompt misses and eight more decode misses
with grouping. Cache contents can differ even with the same touch
order and configured budgets. The ordinary decode path also timed
faster in the middle process, so attribute the observed speedup to
the measured configuration and avoid inferring a kernel-only gain.

For four independent requests replace the repeat count with
`--repeat 7 --pipeline overlap --pipeline-requests 4`. Discard the
cold cohort. Each request owns its own history. Within one layer,
grouping combines positions of the same request only. Concurrent
requests overlap on the two stages. Aggregate rates use total tokens
divided by elapsed phase time, including stage waits. TTFT is the
median of the four requests in each cohort.

| Warm four-request median [min, max] | Before | Grouped | After |
|---|---:|---:|---:|
| Prefill tok/s | 21.41 [19.95, 21.71] | 22.44 [21.51, 24.11] | 21.78 [21.71, 21.96] |
| First token s | 16.30 [16.08, 17.49] | 15.55 [14.47, 16.23] | 16.02 [15.89, 16.08] |
| Decode tok/s | 20.36 [20.20, 20.80] | 19.81 [18.27, 21.08] | 20.92 [20.85, 20.99] |
| End-to-end output tok/s | 5.56 [5.30, 5.66] | 5.73 [5.43, 6.12] | 5.69 [5.67, 5.72] |

Prefill ratios were 1.048 [1.004, 1.103] and 1.030 [1.003, 1.077].
End-to-end ratios were 1.029 [0.974, 1.081] and 1.007 [0.971, 1.056].
Keep grouping opt-in. The four-request benefit is small and the
end-to-end intervals include parity. All 84 pipeline requests matched
the independent tokens and logit digests. All 18 warm cohorts passed
the RAM residency check with zero additional expert reads. Peak sampled
device usage was 85,620 and 90,864 MiB. The latter leaves 7,023 MiB
on GPU 1. The 8 GiB reserve guides cache admission only. Subsequent
allocations like the output head can reduce free space further. Both
controls also reached that peak. Expert payloads stayed within budget.

Local evidence `prompt-group.4GTHFm` includes the checksums, exact run
script, GPU samples, request reports, bootstrap script and results.
This panel covers short prompts and 31 outputs. It does not measure
long-prompt performance or MTP combined with grouped prefill. The
next experiment should isolate copy stalls from grouped projection
time. Current staging completes all missing uploads before launching
any projection work.

### Overlapping prompt projections and expert refill, 2026-12-14

Use the preceding 64-row grouped prompt experiment with `--prompt-moe`
on **all** arms. Add `--prompt-overlap` only to the middle process.
Keep the same toolchain, hardware, precision, prompts, host/device
budgets, repeat counts and logit checks. The extra switch affects
mixed windows of resident and missing picks. The driver uses its
ordinary grouped projection when all or none are resident.

The router returns the initial missing masks. A stable counting sort
in the native host partitions picks by residency and expert. The
executor submits the resident subset on its nonblocking stream before
the Python cache driver replays touches in the original order. While
the subset runs, descriptor updates use the same legacy stream as
uploads. Clearing an early reader's descriptor drains its stream
before a slot can be recycled. The second pass handles the remaining
picks on the execution stream. The passes write disjoint slots, then
the ordinary reduction reads all eight contributions in order.
A staging error drains pending work before releasing the stage lock.

For the synthetic CUDA check run
`python3 -B test/inkling2_small_cuda_route.py "$WORK/cohort.so" --overlap`.
The test abandons a split, rejects an incomplete refill, and then
retires the only nonzero expert immediately after submission,
overwrites its weights and checks all 64 outputs against the original
scalar contribution. The independent CUDA sequence-state checks and
host cache tests also passed.

| Warm singleton median [min, max] | Before | Overlap | After |
|---|---:|---:|---:|
| Prefill tok/s | 14.71 [13.33, 16.39] | 17.20 [15.57, 18.41] | 14.79 [13.04, 15.54] |
| First token s | 5.89 [5.06, 7.02] | 5.15 [4.41, 5.85] | 6.06 [5.08, 6.95] |
| Decode tok/s | 13.86 [11.23, 16.67] | 14.87 [12.47, 17.30] | 13.80 [10.84, 16.09] |
| End-to-end output tok/s | 3.94 [3.32, 4.20] | 4.40 [3.84, 4.67] | 3.82 [3.31, 4.05] |

The paired prefill ratios were 1.169 [1.156, 1.182] and 1.163
[1.158, 1.176] using the same bootstrap as above. Summed prefill
time for 700 warm tokens was 47.74, 41.15 and 48.38 seconds.
All arms uploaded 502.84 GiB of experts for warm prefill. Across
the full candidate process 1,104 mixed windows submitted 253,100
resident picks early. The stream still had outstanding work just
after the first missing descriptor was published in 663 windows.
This count does not measure overlap duration. The candidate also
moved sorting into native code. The unchanged decode path varied
by about 7% and each prompt has only two warm singleton observations.
Treat these as configuration measurements.

| Warm four-request median [min, max] | Before | Overlap | After |
|---|---:|---:|---:|
| Prefill tok/s | 21.28 [20.82, 21.81] | 23.17 [23.05, 24.36] | 23.20 [22.94, 24.17] |
| First token s | 16.40 [16.00, 16.76] | 15.06 [14.32, 15.13] | 15.04 [14.44, 15.21] |
| Decode tok/s | 18.71 [18.28, 19.18] | 19.80 [19.60, 20.84] | 20.34 [19.97, 20.99] |
| End-to-end output tok/s | 5.42 [5.31, 5.56] | 5.86 [5.82, 6.16] | 5.91 [5.83, 6.14] |

The four-request prefill ratios were 1.089 [1.060, 1.116] and
0.999 [0.959, 1.013]. Median expert uploads stayed at 269.45 GiB
per warm prefill cohort. Of 2,633 mixed windows, 1,868 still had work
pending at the first refill. The second control matched the candidate
on prefill and ran slightly faster on decode. Keep overlap opt-in.
All 18 warm cohorts passed the RAM residency check. Peak sampled
VRAM across the experiment was 89,306 and 89,298 MiB.

For an additional integration check, repeat the singleton overlap
run in a separate process replacing `--logit-digest` with
`--verify-mtp "$WORK/draft.so" --mtp-reference "$OVERLAP/generation.json" --target-width 2 --draft-prefix`.
Here OVERLAP is the independent greedy candidate's output directory.
This combines grouped prompt projection, refill overlap and two-row
target verification. Across eight warm requests, 92 proposals were
accepted and 50 target rows discarded. Median prefill was 17.49
[16.10, 18.96] tok/s and decode 12.26 [11.70, 13.77] tok/s. Warm
decode uploaded 162.12 GiB versus 129.08 GiB for greedy. This was
one additional process for correctness, without bracketing MTP for
performance. Greedy remains the default.

All 36 singleton requests, 84 pipelined requests and 12 MTP requests
matched their reference token sequences and post-softcap logit digests.
Local evidence `prompt-overlap.a5bwb0` contains the exact invocations,
hashes, timing analysis, GPU samples and per-process reports. The
short panel leaves long prompts and cross-request expert fusion open.
The next candidate is reusing a decoded weight across several selected
rows inside a warp while preserving each row's FP32 accumulation order.

### Sharing expert weights across prompt rows

The Small probe accepts `--prompt-reuse 1|2|4` with `--prompt-moe`.
The default remains one pick per warp. With four, pack adjacent
selections of the same expert into groups of four, then pairs and
singletons. Pack early and late ranges separately under `--prompt-overlap`.
Each warp decodes a weight once for all its picks in both projections.
Separate FP32 accumulators retain the original per-pick FMA and warp
reduction order. Results scatter to their original slots before the
weighted sum. The experiment adds bounded host scratch and keeps the
same device buffers, admission policy and transfer schedule.

On the six short traces above, excluding each final scalar token, a
64-row sweep gives 70,656 picks. For each expert with n picks, count
floor(n/4) + floor((n mod 4)/2) + n mod 2 groups. This predicts
35,483 groups. A single partially populated group for three rows
would give a different estimate. These counts describe the number of
weight decodes per output channel, independent of actual DRAM traffic.

Run the overlap experiment above with the same four prompts (79, 86,
97 and 88 tokens), 31 predictions per request and width 64. Use reuse
1 / 4 / 1 in separate processes for each concurrency. Each singleton
process runs three rotations and discards the first for timing.
Ratios use paired bootstrap resampling within prompts, 10,000 draws,
seed 137 and 95% percentile intervals. Each prompt has only two warm
observations. The four-request comparison resamples whole warm cohorts.

| Warm singleton median [min, max] | Before | Four rows | After |
|---|---:|---:|---:|
| Prefill tok/s | 18.25 [16.46, 19.50] | 18.75 [16.95, 20.04] | 18.20 [16.55, 19.50] |
| First token s | 4.85 [4.17, 5.54] | 4.72 [4.06, 5.40] | 4.85 [4.18, 5.53] |
| Decode tok/s | 15.44 [13.25, 17.89] | 15.51 [13.12, 17.95] | 15.45 [13.09, 17.89] |
| End-to-end output tok/s | 4.67 [4.04, 4.92] | 4.75 [4.13, 5.02] | 4.65 [4.05, 4.92] |

The prefill ratios were 1.027 [1.025, 1.028] and 1.030 [1.026, 1.032].
Across all three candidate rotations 72,234 singles, 46,245 pairs and
58,467 quads covered 398,592 picks, reducing repeated weight decoding
by 55.61%. Across 700 warm prompt tokens each arm still incurred
26,730 misses in 268,800 picks and uploaded 502.84 GiB, including
121.80 GiB pinned. Prefill took 38.83 / 37.80 / 38.83 seconds.
Applying earlier isolated copy rates to this mix gives 19.15 seconds
of estimated copy work. Actual exposed time depends on overlap.

| Warm four-request median [min, max] | Before | Four rows | After |
|---|---:|---:|---:|
| Prefill tok/s | 25.02 [23.68, 25.08] | 25.64 [25.21, 25.75] | 25.00 [24.54, 25.20] |
| First token s | 13.94 [13.91, 14.74] | 13.60 [13.55, 13.84] | 13.95 [13.84, 14.22] |
| Decode tok/s | 21.11 [21.08, 21.17] | 21.15 [21.06, 21.17] | 21.08 [21.01, 21.19] |
| End-to-end output tok/s | 6.31 [6.06, 6.31] | 6.42 [6.34, 6.44] | 6.30 [6.21, 6.34] |

Across six warm cohorts per arm the aggregate prefill ratios were
1.025 [1.020, 1.044] and 1.026 [1.021, 1.030]. Median prompt uploads
remained 269.45 GiB per cohort. The complete candidate run covered
930,048 picks with 168,546 singles, 107,905 pairs and 136,423 quads.
The groups share weights within a prompt. Concurrent requests still
use separate prompt sweeps on the two-stage pipeline.

The CUDA route test with `--overlap --reuse 2` and `--overlap --reuse 4`
compares 63 distinct input rows with scalar projection, including slot
recycling, abort, incomplete refill and tails. Group counts were
8/248/0 and 8/8/120 respectively. The Blackwell build reported 39–40
registers per thread and no spills for these prompt specializations.

Repeat the separate MTP integration check above with
`--prompt-reuse 4` and the four-row reuse singleton candidate as
the independent greedy reference. The eight warm requests accepted
92 proposals and discarded 50 of 290 target rows. Median prefill was
17.97 [16.57, 19.47] tok/s and decode 12.28 [11.74, 13.76] tok/s.
This single process uploaded 162.12 GiB during warm decode.
Keep greedy as the default.

All 36 singleton, 84 pipelined and 12 MTP requests matched the
reference tokens and post-softcap logit digests (4,092 predictions).
Peak sampled memory reached 89,292 and 90,858 MiB. Local evidence
`prompt-tiles.odBybh` holds the launch script, source hashes, build
log, per-process reports, GPU samples and timing analysis.

Keep reuse opt-in. The gain is small and the longest prompt was
97 tokens. The next experiment should compare 64 and 128-row sweeps
on longer real prompts, separating exposed refill time, host dispatch
and GPU work. A larger expert sweep could amortize misses across more
rows without changing attention tiles. Measure its effect on first
token latency and verify exact predictions before extending the window.

### Longer prompts and the LRU working set

On the same dual RTX configuration, widen only the expert sweep from
64 to 128 and back. Use the same binaries as the prompt reuse experiment
and `--prompt-moe --prompt-overlap --prompt-reuse 4 --generate 16
--logit-digest --repeat 8`. Rotate two raw prompts from revision
`75f4cc0` using the pinned checkpoint tokenizer without special tokens.
Take the leading tokens of each file, reserving room for the separately
encoded suffix including two leading newlines and a trailing newline.

| Source in test/ | Total tokens | Suffix text |
|---|---:|---|
| inkling2_small_text.c | 257 | Explain how these data types organize model state and write an example in C. |
| inkling2_small_pipeline.py | 385 | Summarize how these pipeline functions work and list the important checks in order. |

Each fresh process discards one rotation for timing and keeps three.
All 24 requests, including warm-up, matched the initial 64-row control
for their prompt across all 384 predictions and corresponding logit
digests. This is cross-width consistency on two inputs. The prior MTP
fixture has a separate 128-position limit and was excluded.

| Warm median [min, max] | 64 before | 128 | 64 after |
|---|---:|---:|---:|
| Prefill tok/s | 21.89 [19.08, 22.04] | 17.45 [17.14, 17.81] | 21.81 [21.77, 21.85] |
| First token s, 257 tokens | 11.75 | 14.96 | 11.77 |
| First token s, 385 tokens | 17.58 | 21.71 | 17.68 |
| Decode tok/s | 15.39 [13.68, 17.12] | 14.02 [11.28, 16.78] | 15.42 [13.73, 17.11] |
| End-to-end output tok/s | 0.99 [0.86, 1.28] | 0.85 [0.69, 1.01] | 1.06 [0.85, 1.27] |

Paired prefill ratios were 0.797 [0.794, 0.853] and 0.800
[0.799, 0.802] using the same stratified bootstrap as above. These
intervals capture repetition noise on this panel only.

| Totals over 1,926 warm input tokens | 64 before | 128 | 64 after |
|---|---:|---:|---:|
| Expert misses | 57,207 | 84,378 | 57,207 |
| Prompt uploads GiB | 1,079.33 | 1,601.65 | 1,079.33 |
| Decode uploads GiB | 40.94 | 60.03 | 40.94 |
| Route and early submission s | 0.66 | 0.66 | 0.67 |
| Upload and overwrite calls s | 44.48 | 62.93 | 44.70 |
| Remaining staging s | 9.92 | 10.27 | 10.15 |
| Projection completion s | 2.71 | 5.91 | 2.71 |
| Outside grouped expert callback s | 31.89 | 30.21 | 30.12 |
| Total prefill through first prediction s | 89.65 | 109.99 | 88.34 |

The probe records host monotonic intervals per stage. Subtract
`prompt_copy_ns` from `prompt_stage_ns` before adding the rows.
Upload calls include allocation for fresh slots and any waits inside
the calls. Early GPU work can overlap staging. Completion includes
ordered reduction and output transfer. The residual includes attention,
dense operations, the scalar final token and other host work. These
numbers do not establish device busy time or PCIe saturation.

Keep 64 rows for this budget. Sweeping twice as many rows changes
the order in which the global LRU visits layers. Both GPUs suffered
more misses on both inputs despite fewer sweeps. The 48% increase in
prompt bytes coincided with 18 additional seconds inside copy calls
and more subsequent decode transfers. All three processes loaded
13,890 experts into RAM without evictions. Peak sampled GPU memory
was 85,416 and 90,864 MiB. Evidence directory `wide.hP5Cs8` includes
the prompt generator, hashes, run script, reports and analysis.

The next cache experiment should replay the same routes with a
bounded working area for infrequently used experts, measuring how
much of the decode working set survives prefill. Keep transfer counts,
first-token latency and subsequent decode speed as separate gates.

### Window frequency and decode retention

The long-prompt experiment exposed a problem with global recency.
One wide sweep can make thousands of experts appear recently used.
The standalone Small qualification driver now accepts
`--frequency-cache` to count one reference per distinct expert in a
grouped prompt window and four per scalar access. A stage owns its
own scores and 32 LRU queues. Scores saturate at 31, survive slot
eviction and halve after 65,536 references. Aging rebuilds ties from
resident recency. Metadata stays bounded by the layer/expert table.
The least frequent eligible resident goes first. Hold the full window
selection during admission so a late resident cannot be evicted to
make room for another pick. Duplicate picks count as hits and retain
their individual projection and reduction slots. Existing GPU byte
budgets, free-space checks and retirement rules still apply.

Replay used two instrumented generations with 16-bit layer/expert
pairs. The trace matched the previous 257/385-token panel's predictions
and logit digests. A byte-only LRU reproduced GPU 0 traffic at widths
64 and 128. It underestimated GPU 1 traffic, where the allocator handles
two expert sizes and the actual free-space reserve. In one warm
two-request rotation at width 64, replay estimated 353.74/13.28 GiB
of prefill/decode uploads for LRU and 240.96/4.78 GiB for frequency.
The scalar weight and aging interval were selected using these prompts.
Use hardware measurements for the decision. Local evidence
`routes.OyVOYr` includes the capture and simulations.

#### Dual RTX measurements

Use the longer-prompt recipe above, holding width at 64 and toggling
only `--frequency-cache` off / on / off. The same six warm requests
per process and stratified bootstrap apply. Each control still had
57,207 prefill misses and 2,271 decode misses. The candidate had
40,056 and 669 respectively.

| Warm singleton | Before | Frequency | After |
|---|---:|---:|---:|
| Prefill tok/s, median [min, max] | 21.74 [19.39, 22.07] | 27.28 [22.42, 27.89] | 16.84 [16.33, 17.10] |
| Decode tok/s, median [min, max] | 15.17 [13.51, 17.06] | 20.37 [16.65, 23.14] | 13.08 [11.37, 15.05] |
| Wall output tok/s, median [min, max] | 1.00 [0.85, 1.28] | 1.21 [1.05, 1.62] | 0.82 [0.64, 0.99] |
| Median first token s, 257 tokens | 11.89 | 9.40 | 15.43 |
| Median first token s, 385 tokens | 17.63 | 14.14 | 22.61 |
| Total prefill uploads GiB | 1,079.33 | 755.33 | 1,079.33 |
| Total decode uploads GiB | 40.94 | 12.33 | 40.94 |
| Total grouped copy calls s | 44.67 | 31.58 | 65.85 |

Paired prefill ratios were 1.255 [1.198, 1.289] and 1.620
[1.489, 1.674]. Decode ratios were 1.343 [1.301, 1.356] and 1.557
[1.502, 1.574]. The identical control bytes took substantially longer
to copy on the second control. CPU workloads were active on the shared
host. Use the faster control for a conservative comparison. The first
two requests took 98.67/37.01, 96.62/39.93 and 103.92/51.77 seconds
through the first prediction. On the second cold prompt the candidate
decoded at 7.37 tok/s versus 8.96 and 7.72. No cold-start win follows.

Use the separate four-request panel from the sharing experiment
(79/86/97/88 tokens, 31 outputs each), with `--prompt-reuse 4`,
`--pipeline overlap --pipeline-requests 4 --repeat 7`. This panel
was excluded from policy selection. All 18 warm cohorts passed
`--require-warm-ram`. Throughput is aggregate across four requests.

| Warm median [min, max] | Before | Frequency | After |
|---|---:|---:|---:|
| Prefill tok/s | 23.30 [21.92, 23.59] | 37.47 [36.22, 37.91] | 25.77 [25.55, 25.93] |
| First token s | 14.97 [14.79, 15.92] | 9.30 [9.20, 9.62] | 13.53 [13.45, 13.66] |
| Decode tok/s | 19.61 [19.22, 19.74] | 30.77 [28.41, 32.21] | 21.11 [21.02, 21.17] |
| Wall output tok/s | 5.87 [5.61, 5.93] | 9.38 [8.93, 9.54] | 6.44 [6.40, 6.47] |
| Prefill uploads GiB | 269.45 | 166.69 [164.16, 169.23] | 269.45 |
| Decode uploads GiB | 97.72 | 38.64 [33.83, 48.24] | 97.72 |

Paired prefill ratios were 1.608 [1.597, 1.628] and 1.454
[1.418, 1.472]. Decode ratios were 1.569 [1.508, 1.622] and
1.458 [1.393, 1.508]. All 24 singleton and 84 pipelined requests
matched tokens and logit digests, including warm-up. Peak sampled
VRAM was 85,620 and 90,858 MiB. Evidence `freq.BN90kh` includes the
exact timed source, commands, hashes, per-process reports and analysis.
After timing, slot bookkeeping moved ahead of device descriptor
publication so a failed update can still be cleaned up.

#### Greedy and MTP verification after the cleanup fix

Run the four short prompts sequentially for 12 requests using
`--frequency-cache --prompt-reuse 4 --logit-digest`. Check against the
previous LRU greedy rotation, then replace `--logit-digest` with
`--verify-mtp "$WORK/draft.so" --mtp-reference "$GREEDY/generation.json" --target-width 2 --draft-prefix`
in a fresh process. Cache settings must match the new greedy rotation.
All 24 requests matched tokens and logit digests. The eight warm MTP
requests accepted 92 proposals, discarding 50 of 290 target rows.
Warm greedy and MTP median prefill rates were 23.06 and 23.05 tok/s.
Decode rates were 18.67 and 15.27 tok/s, with 73.98 and 102.86 GiB
of decode uploads. This was an integration check with one process
per mode. Keep greedy as the default. Evidence `freqmtp.uYNKWF`
records the cache mode in the command and greedy report. A subsequent
reporting change adds the flag directly to verification JSON.

Keep the frequency policy opt-in. The gains were measured on repeated
rotations. Test prompt turnover and long continuations with independent
requests before choosing defaults. All changes remain in the Small
qualification driver. No shipped Mini code or CUDA kernel changed.

### Prompt turnover and longer continuations

The repeated rotations above overestimate the benefit of retaining
high-frequency experts. Test each request only once per process.
Tokenize the 14 raw strings in
[test/fixtures/inkling2_small_turnover.json](../../test/fixtures/inkling2_small_turnover.json)
with the pinned tokenizer, no added special tokens. Use the previous
64-row overlap and four-row reuse configuration with
`--prompt-turnover --logit-digest --generate 128`. Pass the first
two token lists via `--prompt-ids` and `--alternate-prompt-ids`,
then one `--extra-prompt-ids` per remaining input. Use `--repeat 14`
for singleton and `--pipeline overlap --pipeline-requests 2 --repeat 7`
for pairs. The driver requires one unique prompt per lane per iteration.
Compare each pair with its corresponding two singleton sequences,
including logit digests and per-cohort token counts.

Toggle `--frequency-cache` off / on / off in fresh processes. All
requests reached 128 outputs. All 84 requests agreed on 10,752
predictions and their logit digests. Exclude the first two requests
per process from timing. The remaining requests still bring in new
experts. Each two-lane process read 234.78 GiB into RAM in the first
cohort and another 97.98 GiB over the six measured cohorts, with
zero RAM evictions. This exercise includes demand loading. The warm
RAM gate used for repeated cohorts does not apply.

| Median [min, max] | LRU before | Frequency | LRU after |
|---|---:|---:|---:|
| Singleton prefill tok/s | 9.19 [6.08, 15.38] | 16.30 [6.86, 19.42] | 14.09 [6.51, 16.79] |
| Singleton decode tok/s | 12.08 [8.41, 14.82] | 10.39 [7.40, 13.96] | 13.68 [9.13, 16.46] |
| Singleton output tok/s including prefill | 6.79 [4.89, 9.59] | 7.16 [4.56, 9.72] | 8.32 [5.03, 11.06] |
| Pair aggregate prefill tok/s | 15.62 [8.41, 19.93] | 17.57 [8.77, 23.42] | 15.58 [8.42, 19.94] |
| Pair aggregate decode tok/s | 16.91 [12.62, 21.54] | 15.22 [10.93, 19.16] | 16.90 [12.64, 21.58] |
| Pair output tok/s including prefill | 10.38 [6.92, 12.48] | 10.35 [6.49, 12.05] | 10.41 [6.93, 12.43] |

Singleton decode uploads increased from 762.77 to 1,325.30 GiB.
In pairs the prefill uploads fell from 754.97 to 616.87 GiB but
decode uploads rose from 1,095.72 to 1,394.65 GiB. Pooled p95 token
intervals in pairs were 209/239/208 ms. Paired bootstrap prefill
ratios for pairs were 1.125 [1.078, 1.251] and 1.127 [1.072, 1.261].
Decode ratios were 0.900 [0.861, 0.914] and 0.901 [0.862, 0.912].
Resample 12 singleton requests or six complete pairs with replacement,
10,000 draws and seed 137. Peak sampled GPU memory reached 85,484
and 90,866 MiB. Evidence directory `turnover.DkW9VP`. Retain LRU
as default. The turnover results rule out unconditional promotion
of the full frequency policy.

### Frequency during prefill, recency during decode

Repeat the turnover protocol with `--frequency-prefill-only` as the
candidate. Track scores as before, including during decode. Only
grouped prompt windows select victims by frequency. Scalar calls,
including the final prompt token, take the oldest resident. The two
policies share slots and byte limits. Each trial starts a fresh process.

| Median [min, max] | LRU before | Prefill only | LRU after |
|---|---:|---:|---:|
| Singleton prefill tok/s | excluded | 15.47 [7.01, 16.88] | 13.86 [6.65, 15.82] |
| Singleton decode tok/s | excluded | 13.18 [9.20, 16.17] | 13.49 [9.74, 16.17] |
| Singleton output tok/s including prefill | excluded | 8.16 [5.22, 10.58] | 8.10 [5.26, 10.45] |
| Pair aggregate prefill tok/s | 15.72 [8.60, 19.65] | 16.79 [9.27, 22.56] | 15.43 [9.01, 19.30] |
| Pair aggregate decode tok/s | 17.38 [13.56, 22.23] | 17.49 [13.33, 22.45] | 17.33 [13.44, 21.73] |
| Pair output tok/s including prefill | 10.56 [7.27, 12.56] | 11.13 [7.45, 13.17] | 10.35 [7.39, 12.41] |
| Median first token in pairs, s | 9.95 [7.05, 16.48] | 9.33 [6.05, 15.27] | 9.90 [7.13, 15.73] |

Exclude the first singleton control from timing because its process
swapped during host memory pressure. Both singleton controls agreed
on bytes. Prefill uploads fell from 762.08 to 681.26 GiB, while decode
uploads rose from 762.77 to 795.98 GiB. Against the remaining control
the end-to-end ratio was 1.007 [0.956, 1.062].

Across pairs, prefill uploads fell from 754.97 to 647.32 GiB and
decode uploads from 1,095.72 to 1,071.67 GiB. Pair prefill ratios
were 1.069 [1.008, 1.165] and 1.088 [1.021, 1.178]. Decode ratios
were 1.006 [0.990, 1.016] and 1.009 [0.995, 1.022]. End-to-end
ratios were 1.055 [1.012, 1.072] and 1.075 [1.016, 1.099].
Pooled p95 token intervals were 199/201/202 ms.

All 84 requests matched the earlier turnover reference for tokens
and logit digests, including 10,752 predictions. Peak sampled GPU
memory was 85,484 and 89,298 MiB. Evidence `prefillfreq.uLhTpH`.
Keep the option for paired experiments. LRU remains the default
given the limited panel and lack of a clear singleton speedup.
The sustained transfer volume makes the cost per uploaded byte a
useful next target across both modes.

### Overlapping host packing with expert uploads

The earlier whole-expert staging experiment paid for two serial
copies. This experiment splits each of the four weight and scale
extents into stripes of at most 2 MiB. Four CPU threads per device
fill one page-locked stripe while a CUDA stream uploads the other.
An event protects reuse of each stripe. The owner waits for the
stream before publishing the replacement expert. Scratch costs
4 MiB per device.

On core-1, run 128 uploads per GPU over 32 real expert samples per
device, including eight MXFP8 experts on the second card. Preallocate
destinations and check every byte of all 32 destinations after
each pass, then clear them. For each configuration discard the
first direct/striped/direct triple and measure six more. Rates
include host packing and synchronization. CPU figures are process
CPU seconds divided by elapsed seconds during striped transfers.

| Aggregate GiB/s | Direct before | Striped median [min, max] | Direct after | CPU cores |
|---|---:|---:|---:|---:|
| One GPU, unrestricted workers | 21.65 | 23.18 [23.10, 38.40] | 21.63 | 4.00 |
| Two GPUs, unrestricted workers | 25.04 | 24.70 [24.58, 25.02] | 25.00 | 7.57 |
| One GPU, spread workers | 21.81 | 37.42 [37.22, 37.50] | 21.77 | 3.99 |
| Two GPUs, spread workers | 25.02 | 48.39 [47.88, 48.64] | 24.95 | 7.63 |

CPU placement matters. On this Threadripper, assign worker i of
GPU g to logical CPU 8i + g across separate L3 domains. This is
a machine-specific experiment. Giving each team a shared mask
does not ensure that its threads occupy different cores. With
explicit placement, paired bootstrap ratios for the two-card
copy test were 1.934 [1.920, 1.948] and 1.939 [1.933, 1.947].
Evidence directory `striped-1797247552380`. These rates measure
copy capacity in isolation.

### Striped uploads on the changing-prompt panel

Repeat the turnover protocol at a0dfe69 with a temporary copy
helper, keeping LRU, 64-row windows, four-row expert reuse, route
overlap and all math unchanged. Reserve 8 MiB from the 60 GiB pin
budget in **all** arms. Only the middle arm uses it. Each device
uses its own upload thread and OpenMP team as above, with
`GOMP_SPINCOUNT=5000`. After retirement, a recycled slot receives
striped uploads from pageable RAM. Already pinned sources and fresh
allocations retain the existing copy path. Include dispatch and
completion in all timings. The helper is an external experiment.

Over the 12 measured singleton requests the first control moved
762.08 GiB into VRAM for 913 input tokens. It missed 39,948 times
in 350,592 expert selections. Decode moved another 762.77 GiB for
1,524 steps. VRAM budgets were 74 and 80 GiB against 350.26 GiB
of expert tensors. The host retained 332.76 GiB of expert payload
at peak with zero evictions. The host cache fills on demand, so
new requests can still trigger file reads. The first 61-token
prompt took 47.28 s through first prediction and uploaded 105.56
GiB. Exclude the first two requests from steady comparisons.

| Singleton prefill elapsed seconds | Before | Striped | After |
|---|---:|---:|---:|
| Route and early submission | 0.33 | 0.32 | 0.33 |
| Upload calls | 30.93 | 28.06 | 31.00 |
| Remaining staging | 19.53 | 19.03 | 19.64 |
| Projection completion | 2.53 | 2.54 | 2.54 |
| Outside grouped callback | 16.94 | 16.79 | 16.89 |
| Total | 70.26 | 66.74 | 70.40 |

These are host intervals with the same overlap caveats as the
window sweep. Staging includes source lookup, cache management,
slot retirement, waits and publication. The 72% spent inside staging
in the control warrants reducing misses and synchronization. It
does not measure PCIe saturation or GPU compute utilization.

| Median tok/s [min, max] | Before | Striped | After |
|---|---:|---:|---:|
| Singleton prefill | 14.70 [8.30, 17.27] | 16.01 [7.95, 18.71] | 14.78 [8.22, 17.29] |
| Singleton decode | 14.39 [11.20, 17.21] | 15.23 [10.79, 18.09] | 14.44 [11.09, 17.20] |
| Singleton including prefill | 8.68 [6.28, 10.87] | 9.29 [6.04, 11.81] | 8.71 [6.22, 10.97] |
| Pair aggregate prefill | 16.88 [10.73, 20.49] | 18.27 [10.21, 23.19] | 16.88 [10.71, 20.45] |
| Pair aggregate decode | 18.45 [14.98, 23.35] | 20.09 [14.73, 24.60] | 18.47 [14.96, 23.28] |
| Pair including prefill | 11.17 [8.48, 13.27] | 12.06 [8.22, 14.45] | 11.15 [8.47, 13.23] |

Using the turnover bootstrap, singleton end-to-end ratios were
1.070 [1.027, 1.085] and 1.067 [1.031, 1.082]. Pair ratios were
1.080 [1.013, 1.108] and 1.082 [1.012, 1.110]. Both pair prefill
intervals include parity. Pair p95 token intervals were 184/173/184 ms.
All 84 requests matched tokens and full logit digests across 10,752
predictions. Peak sampled GPU usage reached 85,484 and 90,866 MiB.
No process swap was seen in five-second samples.

Whole-process CPU time increased from 282 to 387 seconds for
singleton and from 318 to 438 seconds for pairs. Including cold
loading and cleanup, elapsed time fell from 309 to 304 seconds
and from 251 to 246 seconds respectively. Keep the helper external
given the CPU cost, topology dependence and dispatch overhead.
The next experiment should separate compulsory first reads from
recurrent misses, then measure the cost of per-expert publication
and retirement on a GPU timeline. Evidence `stripetest.xbR9T8`
contains the staged probe, script, reports, hashes and analysis.
The `freq` directory label denotes the middle arm only. Frequency
eviction was disabled throughout.

### Where the GPUs wait under turnover

On core-1, repeat the direct-copy singleton control above using
Nsight Systems 2026.5.2. Start CUDA profiler capture inside request
14, after creating the new lane. End collection after the last
prediction. Separate NVTX ranges cover 96 prompt tokens through the
first prediction and 127 subsequent steps. All 1,792 predictions
matched the control's tokens and logit digests. The profiler increased
elapsed times from 5.56/8.81 to 5.88/9.58 seconds on this request.

| Union of device intervals across both cards, seconds | Prefill | Decode |
|---|---:|---:|
| Kernel only | 0.827 | 3.032 |
| Copy only | 2.374 | 2.721 |
| Copy and kernel simultaneously | 0.137 | 0.000 |
| Neither active, inside a traced CUDA API | 1.140 | 1.953 |
| Outside both sets of intervals | 1.402 | 1.872 |

Clip each event to its phase, split at every start and end, and
count each interval once. Only 0.002 s of prefill and 0.003 s of
decode had simultaneous GPU activity across the two devices. The
singleton splits layers in sequence. The last row includes CPU work,
file access, scheduling and profiler overhead. Kernel intervals do
not measure SM occupancy. The trace cannot establish link saturation.

Within the CUDA API gaps, bulk host uploads (at least 256 KiB)
account for 505/706 ms. Allocation, free and free-space queries
account for 408/404 ms. The 48-byte descriptor-sized host copies
account for only 16/16 ms of gaps. All explicit stream waits together
account for 23/41 ms. These measurements shift priority to avoiding
repeated large transfers and allocation churn.

Two clues from this trace and the unprofiled panel:

- The 24/24 split puts both expert sizes on the second card.
  Over 913 measured prompt tokens, GPU 0 reused a slot for all
  21,792 misses. GPU 1 reused only 6,584 slots in 18,156 misses.
- Prefill transferred 144 matrices of 56,623,104 bytes each,
  7.59 GiB for these three projections per layer alone.
  The attention bank is shared within a cohort but normally dies
  with its last sequence. The next request pays again.

Evidence `timeline.EwuGqh` includes the capture, range annotations,
source hashes, reports and interval analysis.

### Allocation reuse with changing prompts

Repeat the striped experiment's direct-copy controls with
`--slot-window 32` in the middle arm. Count fresh expert allocations
as misses minus reused slots, excluding two singleton requests or
one pair. A longer victim search substantially reduced fresh decode
allocations. Prefill still encountered long runs of mismatched sizes.

| Measured phase | Fresh allocations, control → 32 | Median tok/s before / 32 / after |
|---|---:|---:|
| Singleton prefill | 11,572 → 9,483 | 13.83 / 14.05 / 13.99 |
| Singleton decode | 8,981 → 4,300 | 13.67 / 13.66 / 13.58 |
| Pair aggregate prefill | 10,476 → 8,983 | 15.82 / 15.28 / 15.19 |
| Pair aggregate decode | 14,269 → 6,054 | 17.41 / 17.66 / 17.05 |

Singleton output including prefill was 8.21 / 8.23 / 8.14 tok/s.
Paired output was 10.50 / 10.50 / 10.14 tok/s. Against the faster
control, end-to-end bootstrap ratios were 1.003 [0.981, 1.024]
and 1.000 [0.960, 1.016]. Prefill upload volume increased by
2.33 GiB for singletons and 3.35 GiB for pairs. Keep strict LRU
as the default. All 10,752 predictions matched including logit
digests. Peak GPU usage was 85,484 and 89,300 MiB. Evidence
`turnslot.4SAShg`.

### Reusing immutable attention matrices across requests

For the standalone Small probe, add `--retain-dense` alongside
`--resident-dense`. The stage owns one lazily populated matrix bank
for the lifetime of the loaded checkpoint. Each request still creates
and destroys its own KV, convolution state, scratch and CUDA stream.
The first lane borrows the bank and can share it with its cohort as
before. A subsequent cohort cannot borrow it until every lane has
retired. A failed bank cannot be rebound. No other model or checkpoint
uses the bank. Omit the option for the original per-cohort lifetime.

Build with the cohort library command above and run
`python3 -B test/inkling2_small_cuda_state.py "$WORK/cohort.so"`.
The isolation fixture changes the supplied host projection after
teardown to distinguish actual weight reuse from re-upload, checks
position zero against a fresh history, and rejects range mismatch,
early release and admission while a child still owns the bank.
When using independent MTP controls, the greedy report must use
the same dense lifetime.

Use the same turnover protocol, strict LRU, 61,432 MiB pin budget
and a single rebuilt CUDA binary for all arms. Toggle only
`--retain-dense` off / on / off. The first request still uploads the
bank. First predictions for the cold 61-token request took 48.49 /
51.63 / 51.37 s. Exclude the first two requests or first pair.
Medians and ranges below count the same 12 distinct warm requests.

| Metric | Before | Retained [min, max] | After |
|---|---:|---:|---:|
| Singleton prefill tok/s | 15.13 | 16.56 [9.25, 19.20] | 14.94 |
| Singleton first token s | 5.27 | 4.93 [3.23, 8.10] | 5.26 |
| Singleton decode tok/s | 14.49 | 14.51 [10.76, 17.51] | 14.49 |
| Singleton output including prefill tok/s | 8.78 | 9.03 [6.43, 11.59] | 8.84 |
| Pair aggregate prefill tok/s | 16.71 | 17.57 [10.87, 21.55] | 16.74 |
| Pair median first token s | 9.22 | 8.66 [6.27, 13.04] | 9.16 |
| Pair aggregate decode tok/s | 18.48 | 18.02 [13.58, 22.41] | 18.05 |
| Pair output including prefill tok/s | 11.06 | 11.13 [8.06, 13.40] | 11.07 |

Singleton prefill bootstrap ratios were 1.095 [1.056, 1.161] and
1.109 [1.062, 1.165]. Pair prefill ratios were 1.052 [1.029, 1.086]
and 1.049 [1.030, 1.066]. Pair end-to-end ratios were 1.006
[0.992, 1.027] and 1.006 [1.003, 1.023]. Both pair decode
intervals include parity. Pooled pair p95 intervals were
192/195/194 ms. Prefill expert uploads increased from 762.08
to 766.78 GiB for singletons and 754.97 to 759.32 GiB for pairs.
The dense lifetime affects the free-space check on expert admission.

All 10,752 predictions matched the independent reference, including
logit digests. Both stage budgets passed and peak GPU samples reached
85,484 and 89,296 MiB. No swap was observed in process samples.
Evidence `retained.6sPFTd`. Keep retention opt-in for loaded-worker
experiments. It improves warm time to first token on this panel.
There is no established paired end-to-end speedup.

Repeat the independent four-prompt MTP verification above with
`--retain-dense` in both processes, 31 outputs and 12 requests
per process. The greedy control matched the earlier rotation.
MTP matched all 372 committed tokens and full logit digests.
It accepted 92 draft predictions over the eight warm requests.
Warm median decode was 19.06 tok/s greedy and 15.68 tok/s MTP.
This single comparison checks integration only. Keep greedy as the
default. Evidence `densemtp.PWRPBv`.

### Overlap first reads with prompt uploads

Pass `--prompt-reads` with `--prompt-moe` and a host expert budget.
Only a stage with room for its whole bank starts a reader. A smaller
stage keeps synchronous loading, since a RAM eviction could invalidate
the predicted sequence of first reads. No extra pinned pool is needed.

After routing a window the stage knows which experts have never
entered RAM. It walks distinct picks in first-use order. The owner
reserves the final cache destination, including pinned storage when
eligible. A single worker fills it from the checkpoint. The owner
joins the read before admitting its bytes and starts the next read
before uploading the current expert. One future per stage limits
outstanding work. No reader edits the LRU or submits CUDA work.
An aborted window joins its pending read before releasing the
unpublished storage. The scalar tail and ordinary decode keep their
existing access paths.

Repeat the retained-weight turnover experiment with `--retain-dense`
in all arms and `--prompt-reads` only in the middle. Run 14 distinct
prompts with 128 outputs each as singletons or seven successive pairs.
The first two requests populate the caches. Later requests can still
introduce new experts. Use separate processes and leave the OS file
cache alone.

| Median [min, max] | Before | Read ahead | After |
|---|---:|---:|---:|
| Singleton prefill tok/s | 14.26 [9.43, 17.11] | 16.73 [8.01, 19.13] | 15.29 [6.62, 18.21] |
| Singleton first token s | 5.84 [3.62, 8.21] | 4.84 [3.32, 9.36] | 5.17 [3.41, 11.32] |
| Singleton decode tok/s | 13.41 [10.64, 15.85] | 13.70 [10.25, 16.72] | 13.92 [9.44, 16.95] |
| Singleton output including prefill tok/s | 8.29 [6.71, 10.90] | 8.78 [5.88, 11.36] | 8.56 [5.17, 11.12] |
| Pair aggregate prefill tok/s | 16.53 [8.58, 20.53] | 17.50 [10.18, 21.67] | 15.82 [8.57, 20.60] |
| Pair median first token s | 9.29 [6.81, 16.53] | 8.61 [6.25, 13.92] | 9.73 [6.90, 16.54] |
| Pair aggregate decode tok/s | 17.27 [12.62, 21.07] | 17.24 [12.66, 21.19] | 17.13 [12.64, 21.15] |
| Pair output including prefill tok/s | 10.57 [6.98, 12.46] | 10.80 [7.53, 12.81] | 10.37 [6.98, 12.35] |

Paired bootstrap prefill ratios against the two controls were
1.173 [1.059, 1.300] and 1.094 [1.016, 1.151] for singletons,
1.059 [1.034, 1.120] and 1.106 [1.058, 1.189] for pairs.
Pair end-to-end ratios were 1.022 [1.019, 1.048] and
1.041 [1.021, 1.079]. Singleton end-to-end and both decode modes
did not clear both controls. Pooled pair p95 intervals were
205 / 205 / 206 ms.

Cold singleton first tokens took 48.40 / 49.14 / 52.95 s.
The process read the same 332.76 GiB of expert payload but Linux
charged 164.55 / 250.60 / 285.76 GiB of storage reads. Bootstrapping
requests within this panel cannot account for OS cache state.
The first pair took 71.55 / 65.60 / 71.02 s through both first tokens.

Read-ahead covered 194.13 GiB for singletons and 103.15 + 116.33 GiB
for pairs, including cold requests. All three arms uploaded identical
expert bytes per phase per request or pair. No RAM evictions or
sampled process swap occurred. Peak GPU samples reached 85,484 and
89,112 MiB. All 10,752 predictions matched tokens and logit digests.
Evidence `promptreads.CJTFd7`. Keep read-ahead opt-in. It can hide
some compulsory reads but does nothing for a fully RAM-resident
working set. The CUDA path and Mini are unchanged.

Repeat the preceding MTP integration check with `--prompt-reads` in
both processes. All 372 committed tokens and full logit digests matched.
The eight warm requests accepted 92 proposals, with median decode
19.17 tok/s greedy and 15.52 tok/s MTP. Evidence `readmtp.sGKnh6`.
The GPU runs preceded local interruption cleanup hardening and
report formatting. The final host suite exercises an interrupted
submission that must join before unpinning.

### Overlap scalar expert projections with refills

The Small CUDA test driver accepts `--decode-overlap` alongside
`--prompt-overlap` and either logit digests or an independent MTP
control. A scalar route with all eight experts resident still takes
the fused path. A route with no hits still uses ordinary fallback.
A mixed route now reuses the device input and the original selection
in a single row of the prompt workspace. The GPU projects resident
picks while the host refills missing slots. The remaining picks write
disjoint outputs, then reduction follows the original pick order.
A failed refill drains outstanding work before fallback or teardown.

`split_groups` counts completed mixed scalar groups, including scalar
prompt tails. Prompt tile counts exclude them. `busy_refills` covers
both paths. This shares the prompt projection kernels and retirement
rules without changing the model, quantization or Mini runtime.

Repeat the preceding turnover panel with `--prompt-reads` in all
arms and `--decode-overlap` only in the middle. Both RTX PRO 6000s run
one split model with 74 and 80 GiB of expert slots, 352 GiB of host
expert capacity including 61,432 MiB pinned, and 64-row prompt windows.
Report 12 singleton requests or six pairs after warm-up. Decode
excludes the first prediction per request.

| Median [min, max] | Before | Scalar overlap | After |
|---|---:|---:|---:|
| Singleton prefill tok/s | 16.56 [8.04, 18.29] | 16.28 [8.01, 19.44] | 16.38 [8.04, 19.10] |
| Singleton first token s | 5.08 [3.39, 9.33] | 4.93 [3.19, 9.36] | 5.11 [3.25, 9.33] |
| Singleton decode tok/s | 13.35 [10.56, 16.23] | 14.40 [9.62, 17.44] | 13.29 [8.99, 16.40] |
| Singleton output including prefill tok/s | 8.44 [5.99, 11.11] | 9.00 [5.67, 12.03] | 8.53 [5.46, 11.32] |
| Pair aggregate prefill tok/s | 17.21 [10.22, 21.27] | 17.36 [10.24, 21.21] | 17.35 [10.20, 21.41] |
| Pair median first token s | 8.78 [6.27, 13.86] | 8.79 [6.27, 13.84] | 8.76 [6.23, 13.90] |
| Pair aggregate decode tok/s | 17.01 [12.61, 21.18] | 18.12 [13.20, 22.40] | 17.07 [12.61, 21.13] |
| Pair output including prefill tok/s | 10.75 [7.52, 12.77] | 11.11 [7.73, 13.37] | 10.73 [7.51, 12.82] |

Pair decode ratios against the two controls were 1.065 [1.052, 1.070]
and 1.062 [1.042, 1.068]. Pair end-to-end ratios were 1.034
[1.030, 1.048] and 1.035 [1.026, 1.041]. Pooled p95 token
intervals were 209 / 201 / 209 ms. Singleton decode ratios were
1.078 [0.985, 1.108] and 1.083 [1.043, 1.099]. The first two
measured singleton requests lost time against the first control.
Intervals use 10,000 paired bootstrap resamples of the measured
requests or pairs, seed 137, reporting the central 95%. They do
not capture process-to-process variation. Keep this option experimental.

All 10,752 predictions matched the reference tokens and post-softcap
logit digests. Every request or pair uploaded identical bytes by phase
across arms. The candidate split 34,043 scalar groups for singletons
and 43,915 for pairs including warm-up. No RAM cache evictions or
sampled process swap. Peak whole-card samples were 85,484 and
90,866 MiB. Evidence `decsplit.tmrRk9`.

The separate frequency-cache greedy control initially stopped on an
incomplete refill. A new pick can score below every existing entry and
be evicted by the next insertion. Frequency replacement now holds all
eight picks until the group is staged. The host regression reproduces
the failure with eight slots. LRU, including the turnover runs above,
uses its existing order. The rerun matched all 372 committed tokens
and logit digests across independent greedy and MTP processes. The
eight warm requests accepted 92 proposals, with median greedy / MTP
decode of 20.32 / 16.62 tok/s. Evidence `splitmtp.95T549` (failure)
and `splitmtp.IEh56E` (rerun).

#### Why a similarly sized DeepSeek checkpoint can run faster

I inspected the local [Diffbot 1017 pack](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000)
under `/data/models/safetensors/deepseek_v4_1/flash-1017/exl3-3bpw-tp2`.
Sum the data-offset lengths in all 48 safetensors headers. Count keys
starting with `layers.` and containing `.ffn.experts.` as target routed
experts. Count `.engram.embed.` separately. The pack contains 190.48 GiB
of routed experts, 103.00 GiB of Engram lookup tables and 15.50 GiB
of everything else, including the drafter. The table size contributes
to capacity while only selected entries participate in a step.

| Target routed experts only | Small | DeepSeek 1017 EXL3 |
|---|---:|---:|
| Encoding | NVFP4 / MXFP8 | 3-bit |
| Layers × picks | 48 × 8 | 40 × 6 |
| Picks per token | 384 | 240 |
| Full banks | 350.26 GiB | 190.48 GiB |
| Selected weights per token, one pass | 7.30 GiB | 2.98 GiB |

Both have 384 routed experts per layer. Multiply bank size by picks
per layer divided by 384. This estimates selected payload before
reuse, excluding shared experts, attention, the output head, replay
and speculation. It predicts neither PCIe traffic nor a speed ratio.

The local Diffbot recipe assigns 10,064 experts permanently to VRAM,
leaves 5,296 in pinned RAM and adds 512 hot slots per GPU. It runs
cold experts alongside resident work, either directly over PCIe or on
CPU cores. Its 16,384-token prefill chunks, tensor parallel execution,
INT8 tensor-core projections, CUDA graphs and five-token DSpark
drafting change the amount of work amortized per transfer and launch.
Its published 40K fresh prefill and speculative coding numbers are
external results. We did not run that server in this comparison.

In the Small overlap arm the 913 measured singleton prompt tokens
required 766.78 GiB of expert uploads, just 182.02 GiB from pinned
sources. Of 65.39 s to first tokens combined, the host spent 49.68 s
staging grouped picks, including 32.86 s in upload calls. These
intervals include waits and can overlap kernel execution. They do
not establish PCIe saturation. During decode, 41,161 of 585,216
picks missed, costing 762.77 GiB for 1,524 steps. Measure cold
expert execution without mandatory cache admission and weight reuse
on real long prompts before attributing the difference to GPU math.

### Mini and Small on identical prompt IDs (core-1, 2026-12-14)

Use the final Hungarian prompt in `test/fixtures/inkling2_small_turnover.json`
without a chat wrapper. Both tokenizer files have SHA-256
`7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6`.
Disable speculation and prefix reuse, reset sequence state, select
greedily and time through the first token separately from the remaining
127 steps. Each model produces its own continuation.

- Mini uses the v0.5.0 release build objects on GPU 0 with NVFP4,
  BF16 KV and graphs. A scratch client submits the raw IDs, times
  the first output callback and checks exact repeats.
- Small uses the preceding overlap configuration at `f612b89`, LRU,
  FP32 KV and two sequential 24-layer stages. The test driver includes
  host routing callbacks and logit hashing. Repeat the final prompt
  seven more times after the turnover run. All 2,688 predictions
  matched the corresponding singleton tokens and logit digests.
- Both rates use six repeated requests outside the profiler capture
  range in Nsight Systems 2026.5.2. Trace the eighth Mini request and
  the first two Small executions of the final prompt. Enable CUDA and
  NVTX, node tracing for Mini graphs, no CPU sampling. Split the timeline
  at the first prediction and count interval unions as above.

| Warm 96 in / 128 out | Mini | Small |
|---|---:|---:|
| Prefill tok/s, median [min, max] | 2,798 [2,795, 2,800] | 32.51 [31.04, 32.56] |
| Decode tok/s, median [min, max] | 236.51 [236.43, 236.59] | 16.61 [16.18, 16.62] |

| Traced warm request (milliseconds) | Mini prefill | Small prefill | Mini decode | Small decode |
|---|---:|---:|---:|---:|
| Kernel only | 33.42 | 735 | 529.52 | 2,892 |
| Copy only | 0.14 | 852 | 0.32 | 2,283 |
| Both | 0 | 231 | 0 | 24 |
| Neither | 1.22 | 1,239 | 11.94 | 2,719 |

Small still uploaded 32.97 GiB for prefill and 66.69 GiB for decode
on **every** replay. Its 127 traced decode steps used 125,366 explicit
kernel launches and 40,255 stream synchronizations. Mini had 127
graph launches and 508 stream synchronizations. This counts host
submissions, not the number of kernels executed inside graphs.
The gap outside kernel execution includes synchronization, host
work and profiling costs. It cannot all be recovered by graphs.

#### Remove expert misses from the comparison

Use the first 16 IDs of the same prompt and generate 16 tokens.
This smaller trace isolates repeated requests whose selected experts
fit in the configured slots. Small repeated 21 times with identical
tokens and logit digests. Both models kept their normal KV reset.
All six measured Small requests had zero expert uploads. The first
scratch attempt assumed 14 input prompts and stopped on index 1.
The rerun repeats the last available prompt for either panel size.

| Warm 16 in / 16 out | Mini | Small |
|---|---:|---:|
| Prefill tok/s, median [min, max] | 1,078 [1,077, 1,078] | 47.08 [44.49, 49.69] |
| Decode tok/s, median [min, max] | 252.83 [252.48, 252.91] | 29.78 [27.52, 30.15] |

In the last captured 15-step decode, Small spent 293 ms in GPU kernels
and 14 ms in copies. For another 247 ms neither GPU ran a traced kernel
or copy. Mini spent 58.45 ms in kernels out of 59.99 ms. Small executed
929 explicit kernel launches, 914 asynchronous copies and 241 stream
synchronizations per step. Mini issued one graph launch, three
asynchronous copies and four stream synchronizations per step.

The Small trace includes 289 host uploads and 192 downloads of exactly
18,432 bytes per step (one FP32 hidden vector), plus 48 downloads of
68-byte routes. Inspect `ifn_small_cuda_route_group`, the attention
callback and state convolution in the test CUDA driver. Even a cache
hit sends inputs to the device and brings results back. Route selection
and the host cache policy are in the critical path at every layer.
The 800,232-byte logit read per step is part of the accuracy harness.

Mini visits 24 physical layers 48 times. Small visits 48 layers once.
Both pick eight experts per visit. Small doubles both expert dimensions
(4,608 × 2,304 vs 2,304 × 1,152), quadrupling those matrix elements.
The execution paths also differ. Small's FP32 `ifn_small_exact_expert_linear`
took 140 ms and its BF16 linear kernel 126 ms in the short decode.
Mini's tensor-core MoE up and down kernels took 22 ms combined.
For the 96-token replay, Small spent 577 ms in the expert projection
kernel during prefill. Mini's two MoE kernels took 4.5 ms combined.
Individual kernels have different responsibilities and arithmetic.
These are elapsed contributions, not matched operator microbenchmarks.

Prioritize device-resident activations and constants around the route
decision, then a separately qualified grouped tensor-core prefill path.
Keep the FP32 control for teacher-forced comparisons. Repeat both
panels to distinguish changes in execution cost from cache effects.
Raw Nsight evidence on core-1 under `ifn-small-cuda-expert.w5A5zpgX`:
`vsmini.CMtuYi`, `miniprof.c6XVOf`, `fitsmall.3Izkrf`, `minifit.v6AccN`.

### Keep the attention projection on device through convolution

First experiment on the [CUDA roadmap](inkling2-small-optimization.md).
The Small driver accepts `--attention-post` with CUDA attention and
logit digests or an independent MTP reference. It fixes the callback
contract at lane creation. The original FP32 convolution reads the
output projection on the same stream and writes to dead input scratch.
The stage returns only the convolved vector. Branch zero advances with
attention, and the MLP branch still advances independently. In a pair
each row uses its own history and position. A temporal tile advances
one history in order. The CPU reference and Mini paths are unchanged.

Use both 24-layer stages with the preceding overlap configuration.
Take the first 16 IDs of the last turnover prompt and generate 16
tokens. For the pipeline use the first 16 IDs of the penultimate
prompt on lane two. Compare new processes with the same binaries,
first without the flag, then with it, then without it. Measure eight
repeats after one warm-up per arm. Every measured phase had zero
expert uploads. All 1,296 predictions across the six arms matched
the independent controls, including logit digests.

| Median tok/s [min, max] | Before | On device | After |
|---|---:|---:|---:|
| Singleton prefill | 47.86 [44.97, 49.37] | 51.93 [46.68, 51.99] | 50.11 [49.52, 50.20] |
| Singleton decode | 29.45 [27.57, 29.83] | 30.78 [27.82, 30.83] | 30.31 [30.15, 30.36] |
| Singleton including prefill | 18.93 [18.20, 19.22] | 20.12 [18.27, 20.14] | 19.63 [19.56, 19.67] |
| Pair aggregate prefill | 58.47 [58.23, 58.72] | 60.29 [60.05, 60.55] | 63.34 [58.38, 64.79] |
| Pair aggregate decode | 44.34 [44.19, 44.44] | 44.92 [44.81, 45.00] | 46.92 [44.41, 48.47] |
| Pair including prefill | 26.16 [26.05, 26.22] | 26.70 [26.64, 26.77] | 28.05 [26.61, 28.66] |

The paired bootstrap singleton decode ratio was 1.045 [0.961, 1.051]
and 1.015 [0.928, 1.019]. Pair decode ratios were 1.013 [1.011, 1.015]
and 0.957 [0.934, 0.979]. The second pair control won on every median.
Keep the flag experimental. Evidence `attpost.KH2p1u`.

Repeat the short singleton capture with the flag. All 21 generations
matched. Per decode step the trace now has 818 asynchronous copies
and 193 stream synchronizations, down from 914 and 241. The 929
kernel launches are unchanged. Prefill stream waits dropped from
1,969 to 1,201. This confirms removal of one round trip per visit
but leaves most host dependencies in place. Evidence `posttrace.Rsn4x3`.

Repeat the four-prompt frequency-cache MTP check with the new flag
in both processes. All 372 committed tokens and full logit digests
matched. Over eight warm requests the median was 20.55 tok/s greedy
and 16.81 tok/s MTP with 92 accepted proposals. Keep greedy as the
speed control. Evidence `postmtp.iMEbT7`.

### Retain immutable attention and convolution constants

The Small CUDA probe now accepts `--resident-constants` with
`--retain-dense` and either logit digests or independent MTP verification.
Each stage uploads its query and relative clip scales, relative bias,
key/value filters and two residual filters on first use. These occupy
136,704 bytes per layer (6.26 MiB for 48 layers, excluding allocator
overhead). The bank owns the allocations across cohorts. A live child
can finish after its parent exits, and a new cohort must use the same
residency mode. KV and convolution history remain sequence-local.

Repeat the preceding short singleton and pipeline comparison, with
`--attention-post` disabled throughout and only the middle arm retaining
constants. Use 12 measured repeats after one warm-up per arm. All
1,872 predictions matched independent tokens and logit digests. Both
measured phases had zero expert uploads. Evidence `constants.7dGX9y`.

| Median tok/s [min, max] | Before | Resident | After |
|---|---:|---:|---:|
| Singleton prefill | 50.22 [45.16, 50.28] | 51.09 [50.80, 51.14] | 50.22 [49.95, 50.30] |
| Singleton decode | 30.32 [29.01, 30.35] | 30.79 [30.70, 30.81] | 30.32 [30.22, 30.35] |
| Singleton including prefill | 19.67 [18.36, 19.69] | 19.99 [19.91, 20.01] | 19.67 [19.62, 19.69] |
| Pair aggregate prefill | 64.00 [57.83, 64.91] | 59.53 [59.31, 59.78] | 58.46 [58.30, 58.57] |
| Pair aggregate decode | 47.81 [43.85, 48.75] | 45.10 [44.64, 45.18] | 44.19 [43.66, 44.46] |
| Pair including prefill | 28.41 [25.89, 28.87] | 26.61 [26.44, 26.68] | 26.10 [25.90, 26.20] |

Paired bootstrap ratios for singleton prefill were 1.017 [1.016, 1.020]
and 1.017 [1.016, 1.020]. Decode ratios were 1.016 [1.015, 1.017]
and 1.015 [1.015, 1.017]. Pair decode fell between controls at
0.943 [0.934, 1.009] and 1.021 [1.017, 1.031].

Nsight confirmed 578 asynchronous copies per decode step, down from
914. This removes exactly seven uploads per layer. Stream waits stayed
at 241 and kernel launches at 929 per step. Prefill dropped from
7,154 to 4,418 asynchronous copies. All 21 traced and surrounding
generations matched. Evidence `consttrace.TY7gdq`.

The unrestricted pair controls differed by 8% in median decode rate.
Repeat only the paired comparison, launching each test process under
`taskset -c 16-23`. On this machine those are eight physical cores sharing
L3 cache 2. This changes neither system policy nor the serving defaults.
The following 12 warm pairs per arm again had zero expert uploads.
All 1,248 predictions matched the independent two-request control,
including logit digests. Evidence `pinconst.5yeO0d`.

| CPU placement fixed | Before | Resident | After |
|---|---:|---:|---:|
| Pair prefill tok/s | 63.26 [61.22, 63.50] | 64.46 [60.09, 64.75] | 63.48 [59.64, 63.64] |
| Pair decode tok/s | 46.96 [46.47, 47.28] | 47.96 [47.61, 48.08] | 47.12 [46.94, 47.29] |
| Pair including prefill tok/s | 27.95 [27.60, 28.11] | 28.49 [27.65, 28.60] | 28.04 [27.26, 28.12] |
| Median first token ms | 503 | 494 | 503 |
| Pooled p95 interval ms | 54.5 | 53.2 | 54.3 |

Pair decode ratios with fixed placement were 1.021 [1.016, 1.025]
and 1.018 [1.014, 1.020]. This supports a small improvement under
controlled placement. The result does not isolate the original source
of noise. Keep the option experimental until turnover and longer
contexts also pass.

With both `--resident-constants` and `--attention-post` enabled, the
independent MTP control matched all 372 committed tokens and full
logit digests. The eight warm requests accepted 92 proposals with
median greedy / MTP decode 20.96 / 16.71 tok/s. Evidence
`constantsmtp.Igic6L`.

### Keep prompt expert outputs on device through convolution (core-1, 2026-12-14)

`--prompt-post` changes the Small qualification driver only. For each
committed grouped prompt window, run the existing MLP convolution on the
projection stream immediately after the ordered expert reduction. Reuse
the dead per-pick output for the convolved rows, then copy the window
back once for the host residual. The sequence owns history and the
projection owner drains the stream before the stage can change hands.
A failed window invalidates the lane. Scalar tails, decode and MTP
verification retain their original execution paths.

Repeat the resident-constants panel with `taskset -c 16-23` on all arms.
Hold `--resident-constants` on and `--attention-post` off. Toggle only
`--prompt-post`. Use the same 16 input IDs per request, 16 predictions,
74/80 GiB expert budgets, 352 GiB RAM and 61,432 MiB pinned. All 1,872
predictions across the six arms matched the independent controls,
including full logit digests. Exclude the first request or pair per
process. All 12 warm repetitions per arm had zero expert uploads.
Rates are median [min, max] tok/s. Paired rates use aggregate tokens
over wall time. Decode excludes the first prediction per request.

| Metric | Before | Prompt post | After |
|---|---:|---:|---:|
| Solo prefill | 49.79 [45.94, 49.87] | 50.98 [50.71, 51.02] | 49.72 [49.53, 49.84] |
| Solo decode | 30.16 [29.84, 30.22] | 30.24 [30.21, 30.25] | 30.17 [30.06, 30.22] |
| Solo including prefill | 19.54 [18.80, 19.58] | 19.75 [19.72, 19.76] | 19.53 [19.48, 19.57] |
| Pair prefill | 64.42 [59.23, 64.52] | 65.81 [63.72, 65.99] | 64.35 [61.25, 64.65] |
| Pair decode | 47.87 [47.25, 48.11] | 47.87 [47.63, 48.10] | 47.96 [47.39, 48.32] |
| Pair including prefill | 28.48 [27.23, 28.56] | 28.76 [28.33, 28.86] | 28.53 [27.85, 28.60] |
| Solo median first token ms | 321.4 | 313.9 | 321.8 |
| Pair median time to both first tokens ms | 496.7 | 486.2 | 497.3 |
| Solo p95 interval ms | 33.6 | 33.5 | 33.6 |
| Pair pooled p95 interval ms | 53.3 | 53.2 | 53.1 |

Prefill ratios against the two controls with paired bootstrap 95%
intervals were 1.0240 [1.0231, 1.0245] and 1.0253 [1.0240, 1.0266]
solo, 1.0216 [1.0205, 1.0241] and 1.0228 [1.0203, 1.0255] paired.
The whole request improved by roughly 1%. These short repeated
prompts isolate execution overhead. Cold traffic and longer requests
need separate measurement. Evidence `mlppost.37xLrr`.

The first request with empty application caches uploaded 66.94 GiB
of experts solo and 122.11 GiB per pair in every arm. First prefill
rates in run order were 0.97 / 1.11 / 1.10 tok/s solo and
1.27 / 1.27 / 1.27 paired. These single observations include on-demand
loading and say nothing about OS page cache residency. No cold speedup
claim. There is no prefix reuse in the warm measurement.

Nsight trace `mlptrace.ar3Ee7` reproduced the expected reduction relative
to the resident-constants trace. Each of the 15 grouped rows across
48 layers saves two asynchronous copies and one stream synchronization.
Both measured prefills had 2,978 copies and 1,249 waits, down from
4,418 and 1,969. Kernel launches stayed at 7,807. Decode still had
578 copies and 241 waits per step. All 21 profiler-driver requests
matched tokens and logit digests. The last traced prefill spent 111.5 ms
in expert projections and 45.8 ms in dense BF16 linear out of 175.5 ms
of kernel time. Use unprofiled runs above for wall-clock comparisons.

For the four-prompt rotation (79, 86, 97, 88 tokens), enable
`--prompt-post` alongside `--resident-constants --attention-post` in
the frequency-cache MTP check with 64-row windows. All 12 greedy
requests matched the historical tokens and full logit digests. The
separate MTP run reproduced all 372 committed tokens and logit digests.
Across the last eight requests, greedy prefill was 29.11 [23.09, 32.15]
tok/s with 49.62 [42.83, 70.07] GiB of expert uploads per full request.
Greedy decode reached 21.01 [18.81, 22.71] tok/s and MTP reached
17.05 [13.48, 18.11] with 92 accepted proposals. This checks history
across prompt chunks, misses and speculative tails. It does not isolate
a throughput change on the rotating workload. Evidence `mlpmtp.K0gSUF`.

### Pack independent expert channels into two-warp blocks (core-1, 2026-12-14)

The resident expert path originally scheduled one warp per block and
one output channel per warp. On the RTX PRO 6000 Max-Q, the CUDA
occupancy API reported a limit of 24 resident warps per SM. A block
of two warps gives a limit of 48 for scalar, single and paired picks,
40 for four picks. These are resource ceilings, not achieved occupancy.
At the previous ~140 ms of expert work in 15 traced decode steps,
even a 20% reduction saves only about 1.9 ms per token. The roughly
7.3 GiB of packed expert data per token alone takes about 4.4 ms at
1,792 GB/s without cache reuse.

Screened one, two, four and eight warps per block with device events.
Eight selected experts for decode, 32 tiles for prompt projection,
one/two/four picks per tile. Six warm launches then 12 interleaved
samples of ten launches per configuration, rotating the starting
configuration. Outputs compared byte for byte with the one-warp case.
The synthetic data exercises launch cost and projection geometry,
without a host refill or an end-to-end accuracy claim. For example,
the median single-pick NVFP4 prompt down projection took 314 / 236 /
243 / 242 microseconds respectively. The four-pick FP8 up projection
slowed from 1,094 to 1,126 microseconds at two warps. Use the same
two-warp layout across formats to test the net effect on real requests.

Map threadIdx.y to consecutive output channels. Each channel still
has all 32 x lanes and the original FP32 accumulation order. Retain the
single-warp direct projection as the CUDA regression oracle. Only the
Small qualification driver changes. No change to Mini, CPU math, host
cache policy or workspace size.

Repeat the previous 16 / 16 panel pinned to cores 16–23. Keep both
`--prompt-post` and `--resident-constants` enabled throughout. Switch
only the CUDA library between the one-warp control at b7b8d39 and the
two-warp candidate. Both use the same host library. Each arm ran once
with empty application caches, then 12 times with all requested experts
resident. All 1,872 predictions and full logit digests matched the
independent controls. Evidence `twowarp.Te9Q5v`, with synthetic screening
under `profile-src/warp-1797262335864`.

| Warm metric | Before | Two warps | After |
|---|---:|---:|---:|
| Solo prefill tok/s | 50.91 [50.71, 50.97] | 55.47 [55.25, 55.54] | 50.89 [50.67, 50.97] |
| Solo decode tok/s | 30.21 [30.09, 30.24] | 32.38 [32.35, 32.39] | 30.21 [30.17, 30.26] |
| Solo including prefill tok/s | 19.74 [19.67, 19.74] | 21.28 [21.24, 21.29] | 19.74 [19.69, 19.75] |
| Pair prefill tok/s | 65.69 [63.87, 65.88] | 71.88 [65.34, 72.10] | 65.83 [60.60, 66.03] |
| Pair decode tok/s | 47.82 [47.44, 48.05] | 50.99 [49.84, 51.19] | 47.88 [47.28, 48.12] |
| Pair including prefill tok/s | 28.70 [28.43, 28.81] | 30.96 [29.31, 31.05] | 28.74 [27.52, 28.88] |
| Solo median first token ms | 314.3 | 288.5 | 314.4 |
| Pair median time to both first tokens ms | 487.1 | 445.2 | 486.1 |
| Solo p95 interval ms | 33.5 | 31.3 | 33.4 |
| Pair pooled p95 interval ms | 53.3 | 49.9 | 53.1 |

Rates are median [min, max]. Paired bootstrap 95% intervals for the
ratio of medians against each neighbor follow. The unit of resampling
is an entire request or pair at the same repetition index.

| Rate | Versus before | Versus after |
|---|---:|---:|
| Solo prefill | 1.0895 [1.0884, 1.0905] | 1.0899 [1.0886, 1.0907] |
| Solo decode | 1.0716 [1.0711, 1.0732] | 1.0719 [1.0708, 1.0722] |
| Pair prefill | 1.0942 [1.0921, 1.0982] | 1.0919 [1.0886, 1.0954] |
| Pair decode | 1.0662 [1.0613, 1.0696] | 1.0650 [1.0624, 1.0683] |

Cold first-request prefill in run order was 0.90 / 1.10 / 1.10 tok/s
solo and 1.26 / 1.26 / 1.29 paired. The same 66.94 / 122.11 GiB per
request / pair had to reach the GPUs in each arm. The launch change
does not address loading or cache replacement.

Nsight `warptrace.GgVNr6` versus `mlptrace.ar3Ee7` shows where the
time went. Across the two traced warm requests, expert projection
kernel time fell from 111.46–111.49 to 83.28–83.35 ms per prefill and
from 139.75–139.77 to 103.24–103.27 ms per 15 decode steps. Dense
BF16 stayed around 45.8 ms and 125.5 ms respectively. The same copies,
synchronizations and launch counts remain. All 21 profiler requests
matched tokens and logit digests. A separate synthetic loop-unrolling
sweep gave mixed results across formats and tile sizes. Keep compiler
defaults for now.

With expert turnover, repeat the preceding four-prompt MTP qualification.
All 12 greedy requests matched the original control. MTP committed the
same 372 tokens and full logit digests, including 92 accepted proposals
in the last eight requests. Those eight had median [min, max] greedy
prefill 30.06 [23.42, 32.68] tok/s, greedy decode 21.57 [19.47, 23.79]
and MTP decode 17.90 [13.99, 18.84]. Median greedy uploads were 49.62 GiB
per request. Keep greedy as the faster option here. These are consistency
checks, without paired speedup estimates. Evidence `warpmtp.N5itnq`.

Run `test/inkling2_small_cuda_route.py LIB --overlap --reuse N` for
N = 1, 2 and 4 against both libraries. All six passed. The fixture
alternates adjacent down-projection channels and compares the direct
projection with resident selection, then exercises split windows and
slot retirement for NVFP4 layer 0 and MXFP8 layer 40.
CUDA Compute Sanitizer memcheck reported zero errors for the candidate
with overlap and reuse 4. The full model ran outside the sanitizer.

### Eight-row attention projections for committed prompts (core-1, 2026-12-14)

The BF16 dispatcher already handles up to eight inputs with the same
per-row FP32 arithmetic. Project eight consecutive prompt rows together,
then consume them causally. Keep the 128-row prompt MoE window independent
of the projection tile. The speculative verifier still admits at most
four rows, so three rejected inputs plus three convolution lags fit the
existing six-slot history. Pair decode still advances exactly one row
per lane. No changes to the common kernels, Mini or the CPU backend.

Each stage allocates 472,320 more bytes of CUDA scratch per lane. The
host attention input workspace grows by 221,184 bytes per active
multi-row lane. The previous traced 16-token prefill spent 45.86 ms in
dense BF16 kernels. Only 15 rows are tiled, since the last token runs
as an ordinary prediction. Four tiles become two. Even halving all dense
time would save only 22.93 ms at that prompt length. The change also
removes per-tile host calls, copies and waits.

The host scheduler test checks the actual tile sequence, scalar tails,
intermediate draft taps and failed windows. The CUDA fixture compares
widths 1–8 against sequential attention, checks the previous-row
convolution across tile boundaries and rejects a ninth row with enough
remaining sequence capacity. Both passed.

Use the preceding 16 / 16 panel with the four-row host and CUDA libraries
from 994de90 on either side of the eight-row build. Retain the two-warp
expert layout, CPU affinity, flags, and memory budgets throughout.
All 1,872 predictions and full logit digests matched their independent
controls. Evidence `tile8.dyPtWM`. Each arm had 12 warm repetitions
with zero expert uploads. Rates are median [min, max], aggregated over
wall time for paired requests, excluding the first token for decode.

| Warm metric | Four before | Eight | Four after |
|---|---:|---:|---:|
| Solo prefill tok/s | 55.49 [50.86, 55.66] | 58.38 [58.14, 58.46] | 55.43 [55.22, 55.49] |
| Solo decode tok/s | 32.34 [32.09, 32.40] | 32.36 [32.31, 32.40] | 32.34 [32.28, 32.36] |
| Solo including prefill tok/s | 21.27 [20.46, 21.32] | 21.69 [21.65, 21.71] | 21.26 [21.22, 21.28] |
| Pair prefill tok/s | 71.58 [66.60, 71.96] | 75.47 [71.61, 75.98] | 71.90 [66.42, 72.15] |
| Pair decode tok/s | 50.89 [50.60, 51.10] | 50.99 [50.22, 51.21] | 50.98 [50.81, 51.28] |
| Pair including prefill tok/s | 30.88 [29.81, 31.00] | 31.62 [30.83, 31.75] | 30.98 [29.87, 31.05] |
| Solo median first token ms | 288.3 | 274.1 | 288.6 |
| Pair median time to both first tokens ms | 447.1 | 424.0 | 445.1 |
| Solo p95 interval ms | 31.3 | 31.3 | 31.3 |
| Pair pooled p95 interval ms | 49.9 | 49.9 | 49.7 |

Paired bootstrap prefill ratios with 95% intervals against the two
controls were 1.0520 [1.0506, 1.0538] and 1.0531 [1.0520, 1.0544]
solo, 1.0544 [1.0445, 1.0592] and 1.0497 [1.0398, 1.0551] paired.
Decode is effectively unchanged. The excluded cold prefills with
empty application caches ran at 0.88 / 1.11 / 1.11 tok/s solo and
1.26 / 1.26 / 1.36 paired, with the same 66.94 / 122.11 GiB per full
request / pair in all arms. No cold performance conclusion.

Nsight `tiletrace.4dBvLk` versus `warptrace.GgVNr6` measured dense BF16
time of 34.19–34.20 versus 45.86 ms per prefill. Total kernel launches
fell from 7,807 to 7,103, asynchronous copies from 2,978 to 2,594, and
stream synchronizations from 1,249 to 1,153. All 21 profiler requests
matched tokens and logit digests. Dense decode time stayed near 125.5 ms
across the 15 measured decode steps.

The separate MTP check on 79 / 86 / 97 / 88 input tokens matched the
greedy tokens and logit digests at all 372 predictions. In the last eight
requests, greedy prefill was 30.51 [24.45, 33.83] tok/s, greedy decode
21.92 [19.49, 23.88] and MTP decode 17.86 [13.60, 18.87] with 92 accepted
proposals. GPU 1 had two extra expert misses (+34.17 MiB) in the seventh
greedy prefill relative to the preceding four-row rotation. These runs
check equivalence under turnover. They do not measure an isolated speedup.
Evidence `tilemtp.xIlC0o`. Compute Sanitizer memcheck reported zero
errors on the CUDA sequence fixture, run separately from the model.

For the longer correctness check `tilelong.jQLYKe`, use the pinned
tokenizer without special tokens. Take the beginning of the candidate
`test/inkling2_small_text.c` and append two newlines, “Explain how these
data types organize model state and write an example in C.” and a
newline, reserving room for this separately encoded suffix in 512 tokens.
Repeat with `test/inkling2_small_pipeline.py` and “Summarize how these
pipeline functions work and list the important checks in order.” for
1,024 tokens. Each process runs code first with empty application caches
then the second prompt with retained caches. Enable the frequency cache
and use the same 64-row MoE windows as in the short panel. All 16
predictions per prompt and full logit digests matched across builds,
including scalar continuation beyond position 1,024. This does not
exercise chunked prefill past the local KV window.

| Prompt | Four-row TTFT | Eight-row TTFT | Expert uploads during prefill | Four / eight staging time |
|---|---:|---:|---:|---:|
| 512 code | 97.09 s | 102.70 s | 286.41 GiB | 86.71 / 91.92 s |
| 1,024 pipeline | 58.13 s | 56.93 s | 430.87 GiB | 35.69 / 36.12 s |

One observation each. The 512-token candidate was slower and the
1,024-token candidate faster. No long-prompt speedup is established.
Upload byte counts matched exactly. Staging includes the nested copy
timer and may overlap early projection. In the 512-token candidate,
only 16.01 s of staging was in that copy timer. Measure storage reads,
RAM admission and eviction separately before attributing the remainder
to a specific bottleneck.

## Small expert staging and demand paging on core-1

For a single request, `generation.json` separates RAM traffic through
the first prediction from subsequent decode. Snapshot only between
completed operations. The owner measures grouped prompt loading,
device eviction and copy calls inside staging. Pinned copy time is
a subset of copy time. Loader time includes waiting for the bank
reader and may include preparing the next read. Each window can
also submit a read before the first lookup. The bank measures
allocation, read calls and owner wait separately. These times overlap.
Linux process storage reads include other files, page faults and
read-ahead. They measure a different quantity from expert bytes
returned by `preadv`.

In the first 512-token control the bank spent 36.48 s setting up
pageable buffers, 40.88 s in reads and 13.29 s allocating pinned
storage. Device eviction accounted for only 0.49 s. Try replacing
eager zero-filled byte arrays with a single private anonymous mapping
per pageable expert. `--lazy-pages` lets the reader fault in the
destination while filling weights and scales. The views retain the
mapping for the lifetime of the entry. Pinned sources, amax values,
admission order, byte budgets and the CUDA execution path stay
unchanged. This still reads the checkpoint into a RAM cache.

Replay the two input ID arrays from `tilelong.jQLYKe` in order with
the eight-row build, pinned to CPUs 16–23. Use the same 74/80 GiB
device expert budgets, 352 GiB bank, 61,432 MiB pinned, 64-row windows,
four-way prompt reuse, frequency cache, read-ahead and 16 output
tokens per request. Each arm starts a fresh process. Only the middle
arm enables `--lazy-pages`. Evidence `stageio.T63JBF` (before) and
`lazy.kV1xJv` (candidate and after).

| Prompt | Arm | TTFT s | Staging s | GPU copy calls s | Pageable allocation s | Read calls s | Owner wait s | Process storage GiB | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | Before | 103.63 | 93.75 | 16.23 | 36.48 | 40.88 | 38.88 | 147.34 | 8.71 |
| 512 | Lazy | 93.04 | 80.29 | 14.61 | 0.13 | 64.53 | 48.45 | 156.14 | 8.91 |
| 512 | After | 104.59 | 94.41 | 17.18 | 36.66 | 41.57 | 38.39 | 136.13 | 8.04 |
| 1,024 | Before | 57.34 | 36.25 | 21.55 | 11.84 | 8.45 | 2.90 | 16.56 | 4.95 |
| 1,024 | Lazy | 49.50 | 29.07 | 19.66 | 0.39 | 16.21 | 5.52 | 21.06 | 5.81 |
| 1,024 | After | 58.06 | 37.17 | 21.01 | 11.18 | 12.31 | 5.40 | 43.55 | 4.90 |

Timing and traffic columns through first token except for decode, which
counts the next 15 tokens. The first request had 12,315 expert RAM
misses and read 231.16 GiB. The second had 2,653 and read 51.40 GiB.
Uploads were 286.41 and 430.87 GiB respectively. All per-device
traffic byte counters matched across arms for prefill and decode.
Peak expert payload was 73.98/78.67 GiB on device and 287.02 GiB
in RAM including 59.98 GiB pinned. No host eviction occurred.
Whole-card samples peaked at 85,538/90,866 MiB across the bracket,
including one unexplained 90,866 MiB sample on the second control.
All 32 predictions and full logit digests matched in each arm.

Keep this experimental. The candidate reached the first token sooner
on both prompts, but one observation per cell with different process
storage traffic cannot establish a warm throughput improvement.
Demand paging moved considerable cost into the read calls. Next try
bounded parallel reads into already budgeted destinations, measuring
owner wait separately from aggregate reader time. Target the first
prompt first. On the second prompt, copy calls already took nearly
20 s against only 5.52 s of owner wait.

For the independent MTP check repeat the four-prompt `tilemtp.xIlC0o`
setup with `--lazy-pages` and CPUs 16–23 in each process. Greedy
matched the earlier control and MTP matched greedy across 12 requests,
372 committed tokens and all full logit digests. The eight warm
requests accepted 92 proposals with median greedy / MTP decode
21.47 / 14.69 tok/s. Keep greedy as the performance baseline for
this workload. Evidence `lazymtp.7moViP`.

## Bounded parallel prompt reads on core-1

`--prompt-reads --prompt-read-depth 4` allows four concurrent expert
reads per eligible stage. Choices are 1 (default), 2, 4 and 8. The
bank must still fit all stage experts. Smaller budgets keep the
serial LRU. A stage reserves capacity for every pending payload before
submission, including those waiting for publication. The owner chooses
the same pinned destinations in first-use order, publishes in that
order and joins outstanding writes before releasing failed reservations.
A lock protects file registration and accounting. Disjoint positional
reads run outside the lock. The option affects grouped prefill only.

Repeat the preceding long-prompt experiment with lazy pages in all
arms and vary depth 1 / 4 / 1. Evidence `depth.HP5dqI`. Only the
successful path ran on device here. An interruption cleanup change
followed this replay and preceded the paired panel.

| Prompt | Depth | TTFT s | Owner wait s | Total reader s | GPU copy calls s | Process storage GiB | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 88.39 | 45.83 | 62.13 | 14.94 | 158.03 | 8.55 |
| 512 | 4 | 52.95 | 6.67 | 99.13 | 19.60 | 182.65 | 6.89 |
| 512 | 1 | 89.90 | 49.21 | 65.63 | 15.11 | 203.43 | 8.69 |
| 1,024 | 1 | 47.81 | 4.81 | 15.08 | 20.08 | 7.13 | 5.48 |
| 1,024 | 4 | 48.18 | 1.81 | 25.33 | 22.76 | 34.69 | 4.47 |
| 1,024 | 1 | 49.95 | 6.14 | 17.54 | 20.84 | 46.90 | 5.34 |

Reader seconds sum concurrent read intervals. The cold control could
save at most 45.83 s by removing waits alone with other costs fixed.
Four readers removed 39.17 s of wait but increased copy time. On the
second prompt the smaller wait reduction barely covered the extra copy
cost. All per-device traffic byte counters, all 32 predictions and
full logit digests matched. Peak host expert payload remained 287.02 GiB
with no evictions. Decode slowed in the middle arm. On the first
prompt synchronous decode read time rose from 0.66 to 1.05 s for the
same 118 RAM misses. No prompt reads were outstanding during decode.
Each cell is one observation. Unrelated CPU workloads were active,
the last arm waited for host memory and OS storage traffic varied.
Use this bracket for diagnosis only.

For the paired check `depthpair.wcTXew`, keep the same settings, take
the 14 turnover prompts in `promptreads.CJTFd7` order, generate 16
tokens each and compare to their earlier 16-token prefixes. Run
independent depth-four generation first. Replay as seven successive
`--pipeline overlap` pairs per arm. All 672 paired predictions and
full logit digests matched the independent runs. Prefill and decode
expert counters matched across arms, including bytes read and uploaded.
Peak bank payloads were 142.64 and 172.10 GiB with no RAM eviction.

The first pair read 165 GiB during prefill and both first tokens
arrived by 52.06 / 27.72 / 62.69 s. The remaining six pairs still
read 5.9–48.9 GiB each during prefill. Rates below use their median
and range, in aggregate tok/s. Decode excludes both first tokens.

| Phase | Depth 1 before | Depth 4 | Depth 1 after |
|---|---:|---:|---:|
| Prefill | 20.79 (9.88–27.13) | 23.22 (14.60–29.61) | 19.90 (8.06–27.07) |
| Decode | 12.38 (6.17–21.18) | 12.60 (7.15–21.30) | 11.40 (6.27–20.61) |
| End-to-end | 3.13 (1.66–4.58) | 3.50 (2.30–4.94) | 3.01 (1.43–4.46) |

Median lane decode rates were 6.32/6.14, 6.44/6.25 and 5.81/5.69.
Pooled p95 token intervals were 386 / 330 / 376 ms. Median paired
prefill ratios against each control were 1.142 [1.047, 1.467] and
1.198 [1.059, 1.675]. Decode ratios were 1.007 [0.990, 1.096] and
1.070 [1.024, 1.132]. End-to-end ratios were 1.117 [1.032, 1.356]
and 1.176 [1.051, 1.516]. Intervals resample the six matched pairs
10,000 times (95%, seed 79). They do not capture process-level
variation, background load or filesystem cache state. Keep depth
one as the default until independent repeats resolve solo decode.

MTP evidence `depthmtp.auZj7s` repeats `lazymtp.7moViP` at depth
four. Both independent greedy and speculative runs matched all 372
tokens and full logit digests. The eight warm requests accepted 92
proposals. Median decode was 21.43 tok/s greedy and 17.58 tok/s MTP.
This checks compatibility and still favors greedy for this workload.

## Separating prefill sweep width from cache frequency on core-1

Grouping more committed prompt rows gives each layer more chances to
reuse an uploaded expert. With one credit per sweep, a frequent expert
and a one-off visit can receive identical scores. Keep the complete
selection protected until projection, but credit the first visit per
expert in each consecutive group of 64 rows. A subsequent visit in
the same sweep touches a held slot. The RAM reader still submits at
most one read per distinct new expert. Ordered reduction, the scalar
anchor, temporal verification and per-lane history are unchanged.

Use the standalone AVX2 host and CUDA builds above. Add
`-DIFN_SMALL_WIDE_PROMPT` to **both** compile commands to qualify
256, 512 or 1,024 rows. Rebuild both libraries before running the
driver. The default 128-row prompt allocation remains available
without the define. The wide build reserves up to 379.6 MiB of
prompt scratch per active GPU executor instead of 47.4 MiB, even
when running its narrow control. Two host frame banks occupy 324 MiB
per lane at width 1,024. Choose width and scoring independently with
`--prefill-width 1024 --frequency-rows 64`. The latter implies
`--frequency-cache`. Omit it and pass `--frequency-cache` to restore
one credit per sweep. Groups restart at each sweep. The prompt limit
remains 1,024 input tokens, including the last token predicted
through the scalar path. The eight-row attention tile is independent.

Repeat the preceding depth-four, lazy-page configuration on the
saved code and pipeline inputs, in order, from empty application
caches. Use 16 outputs, full logit digests and no prefix reuse.
The following exploratory observations use one request per cell.
Upload counts in GiB for each input include its first prediction.
Decode counts include the following 15 steps.

| Evidence | Sweep | Credit rows | 512 prefill / decode | 1,024 prefill / decode |
|---|---:|---:|---:|---:|
| widefreq.xkbuNs | 64 | sweep | 286.41 / 7.71 | 430.87 / 23.73 |
| widefreq.xkbuNs | 128 | sweep | 279.35 / 7.74 | 401.73 / 25.70 |
| sweep.QZaILy | 64 | sweep | 286.46 / 7.76 | 431.62 / 23.76 |
| sweep.QZaILy | 256 | sweep | 375.32 / 9.86 | 445.69 / 21.70 |
| sweep.QZaILy | 512 | sweep | 233.40 / 18.92 | 367.92 / 21.23 |
| credit.PVAwml | 256 | 64 | 278.58 / 8.08 | 320.53 / 24.01 |
| credit.PVAwml | 512 | 64 | 233.27 / 8.27 | 247.86 / 24.68 |

The first build used the standard cap. The next two probes used
an intermediate 512-row compile cap. Scratch space affects the
free-memory reserve, so compare controls within the same build.
Both bracketed sweeps reproduced their initial 64-row upload counts.
All runs matched the prior token sequences and logit digests.

### Full sweep versus narrow controls

With the final wide build use 64 / 1,024 / 64 rows, always scoring
at 64. Evidence `fullwindow.UcyPj7`. All 96 predictions and full
digests matched the preceding reference. Both requests together
required 1,152 / 96 / 1,152 grouped expert calls. Four-row tiles
covered 64% / 93% / 64% of picks. RAM expert payload peaked at
287.02 GiB with no evictions.

| Input | TTFT s | Prefill uploads GiB | Copy calls s | Decode uploads GiB |
|---|---:|---:|---:|---:|
| 512 | 51.51 / 48.98 / 51.27 | 286.66 / 233.30 / 286.66 | 18.91 / 17.18 / 18.90 | 7.76 / 8.27 / 7.76 |
| 1,024 | 44.46 / 32.48 / 44.93 | 432.56 / 173.46 / 432.56 | 20.37 / 9.71 / 20.37 | 23.87 / 24.42 / 23.87 |

The first prompt must load previously unseen experts. The second
starts with a populated bank and benefits more from grouping.
On this second request, eliminating the **remaining** measured copy
interval alone at fixed other costs would lower TTFT to about 22.8 s.
This is a time budget, since early projection can overlap those calls.

### Warm wide-window qualification

Compute Sanitizer memcheck completed with zero errors on the synthetic
CUDA route test with `--overlap --reuse 4 --rows 1024`.

Evidence `warmwide.VZSqeg`. Repeat the full sweep bracket with
`--repeat 8` per process. Alternate the same 512 and 1,024 token
inputs, discard the first rotation for timing and retain three more.
All 384 predictions and full logit digests matched the independent
prior narrow runs. All 18 timed requests had zero expert RAM misses
in both phases. Whole-card peak samples were 85,870 and 90,860 MiB.
The table reports per-request medians [minimum, maximum] unless
marked as totals or percentiles. Prefill counts the full prompt
through the first prediction. Decode counts 15 subsequent steps.

| Warm singleton | 64 before | 1,024 | 64 after |
|---|---:|---:|---:|
| Prefill tok/s | 29.31 [27.10, 31.26] | 38.96 [37.92, 40.46] | 29.31 [27.09, 31.26] |
| TTFT s, 512 | 16.46 | 12.86 | 16.42 |
| TTFT s, 1,024 | 37.34 | 26.79 | 37.36 |
| Decode tok/s | 13.27 [9.70, 16.80] | 13.21 [9.65, 16.74] | 13.29 [9.67, 16.78] |
| Pooled p95 token interval ms | 120.32 | 120.53 | 120.20 |
| End-to-end output tok/s | 0.666 [0.407, 0.926] | 0.860 [0.560, 1.179] | 0.666 [0.407, 0.926] |
| Total prefill uploads GiB | 1,718.00 | 777.06 | 1,718.00 |
| Total decode uploads GiB | 58.52 | 60.71 | 58.52 |

Median paired prefill ratios were 1.344 [1.325, 1.355] and 1.345
[1.324, 1.355]. Decode ratios were 0.994 [0.990, 1.000] and 0.997
[0.990, 1.000]. End-to-end ratios were 1.323 [1.306, 1.331] and
1.324 [1.305, 1.333]. Bootstrap matched request ratios within each
prompt length, three samples each with replacement, 10,000 resamples,
95% intervals, Python seed 86. This measures timing variation within
two repeated prompts. Decode traffic increased 3.7% while observed
decode rate stayed within 1% of both controls.

Keep wide sweeps opt-in. Test independent lanes and queued latency
before selecting a multi-user policy. The larger scratch allocation
and longer uninterrupted per-stage work can affect other requests.
This experiment covers greedy generation. The MTP qualification
driver still restricts total positions to 128.

## Resident expert efficiency relative to Mini

Reanalysis of the original Mini `minifit.v6AccN` and eight-row
Small `tiletrace.4dBvLk` Nsight Systems exports on core-1. These
are existing 16-in / 16-out captures, separate from the wide sweep
experiments. Both used the same raw prompt IDs, no speculation,
no prefix reuse and greedy generation. Mini used one GPU with
NVFP4, BF16 KV and graphs. Small used two sequential GPU stages,
FP32 KV and the exact FP32 expert path. All six final Small runs
reported zero expert uploads. The table uses the last complete
range per phase. Small's two traced decode ranges measured 105.06
and 105.12 ms of expert kernels.

Count 48 visits × 8 selected experts × 3 matrices × hidden ×
intermediate per token. Mini uses 2,304 × 1,152, Small 4,608 ×
2,304. This gives exactly 4× the logical weight elements. The
Mini trace only launched format 0 (NVFP4). Count 9/16 byte per
NVFP4 weight with scale, and 33/32 per MXFP8 weight with scale.
Small has 40 NVFP4 and 8 MXFP8 visits. Excluding per-expert scalar
factors gives 1.720 and 7.835 decimal GB per token, a ratio of
4.556. This is logical work. It excludes activation traffic and
does not measure DRAM bytes. Prefill reuses weights across rows.

| Resident expert kernels | Mini | Small | Time ratio | Small logical work/s relative to Mini |
|---|---:|---:|---:|---:|
| Prefill through first prediction, 16 inputs | 8.486 ms | 83.691 ms | 9.86× | 41% |
| Decode, 15 subsequent steps | 19.528 ms | 105.119 ms | 5.38× | 74% |

Decode effective logical packed throughput is 1,321 vs 1,118 GB/s
(85%). The byte-scaled Mini comparison suggests 5.93 ms per token
against Small's measured 7.01 ms. Matching that would save about
1.08 ms per decode step with everything else fixed. Small's BF16
linear kernels alone took 125.55 ms across the 15 steps, or 8.37 ms
per step. Expert parity alone cannot close the end-to-end gap.
For prefill prioritize grouping efficiency and compute per selected
row. The byte ratio cannot predict physical traffic with distinct
routing, reuse and tile shapes.

To reproduce, join each export's `CUPTI_ACTIVITY_KIND_KERNEL.shortName`
to `StringIds.id` and select kernels wholly inside the final
`NVTX_EVENTS.text` ranges `ifn_prefill` and `ifn_decode`. Sort by
start and sum the union of intervals in each range. Mini includes
`ifn_cuda_moe_up_tc_kernel` and `ifn_cuda_moe_down_tc_kernel`, which
fuse activation and weighted reduction. Their decode durations sum
to 21.81 ms before removing overlap. Small includes
`ifn_small_exact_expert_linear`, `ifn_small_expert_activation` and
`ifn_small_accumulate_selected`. Exclude router selection, cache
management and host gaps on both sides. Check 720 up/down pairs
per decode range and inspect `demangledName` for quantization.
The same-format Small NVFP4 projections alone averaged 129 µs
per visit on GPU 0 and 128.5 µs on GPU 1. Mini's fused expert
range averaged 27.1 µs per visit. These are service-path traces
with different arithmetic, routing and launches. Confirm any proposed
kernel change with resident CUDA events at matched shapes, formats
and route multiplicities before changing the numerical profile.

### Matched resident experts

On 2026-12-14, core-1 RTX PRO 6000 GPU 0, CUDA 13.5, unlocked clocks,
evidence `bench.JhBB8m`, kernel sources at `ce4e232`. One GPU stream
times the real Mini fused tensor-core kernels and the Small FP32
projection, activation and reduction kernels. All 64 synthetic experts
are already resident. Routing, packing, uploads and verification are
outside the CUDA events. Each row selects eight experts. At eight rows,
sharing in groups of 1, 2, 4 or 8 gives 64, 32, 16 or 8 distinct experts.
Small reuses weights across up to four rows per tile.

Small doubles both widths from 2304/1152 to 4608/2304. For the same
format and routes this quadruples logical projection work and packed
matrix bytes including block scales, excluding per-expert scalars.
Efficiency is the median paired ratio 4 × Mini time / Small time.
It measures logical throughput, independent of actual DRAM traffic.
Times are µs per expert stage, median and Small range from the first
run. The last column repeats the comparison after the shape control.

| Format | Rows / sharing | Mini | Small [min, max] | Efficiency [95% CI] | Repeat |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 1 / 1 | 23.4 | 139.7 [139.2, 140.1] | 67.0% [65.8, 68.3] | 66.7% |
| NVFP4 | 8 / 1 | 167.2 | 1364.1 [1311.8, 1370.4] | 49.2% [48.9, 50.1] | 48.4% |
| NVFP4 | 8 / 2 | 91.3 | 859.8 [834.5, 866.1] | 42.5% [42.2, 42.9] | 42.0% |
| NVFP4 | 8 / 4 | 52.5 | 617.4 [605.1, 621.2] | 34.2% [33.7, 34.4] | 34.1% |
| NVFP4 | 8 / 8 | 34.5 | 586.6 [577.3, 589.7] | 23.7% [23.2, 24.1] | 23.7% |
| MXFP8 | 1 / 1 | 44.5 | 287.6 [284.3, 298.5] | 61.7% [60.6, 62.7] | 60.6% |
| MXFP8 | 8 / 1 | 327.8 | 2222.9 [2209.9, 2229.6] | 59.0% [58.9, 59.1] | 57.8% |
| MXFP8 | 8 / 2 | 174.4 | 1294.4 [1285.6, 1309.9] | 53.9% [53.7, 54.0] | 52.8% |
| MXFP8 | 8 / 4 | 96.0 | 830.9 [803.4, 841.4] | 46.1% [45.9, 46.6] | 45.2% |
| MXFP8 | 8 / 8 | 56.6 | 760.5 [724.7, 767.2] | 29.9% [29.7, 30.2] | 29.2% |

At identical Mini dimensions the NVFP4 one-row times were 23.3 vs
42.3 µs and eight fully shared rows took 34.6 vs 161.2 µs. MXFP8
gave 44.5 vs 74.0 and 56.7 vs 198.4 µs. Geometry alone cannot
explain the gap. A separate Nsight Systems trace gave these Small
kernel medians in µs after dropping the first 96 invocations per case.

| Format | Rows / sharing | Gate/up | Activation | Down | Weighted sum |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 1 / 1 | 91.30 | 1.63 | 47.26 | 1.12 |
| NVFP4 | 8 / 8 | 395.43 | 2.46 | 204.61 | 1.70 |
| MXFP8 | 1 / 1 | 197.86 | 1.95 | 103.41 | 1.18 |
| MXFP8 | 8 / 8 | 528.56 | 2.59 | 268.98 | 1.79 |

Mini uses half activations and overlapping fused kernels. Doubling
its current launch geometry would need 36 warps (1,152 threads)
per block. Test smaller tiles before adopting any new arithmetic.
The fixture checks every output channel of the final invocation in
each sample against a double-precision formula with relative bounds
0.006 for Mini and 0.0002 for Small. All checks passed. Only two
expert weight patterns are used, so permutations within a pattern can
escape detection. Real checkpoint qualification remains necessary.

From the repo root, use a temporary copy for the shape control.

```sh
set -eu
d=$(mktemp -d)
cp test/inkling2_small_resident.cu "$d/"
sed -e 's/ifn_small_width = 4608;/ifn_small_width = 2304;/' \
    -e 's/ifn_small_intermediate = 2304;/ifn_small_intermediate = 1152;/' \
    test/inkling2_small_cuda_projections.cu >"$d/inkling2_small_cuda_projections.cu"
build_resident() {
    nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
        -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
        "$1/inkling2_small_resident.cu" cuda/kernels_gemv.cu -o "$d/$2"
}
build_resident test resident
build_resident "$d" same
export CUDA_VISIBLE_DEVICES=0
"$d/resident" >"$d/before.csv"
"$d/same" >"$d/same.csv"
"$d/resident" >"$d/after.csv"
```

Each sample averages 32 invocations rotating through the expert bank.
Alternate which path runs first, discard three warm-up pairs and
retain 12 pairs per cell. Bootstrap each cell's paired ratios with
10,000 resampled medians (Python Random seed 87 in table order,
2.5th and 97.5th percentiles). At matched shapes use a multiplier of 1.

### Small tensor-core gate/up experiment

The [resident control](#matched-resident-experts) attributed about 65% of
expert time to gate/up. Eliminating that stage entirely would cap the
expert-only speedup near 2.9×. The earlier real decode trace spent about
7 ms of a 33 ms step in experts. A 20% expert time reduction would
therefore save roughly 1.4 ms per token if everything else stayed fixed.

Test-only switch `-DIFN_SMALL_MMA_UP` in the Small projection translation
unit. Omit the separate `cuda/kernels_gemv.cu` compile argument in that
build only. The experiment includes that translation unit to reuse its
private weight loaders, decoders and MMA fragments without changing Mini
or exporting new symbols. Extract shared fragment helpers into a private
header before production integration. Keep the FP32 build as the default.

Nine warps each cover four 128-column slices. Each block projects 16
channels for one, two or four rows from one expert. Each row has an
independent FP32 accumulator and the same warp reduction order across
tile sizes. NVFP4 uses FP16 operands and applies the outer scale after
the reduction. MXFP8 uses BF16 operands. Activation, down projection
and ordered reduction stay FP32. Direct, refill, hit and prompt paths
use the same gate/up arithmetic. No model parameters changed.

Evidence `bench.dUOHCc`, core-1 GPU 0, same protocol as the matched
control. Expert-stage µs, medians of 12 warm samples per arm with candidate range.
The last column normalizes the candidate against the Mini control in
the same process. All analytical checks passed.

| Format | Rows / sharing | FP32 before | MMA [min, max] | FP32 after | Relative to Mini |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 1 / 1 | 139.5 | 112.1 [111.8, 112.3] | 140.4 | 83.0% |
| NVFP4 | 8 / 1 | 1359.7 | 955.2 [926.3, 964.3] | 1393.9 | 70.1% |
| NVFP4 | 8 / 2 | 855.3 | 587.7 [573.7, 594.1] | 876.9 | 62.4% |
| NVFP4 | 8 / 4 | 615.4 | 474.3 [466.4, 476.6] | 625.3 | 44.4% |
| NVFP4 | 8 / 8 | 584.5 | 455.9 [448.7, 458.0] | 589.7 | 30.4% |
| MXFP8 | 1 / 1 | 286.5 | 234.0 [232.5, 237.7] | 293.1 | 75.9% |
| MXFP8 | 8 / 1 | 2204.3 | 1795.5 [1785.3, 1799.4] | 2262.5 | 73.0% |
| MXFP8 | 8 / 2 | 1285.3 | 967.7 [963.1, 973.7] | 1315.7 | 72.1% |
| MXFP8 | 8 / 4 | 824.0 | 597.3 [573.2, 606.3] | 845.8 | 64.2% |
| MXFP8 | 8 / 8 | 755.5 | 564.6 [547.4, 571.7] | 771.0 | 40.5% |

Teacher forcing with the pinned Small checkpoint, two stages cut at
layer 24, 64 GiB expert VRAM per GPU, 80 GiB expert RAM, device routing
and `--refill-group` exercised 327 refilled and nine resident groups.
Evidence `mmaup.3HjFF4` and `mmaup.4bJJAA`. Both captures agreed on
all six top tokens and 288 ordered selections with the FP32 control.
Compared with the pinned Transformers full-prefix reference, the largest
absolute logit error increased from 0.000075 to 0.01873. Peak relative
L2 error increased from 0.0000022 to 0.000616. Differences appear in
layer zero. Treat this as a distinct experimental numerical profile.

The split-window test passed at layers 0 and 40 with overlap and
four-row reuse. Evidence `mmaup.bSPLJ4` compared serial refill against
16-row grouped prefill with prompt and decode overlap, one cold and
one warm pass each. All four 16-token generations had identical logit
digests within MMA. The grouped runs exercised single, pair and quad
tiles. This is a short intra-profile check. Longer prompts, independent
requests, speculative verification and task accuracy remain open.

Full-model bracket `mmaup.ZG6KCo`. Same placement and budgets with
`--generate 16 --repeat 8 --logit-digest --prompt-moe --prefill-width 16
--prompt-reuse 4 --prompt-overlap --decode-overlap` in place of
`--refill-group`. Both builds used `IFN_SMALL_WIDE_PROMPT`. Input IDs
were `145056 198288 146476 12 4487 12 88051 25 166704 12 17 13 15 26
159476 196976`. All 24 runs produced the same 16 tokens. Logit digests
were repeatable within each profile and differed between profiles.
Drop the first request per process. All 21 warm runs had zero expert
misses. Rates are medians [min, max] across seven requests.

| Metric | FP32 before | MMA | FP32 after |
|---|---:|---:|---:|
| Prefill tok/s through first prediction | 23.96 [23.93, 23.97] | 24.63 [24.55, 24.64] | 23.93 [23.90, 23.94] |
| Decode tok/s, 15 subsequent steps | 31.85 [31.81, 31.86] | 32.81 [32.67, 32.84] | 31.85 [31.82, 31.89] |
| Pooled p95 token interval ms | 31.62 | 30.71 | 31.61 |

Paired prefill ratios were 1.028 [1.027, 1.028] and 1.029 [1.029,
1.030]. Both decode ratios rounded to 1.030 [1.029, 1.030] with
10,000 paired median bootstrap samples (seed 89). These intervals
describe warm repeatability on one prompt. Compare only within this
bracket as dense retention and other settings vary across experiments.

### BF16 attention input reuse and prompt routing

The last decode range in `tiletrace.4dBvLk` spent 52.743 ms in
1,440 query/gate projections and 26.986 ms in 720 output projections.
Each reads a logical 6144 × 4608 × 2 bytes. Together that is about
1,534 GB/s, compared with nominal device bandwidth of 1,792 GB/s.
These are logical bytes. Even ideal streaming at nominal bandwidth
would save only about 0.77 ms per step on those three projections.
Focus on host traffic and the smaller matrices before replacing the
existing large BF16 GEMV. Keep FP32 accumulation throughout.

Two sequential changes in the Small qualification driver on core-1
with `IFN_SMALL_WIDE_PROMPT`, CUDA 13.5 and unchanged Mini kernels.

1. Reuse the device input within each K, V, Q sequence when consecutive
   host pointers match. Forty layers share all three inputs. Eight
   dynamic layers have distinct inputs. No reuse across calls, even
   when a host allocation is recycled. Check with distinct values for
   K and V and a changed V at the same address.
2. Submit the whole prompt router matrix to the existing BF16 dispatcher.
   Each tile of up to eight rows retains the same per-row accumulation
   and warp reduction. Compare scalar and grouped IDs, coefficients and
   missing bits on signed BF16 matrices at every width from 2 to 17.
   A 15-row prompt window now needs two router projections per layer
   instead of 15, eliminating 624 launches per 16-token prefill.

For solo runs, repeat the 16/16 full-model bracket above with
`--retain-dense --resident-constants --prompt-post` and FP32 expert
arithmetic throughout. Each row compares one change with controls on
either side. For the input reuse pair use the two `tile8.dyPtWM` prompts
with `--pipeline overlap`, 64-row windows, 74/80 GiB expert VRAM,
360,448 MiB RAM, 61,432 MiB pinned, `--reuse-slots --prompt-reads`.
One cold request or pair and seven warm per process, zero warm expert
misses. Medians [min, max] in tok/s, 16 input tokens through first
prediction and 15 subsequent steps per lane. Pair rates divide total
tokens by shared phase wall time.

| Change / workload | Before | Candidate | After |
|---|---:|---:|---:|
| Reuse, solo prefill | 58.66 [58.36, 58.79] | 58.99 [58.80, 59.12] | 58.41 [58.18, 58.49] |
| Reuse, solo decode | 32.45 [32.33, 32.47] | 32.80 [32.75, 32.82] | 32.50 [32.40, 32.51] |
| Reuse, pair prefill | 58.66 [55.48, 62.57] | 75.74 [75.49, 75.95] | 75.09 [74.87, 75.28] |
| Reuse, pair decode | 41.09 [39.12, 46.87] | 51.42 [51.22, 51.62] | 50.96 [50.79, 51.33] |
| Group router, solo prefill | 58.75 [58.55, 58.85] | 59.27 [58.96, 59.33] | 58.77 [58.34, 58.85] |
| Group router, solo decode | 32.79 [32.65, 32.83] | 32.80 [32.76, 32.81] | 32.84 [32.77, 32.85] |

Evidence `alias.Tx7kJx`, `alias.JfxtqK`, `router.3rAcVB`. All 96
lane generations matched tokens and full logit digests within their
brackets. Paired lanes also matched independent solo results. Pooled
p95 intervals in ms in arm order were 31.17 / 30.86 / 31.12 for
solo reuse, 61.49 / 49.52 / 49.71 paired and 30.92 / 30.85 / 30.84
for solo routing. The first pair control was anomalously slow. Treat
paired speed as inconclusive. The second control alone suggests about
1% improvement. Paired median ratios against the two solo controls
(95% bootstrap intervals, 10,000 resamples, seed 91) were 1.0108
[1.0103, 1.0111] and 1.0091 [1.0087, 1.0098] for reuse decode and
1.0073 [1.0071, 1.0098] and 1.0088 [1.0079, 1.0093] for router
prefill. These small changes leave the main transfer and execution
costs in place.

Combined Nsight check `routertrace.xwJ0UQ` used the instrumented
`tiletrace.4dBvLk` driver with both changes. All 21 generations matched
the historical prompts, tokens and logit digests. In the last complete
prefill range, host-to-device copy count fell from 1,505 to 1,265
(73,327,104 to 49,734,144 bytes). BF16 router launches fell from 768
to 144, with kernel time falling from 4.277 to 2.171 ms. In the last
15-step decode range, host-to-device copies fell from 5,070 to 3,870
(82,391,040 to 60,272,640 bytes). The 3,615 explicit stream waits
remain. These are counts from the trace, not unprofiled speed estimates.

MTP check `routermtp.mnuj5y` repeated the solo settings with the original
FP32 greedy reference from `alias.Tx7kJx/before`, replacing
`--logit-digest` with `--verify-mtp "$DRAFT" --target-width 2
--draft-prefix --mtp-reference "$REFERENCE"`. All eight runs matched
the greedy tokens and full logit digests with six proposals accepted per
request. The warm verification time of 0.504 s per 15 steps exceeded
ordinary decode at about 0.457 s. Keep greedy as the control.

### Reuse normalized depth rows between CUDA launches

In the final decode range of `routertrace.xwJ0UQ`, 3,615 explicit
stream waits occupied only 1.46 ms of host API time. Adjacent CUDA
kernel and copy events identify much larger gaps. Across 15 steps,
the gaps between 18,432-byte download/upload pairs after attention
convolution and before router input totaled 49.17 ms. After expert
convolution and before the next projection they totaled 61.98 ms.
These intervals include host computation, callbacks and scheduling.
Even removing both entirely could only save 7.41 ms per decode step.

Small saves each completed depth row after gain-free RMS normalization.
Only the live residual needs normalization on each subsequent visit.
The eight archived vectors still fit in the original frame and cross
the stage cut in that form. Draft taps still read the raw hidden vector.
The shared CPU helper applies the same per-channel FP32 sum in row
order, dividing each score by the total once and iterating contiguous
channels. Mini CPU still normalizes its raw inputs on every invocation.
Mini GPU kernels and serving code are unchanged.

Reject the initial trial `norm.ynZaDP` which still archived raw rows
and failed the logit check. The host regression now inspects the RMS
of the finished archive across the stage cut. Using deterministic
host callbacks, 33 prompt rows in chunks of four plus a scalar step
and a final prediction gave identical tap hashes across all 32 runs.
Seven warm median times in ms [min, max] on CPU 4 were 275.44
[274.77, 278.28] before, 198.37 [197.61, 201.05] with normalized
archives, 166.87 [166.69, 170.06] with the contiguous mixing loop
added and 275.84 [274.86, 278.32] after. This fixture isolates host
work. The CUDA panel measures the two changes together.

Same FP32 settings and timing protocol as the preceding router panel,
using `router.so` throughout. Evidence `mix.pZabp2` and
`mixpair.9Hl8SO`. The extra solo arm labelled `norm` loaded the
unchanged control again and is excluded from the table. All measured
warm requests had zero expert misses. All 24 selected solo generations
and 48 paired lane generations matched their control tokens and full
logit digests. Both lanes also matched the independent solo fixture.

| Warm metric | Before | Combined | After |
|---|---:|---:|---:|
| Solo prefill tok/s | 59.46 [59.17, 59.54] | 70.82 [70.33, 70.86] | 59.42 [59.05, 59.45] |
| Solo decode tok/s | 32.83 [32.80, 32.85] | 36.06 [35.99, 36.08] | 32.84 [32.75, 32.86] |
| Solo p95 interval ms | 30.83 | 28.13 | 30.84 |
| Pair aggregate prefill tok/s | 76.28 [76.13, 76.58] | 92.78 [92.43, 93.60] | 76.42 [69.10, 76.82] |
| Pair aggregate decode tok/s | 51.51 [51.29, 51.60] | 57.60 [57.44, 57.88] | 51.37 [50.41, 51.51] |
| Pair pooled p95 interval ms | 49.41 | 44.71 | 49.32 |

Paired median ratios and 95% bootstrap intervals against before and
after respectively (10,000 resamples, seed 91) were 1.191 [1.189,
1.192] and 1.192 [1.191, 1.193] for solo prefill, 1.098 [1.097,
1.098] and 1.098 [1.097, 1.099] for solo decode, 1.216 [1.214,
1.223] and 1.218 [1.215, 1.219] for paired prefill, 1.119 [1.118,
1.122] and 1.120 [1.119, 1.127] for paired decode. These are short
repeated prompts. Longer turnover and cold-start performance remain open.

MTP `routermtp.PYg4jZ` matched all 128 independent greedy tokens and
digests with six proposals accepted per request. Warm verification
still took about 0.457 s versus 0.416 s greedy for 15 decode steps.
Mini's AVX2 checkpoint fixture reproduced the published four-row hash
`922b022e4f87193f34cb6c0185b71ba12c010f01bceb1ea8abe4c47829000d87`.
A Mini CPU depth-only check using 1,000 repetitions of one through five
rows on CPU 4 gave identical output bytes and median CPU times of
68.28 / 58.66 / 68.01 ms. No fresh Mini CUDA performance measurement.

### Attention convolution after depth reuse (core-1, 2026-12-14)

Reprofile the 16-input, 16-output greedy run on the two RTX PRO 6000
Max-Q cards. All 21 generations in `postmixtrace.xthlaC` matched
`routertrace.xwJ0UQ` on input IDs, generated IDs and full logit digests.
The final Nsight ranges show where the time went after depth reuse.

| Elapsed ms | Prefill through first token | Next 15 tokens |
|---|---:|---:|
| Wall time | 227.12 | 422.93 |
| Expert linear kernels | 82.64 | 103.36 |
| BF16 linear kernels | 31.35 | 125.70 |
| Attention state kernels | 10.63 | 18.51 |
| Gaps between consecutive 18 KiB downloads and uploads | 36.73 | 94.57 |

Only 7.29 ms of the decode gaps lay immediately between BF16 projection
and attention convolution. Eliminating that interval alone would save
about 1.7% of decode time. Of the rest, 32.89 ms preceded router inputs,
14.45 ms separated expert accumulation from convolution, and 39.94 ms
preceded the next layer's linear kernel. Gaps include host computation.
Removing a copy can move that work elsewhere in the trace.

With source `6c34346`, hold the normalized depth path, resident constants,
retained dense weights, prompt postprocessing, four-row expert reuse and
both overlap flags fixed. Toggle only `--attention-post` between fresh
control processes. Use CPU affinity 16–23, a layer split at 24, and
the preceding solo and paired 16/16 workloads. Solo uses 16-row windows
and 64 GiB of expert VRAM per GPU. Paired execution uses 64-row windows,
parallel prompt reads and 74/80 GiB expert budgets. Exclude one cold
request per arm. Report warm medians [min, max] over seven repeats,
with p95 pooled over token intervals. Decode excludes the first token.

| Warm metric | Before | Chained | After |
|---|---:|---:|---:|
| Solo prefill tok/s | 70.01 [65.65, 70.91] | 73.64 [73.16, 73.74] | 70.82 [70.19, 70.88] |
| Solo decode tok/s | 35.63 [33.94, 36.08] | 36.74 [36.45, 36.78] | 36.06 [36.04, 36.09] |
| Solo p95 interval ms | 29.66 | 27.83 | 28.12 |
| Pair aggregate prefill tok/s | 92.57 [91.74, 92.89] | 97.09 [94.91, 97.46] | 92.05 [85.23, 93.39] |
| Pair aggregate decode tok/s | 57.53 [57.29, 57.98] | 58.61 [57.50, 58.95] | 57.18 [53.53, 57.39] |
| Pair pooled p95 interval ms | 44.52 | 43.81 | 45.23 |

Paired median ratios against before and after, respectively, with 95%
bootstrap intervals (10,000 resamples, seed 91) were 1.053 [1.044,
1.112] and 1.040 [1.038, 1.042] for solo prefill, 1.029 [1.019,
1.079] and 1.019 [1.011, 1.019] for solo decode, 1.049 [1.040,
1.051] and 1.059 [1.045, 1.115] for pair prefill, 1.018 [1.015,
1.023] and 1.028 [1.021, 1.067] for pair decode. Chained decode
delivered 29.34 and 29.31 tok/s per lane. All 1,152 output tokens
and logit digests matched across arms, including the cold runs.
Warm runs had zero expert misses. Evidence `attmix.7Kpabj` and
`attpair.Oivfhh`.

Cold performance remains a concern. Paired first prefill took 38.79,
47.07 and 38.11 seconds, with 89.50 GiB uploaded in every arm.
The first decode took 12.84, 16.77 and 15.98 seconds with another
32.61 GiB uploaded. The chained arm was slowest on both. One cold
observation per process with uncontrolled filesystem cache residency
cannot establish causality. Separate file reads, host staging and GPU
transfer time before adopting a default.

MTP run `attmtp.iKT0FP` matched all 128 greedy tokens and full logit
digests with six proposals accepted per request. Warm median decode
time was 449 ms versus about 408 ms greedy. Keep MTP experimental.

### Paired cold-load accounting (core-1, 2026-12-14)

The paired qualification driver now differences host timings at phase
boundaries. It counts process storage reads once, even with two RAM
banks. Reader, allocation, owner wait and CUDA upload call durations
overlap. They are summed host intervals, not a decomposition of elapsed
time or GPU event durations.

Repeat the chained 16/16 paired setup above with one, four, then one
reader per stage (`--prompt-read-depth`, evidence `coldpair.52d0K6`).
Cold here means empty application caches. All three first prefills
read and uploaded 89.50 GiB. First decode read and uploaded 32.61 GiB.

| First prefill | 1 | 4 | 1 |
|---|---:|---:|---:|
| Elapsed s | 24.68 | 22.89 | 26.77 |
| Process storage GiB | 4.12 | 4.09 | 0 |
| Read calls s | 9.62 | 19.99 | 9.17 |
| Pageable allocation s | 7.36 | 9.26 | 9.02 |
| Pinned allocation s | 14.76 | 15.46 | 14.77 |
| Wait for readers s | 6.39 | 0.69 | 5.89 |
| Upload calls s | 6.05 | 7.42 | 6.34 |

Even the zero-storage arm took 26.77 s. Host allocation and staging
matter alongside disk misses. A separate four-reader experiment
`refillpair.JkbB2b` also dispatched multi-miss scalar refills through
the reader pool in the middle arm. First decode took 10.65 / 10.32 /
10.04 s with zero process storage reads. Warm median paired decode
over seven repeats was 58.51 / 55.34 / 58.62 tok/s. All 1,536 tokens
across both experiments matched the previous paired run with exact
logit digests. One cold observation per arm is diagnostic only.
Discard the scalar refill change. Keep qualification counters.

### Predict from the last grouped prompt row (core-1, 2026-12-14)

The Small qualification driver accepts `--prompt-last` with
`--prompt-post`. When the final window has at least two rows, keep the
last token in its attention and expert groups. Only its final vector
feeds the ordinary vocabulary projection. One-row tails use the old
scalar path. MTP still captures all intermediate rows and seals the
anchor once. Paired decode and multi-row verification still project
all requested outputs. No CUDA kernel, shared CPU primitive or provider
changes.

Keep the attention chaining experiment's settings and vary only
`--prompt-last`. The solo code prompt is the 16 IDs from the earlier
MMA experiment. One cold request per process precedes seven measured
requests. The 16 outputs include the first prediction. No measured
expert misses. CPU affinity 16–23, GPU split at layer 24. Evidence
`last.y8YUPH`.

| Warm metric | Before | Group final row | After |
|---|---:|---:|---:|
| Prefill tok/s [min, max] | 74.03 [73.51, 74.11] | 78.11 [77.69, 78.21] | 73.87 [73.35, 74.03] |
| Decode tok/s [min, max] | 36.73 [36.65, 36.76] | 36.74 [36.70, 36.78] | 36.76 [36.63, 36.78] |
| Pooled p95 interval ms | 27.62 | 27.59 | 27.60 |

Paired prefill ratios were 1.055 [1.055, 1.057] and 1.059 [1.056,
1.059] against before and after (10,000 paired median resamples,
seed 91, 95% intervals). Decode ratios were 1.0002 [0.9996, 1.0015]
and 0.9998 [0.9992, 1.0013]. All 384 generated tokens and full logit
hashes matched. MTP `lastmtp.CG1a0g` reproduced all 128 independent
greedy tokens and hashes with six accepted proposals per request.
The 448 ms warm median decode was slower than greedy at 408 ms.

The matching Nsight probes used the first paired prompt, which differs
from the solo code prompt. Compare `postmixtrace.xthlaC` (unchained,
separate final prediction) and `lasttrace.zTBrHL` (chained, grouped
final prediction). Both used the same CUDA binary. All 21 complete
generations matched across traces. For the final prefill, large Q/gate
launches fell from 288 to 192 and output launches from 144 to 96.
The single vocabulary launch stayed intact. The tile sequence changed
from 8 + 7 + 1 to 8 + 8. Summed BF16 linear kernel time fell from
31.35 to 25.18 ms and expert linear time from 82.64 to 80.17 ms.
Use the isolated unprofiled comparison for speed. The two traces differ
in both switches and host gaps varied.

The paired run `lastpair.lykSZq` had a warm-up transition in all
three arms, with prefill spanning 77.78–99.97 tok/s. All 768 outputs
and hashes matched. Repeat as `steady.4stQGR` with eight warm-ups and
16 measured pairs per arm. All 2,304 predictions and hashes matched
the two independent solo controls, with zero measured expert misses.
The first control still has one slower transition sample. Keep it.

| Paired metric | Before | Group final row | After |
|---|---:|---:|---:|
| Aggregate prefill tok/s | 97.52 [80.53, 97.80] | 100.13 [99.77, 100.31] | 97.53 [96.77, 97.75] |
| Aggregate decode tok/s | 58.47 [55.40, 58.74] | 58.54 [58.11, 58.75] | 58.50 [58.33, 58.72] |
| End-to-end tok/s | 38.05 [34.07, 38.14] | 38.44 [38.27, 38.56] | 38.04 [37.93, 38.13] |
| Pooled p95 interval ms | 43.80 | 44.17 | 43.72 |
| Median first token by lane, ms | 311 / 328 | 205 / 320 | 311 / 328 |
| Decode tok/s by lane from first token | 29.24 / 29.23 | 24.59 / 29.26 | 29.26 / 29.24 |

Paired prefill ratios were 1.027 [1.025, 1.027] and 1.027 [1.025,
1.028] by the same bootstrap method. Decode ratios were 1.001
[0.998, 1.004] and 1.000 [0.999, 1.003]. The first lane reached
token one earlier but waited at the pipeline barrier for lane two.
Its median first interval grew from 44 to 142 ms. The pooled p95
hides this pause. Tokens two and sixteen still arrived earlier
(347 and 815 ms versus 355 and 824 ms). Keep the switch experimental.
Test independent decode admission before recommending it for streaming.

### Device bandwidth reference

On the same two RTX PRO 6000 Max-Q GPUs, time eight 2 GiB device
copies per sample with CUDA events, counting source and destination
traffic. Separately time eight square cuBLAS BF16 GEMMs per sample,
FP32 accumulation and output, 2N³ operations each. Run cards serially
with unlocked clocks, discard three warm-up samples and keep twelve.
Evidence in the `last.y8YUPH` bundle, `roof.cu` and `roof.log`.

| Median [min, max] | GPU 0 | GPU 1 |
|---|---:|---:|
| D2D GB/s | 1,470 [1,469, 1,471] | 1,471 [1,470, 1,472] |
| 4096 BF16 TFLOP/s | 375 [372, 376] | 375 [374, 377] |
| 8192 BF16 TFLOP/s | 352 [343, 395] | 348 [341, 382] |

Copy traffic includes writes. Linear kernels predominantly read.
Square GEMM efficiency cannot be assumed for sparse, narrow routed
projections. These are calibration results only.

### Parallel row preparation around CUDA launches

The CPU depth mixer uses one ordered FP32 sum over 4,608 channels
for each RMS and dot product. A parallel tree reduction would change
that order. Instead, the Small qualification driver can distribute
independent rows to host workers while preserving the original math.
The preceding 16-row trace had about 86 ms of gaps around downloads
and uploads of activation tiles. Even eliminating all of these gaps
would save at most 86 ms of that traced prefill. The greedy decode
path has no independent prompt rows, so measure it separately.

The stage owner retains CUDA submission, Python callbacks, route
publication, history and tap ownership. It prepares the Q/K/V rows
before attention and, with both postprocessing flags enabled, the
expert inputs after convolution. Each worker writes a private row
and status. The owner joins the team and checks statuses in input
order before the next projection. A nonfinite value injected in the
last row of the second tile must stop the window before routing and
leave the lane unusable.

**Build and repeat.** On core-1 use GCC 13.3 and the standalone AVX2
Small host build above with `-O2 -fno-fast-math -ffp-contract=off`.
Add `-flto` to the host compile and link. For the parallel experiment
also add `-DIFN_SMALL_PARALLEL_ROWS -fopenmp` to that command. Keep
the AVX2 object separate and the CUDA binary unchanged. Use
`OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE OMP_NUM_THREADS=4` and
CPU affinity 16–23. A stage caps its team at four, including its
caller. The build remains serial without the define. Run the native
scheduler test on a standard-window build. For the benchmarks add
`-DIFN_SMALL_WIDE_PROMPT` on both sides as before.

Use the same code prompt as `last.y8YUPH`, including `--prompt-last`,
16 generated tokens, and 16 requests per process. Discard four for
timing, retain all for correctness. Compare three separate brackets.

1. `lto.7acsBA` toggles only host link-time optimization on `c8ff3ff`.
2. `rows.shhbuw` uses the initial parallel prototype with one, four,
   then one worker in the same LTO binary. An earlier invocation
   `rows.xksdG1` was stopped before measurement because the thread
   count was unspecified. Its samples are excluded.
3. `rowcap.4Lh7be` compares the combined bounded build against the
   original `c8ff3ff` host on either side. The CUDA library SHA-256
   is `016c3d84bef3dadf1d4b01f1de27a6e14e10bfc478bfab0d632503918d0d41b4`.

| Warm tok/s, median [min, max] | Before | Candidate | After |
|---|---:|---:|---:|
| LTO prefill | 78.24 [78.06, 78.31] | 85.17 [85.08, 85.26] | 78.08 [77.75, 78.16] |
| LTO decode | 36.77 [36.68, 36.80] | 38.28 [38.26, 38.33] | 36.79 [36.74, 36.81] |
| Threads prefill | 82.99 [82.74, 83.10] | 99.84 [98.96, 100.39] | 83.55 [83.28, 83.70] |
| Threads decode | 37.93 [37.87, 37.94] | 37.93 [37.80, 37.95] | 37.93 [37.67, 37.94] |
| Combined prefill | 78.25 [77.76, 78.65] | 100.65 [99.96, 101.17] | 78.39 [78.28, 78.55] |
| Combined decode | 36.79 [36.69, 36.81] | 38.16 [38.15, 38.18] | 36.75 [36.73, 36.78] |

All 2,304 token IDs and logit digests matched the previous control.
No measured expert misses. Combined prefill ratios were 1.288
[1.285, 1.289] and 1.283 [1.281, 1.289], decode 1.037 [1.037, 1.038]
and 1.039 [1.038, 1.039]. Use paired median ratios, 10,000 bootstrap
resamples and seed 91. Pooled p95 token intervals were 27.57 / 26.60 /
27.58 ms. MTP `capmtp.NpBHT3` matched all 256 tokens and logit digests.
Six proposals were accepted per request, but the warm median of 431 ms
for 15 steps still trails about 393 ms greedy.

**Two independent requests.** Repeat the `steady.4stQGR` protocol with
the same control and combined hosts as the last bracket. Use eight
warm-ups and 16 measured cohorts per arm. Evidence `cappair.SrfJNt`.
The two stage owners still execute the pipeline in order for each
sequence. Tokens and complete logit hashes matched the independent
references across all 2,304 predictions. No measured expert misses.

| Warm metric | Before | Combined | After |
|---|---:|---:|---:|
| Aggregate prefill tok/s | 99.99 [92.94, 100.31] | 127.36 [126.07, 129.30] | 100.08 [99.34, 100.28] |
| Aggregate decode tok/s | 58.51 [57.20, 58.83] | 59.74 [56.85, 60.68] | 58.53 [58.16, 58.82] |
| End-to-end tok/s | 38.41 [36.83, 38.56] | 42.54 [40.95, 43.04] | 38.42 [38.20, 38.58] |
| First prediction ms by lane | 206 / 320 | 162 / 251 | 205 / 320 |
| Decode tok/s from first prediction by lane | 24.58 / 29.25 | 26.05 / 29.86 | 24.59 / 29.26 |
| Pooled p95 interval ms | 44.10 | 45.26 | 44.27 |

Paired prefill ratios were 1.274 [1.270, 1.286] and 1.275 [1.267,
1.283]. Decode ratios were 1.026 [1.003, 1.029] and 1.021 [1.004,
1.026]. The first lane's median first interval fell from 142 to
118 ms. The cohort barrier is still visible and p95 rose 2–3%.

**Long solo replay.** Repeat the 1,024-row wide-window protocol with
`--prompt-last`, a 64-row frequency window, four prompt readers and the
same control and combined hosts. Evidence `rowlong.TQ7hvn`. Alternate
512 code and 1,024 document tokens, generating 16 tokens per request.
Exclude the first pair per process. Report the two lengths separately
because the decode transfer volume changes substantially between prompts.
Each length has only three measured repeats per arm.

| Warm median | Before | Combined | After |
|---|---:|---:|---:|
| 512 prefill tok/s | 47.87 | 56.43 | 47.99 |
| 1,024 prefill tok/s | 45.43 | 52.39 | 45.45 |
| 512 decode tok/s | 17.36 | 17.63 | 17.42 |
| 1,024 decode tok/s | 10.28 | 10.38 | 10.29 |
| Pooled p95 interval ms | 115.84 | 115.43 | 116.08 |

The six paired prefill ratios have medians 1.167 [1.166, 1.255] and
1.162 [1.160, 1.166] against the adjacent controls. Decode ratios
were 1.011 [1.010, 1.068] and 1.009 [1.008, 1.010]. Bootstrap within
length, 10,000 resamples, seed 91. All 384 predictions and logit
hashes matched the retained wide-window reference. Every arm had zero
warm host-cache misses and uploaded 774.80 GiB in prefill and 61.10 GiB
in decode. The latter implies ~79 tok/s at 53.6 GiB/s for 90 steps
if serial transfers were the only cost. Peak sampled GPU usage was
85,870 and 90,866 MiB. First-request process storage reads varied
from 97.58 to 160.62 GiB, so exclude cold timing from the comparison.

### Paired NVFP4 activation loads

Reject this scratch experiment (`bench.OfhONe`). Repeat the matched
resident experts protocol on GPU 0 with synthetic weights and the
unchanged Mini control. In Small's exact NVFP4 projection only, read
two adjacent FP32 activations via aligned float2 and keep FMA order.
Disassembly confirmed 75 wide loads in place of 150 scalar loads
across the inspected specializations. The weight traffic is unchanged.
Analytical checks passed in all arms. Median stage times in µs over
12 samples of 32 calls each after three warm-ups follow.

| Rows / sharing | Before | Paired | After |
|---|---:|---:|---:|
| 1 / 1 | 141.59 | 142.50 | 142.83 |
| 8 / 1 | 1253.02 | 1289.83 | 1288.76 |
| 8 / 2 | 820.24 | 1095.33 | 830.22 |
| 8 / 4 | 629.72 | 1037.05 | 639.44 |
| 8 / 8 | 599.38 | 857.06 | 606.27 |

For 8 / 4 the paired speed ratios were 0.608 [0.605, 0.609] and
0.617 [0.615, 0.619] (10,000 bootstrap samples, seed 87). No singleton
win against both controls. No checkpoint run warranted.

### Chain scalar expert reduction and convolution

Small qualification only. Add `--decode-post` to the parallel-row
configuration with `--decode-overlap --attention-post --prompt-post`.
On a resident scalar prediction, the owner enqueues the second
convolution on the expert stream, reusing the dead per-slot output.
A mixed group uses the existing post callback on completion of the
refill. Complete misses and insufficient refill capacity keep the scalar
fallback. The lane borrows the callback for one step. The stage must
drain the stream before releasing scratch. No new histories, precision
changes or Mini code changes. At most 48 pairs of 18,432-byte transfers
and 48 extra host callbacks disappear per scalar step. Grouped temporal
verification and independent paired matrix execution have separate
state contracts and do not use this optimization.

Repeat the combined-host solo and paired protocols above with the
same new host and CUDA binaries in all three arms. Enable the flag in
the middle arm only. Evidence `postsolo.3inczF`, `postpair.YnznII`.
The first solo comparison predates recording the flag in the JSON
cache settings. Use its launch script for provenance. A separate
greedy run with recorded settings matched it exactly.

| Warm metric | Before | Chained | After |
|---|---:|---:|---:|
| Solo prefill tok/s | 100.80 [99.86, 101.24] | 100.31 [99.99, 101.08] | 100.04 [99.43, 100.46] |
| Solo decode tok/s | 38.07 [38.00, 38.10] | 38.92 [38.43, 38.93] | 38.06 [38.00, 38.12] |
| Solo p95 interval ms | 26.67 | 26.09 | 26.65 |
| Pipeline prefill tok/s | 125.33 [124.04, 126.80] | 126.29 [125.59, 129.17] | 126.16 [123.23, 129.21] |
| Pipeline decode tok/s | 57.08 [56.26, 59.50] | 58.82 [57.65, 60.00] | 58.85 [56.61, 60.60] |
| Pipeline p95 interval ms | 45.39 | 44.66 | 45.40 |
| Pipeline lane TTFT ms | 165 / 255 | 163 / 253 | 164 / 254 |
| Pipeline lane decode tok/s | 25.02 / 28.53 | 25.72 / 29.40 | 25.71 / 29.42 |

All 768 solo and 2,304 pipeline predictions and logit hashes matched
the prior references. No measured expert misses. Paired bootstrap
decode ratios (same method as above) were 1.022 [1.021, 1.023] against
both solo controls and 1.018 [1.002, 1.049] and 1.003 [0.988, 1.020]
on the pipeline. A separate CPU fixture on disjoint cores briefly
overlapped the first pipeline control. Treat that control as diagnostic.
Keep the flag opt-in. No reliable pipeline speedup. MTP width two
with draft prefix (`postmtp.XXllEO`) matched the separate chained
greedy reference for 256 predictions and full logit digests. Six
accepted proposals per request, about 432 ms warm vs 386 ms greedy.

### Why warm prefill approaches decode speed

Two Nsight Systems captures on core-1 with the chained path. Alternate
neither prompts nor lengths within a process. Use 14 requests, discard
four warm-ups, time eight without capture and trace the last two.
Record prefill through first prediction and 15 subsequent steps. Run
with 74/80 GiB expert budgets, 8 GiB reserve per card, 352 GiB host
cache, 61,432 MiB pinned, `--reuse-slots --prompt-reads`. Use the first
paired input at width 64 for 16 tokens, then the code prefix at width
128 with four readers, demand paging and 64-row frequency scoring.
Different IDs and policies make these separate diagnoses. The short
prompt matched the first pipeline lane. An initial comparison to the
solo code prompt used different input IDs and was invalid. The longer
prompt matched across repeats. No generation comparison across inputs.

| Last trace | 16 tokens | 128 tokens |
|---|---:|---:|
| Untraced warm median prefill tok/s | 100.11 | 35.08 |
| Untraced warm median decode tok/s | 38.43 | 34.60 |
| Prefill ms | 160.69 | 3,866.52 |
| Kernels only ms | 122.17 | 703.17 |
| Kernels overlapping copies ms | 0 | 241.28 |
| Copies only ms | 1.57 | 2,005.56 |
| Neither ms | 36.95 | 916.51 |
| Expert linear ms, included in kernels | 79.70 | 524.23 |
| Dense BF16 linear ms, included in kernels | 25.25 | 192.94 |
| Attention state ms, included in kernels | 10.27 | 175.96 |
| Expert tiles, singles / pairs / quads | 1748 / 836 / 681 | 4866 / 3597 / 9273 |
| Logical expert GiB read | 61.57 | 336.17 |
| Host expert GiB uploaded, prefill / decode | 0 / 0 | 72.97 / 0 |

Evidence `postprof.rJkl9O` and `post128.fM6dAN`. Count grid Y once
per up/down pair as in the roadmap. The average tile handles 1.88
and 2.77 picks respectively. Even with free host work and copies,
the current 128-row kernels alone imply about 136 tok/s. The four-row
FP32 projection loop will need more than a better eviction policy.

The 128-row prefill had zero warm host misses. GPU 0 reused 2,134
out of 2,134 slots. GPU 1 spans two expert sizes and reused 1,285
out of 1,735. The 450 malloc/free pairs consumed 104 ms of API time.
Bulk copies took 1.70 s for 44.73 GiB pageable and 0.53 s for
28.35 GiB pinned. The first-fit pin budget was exhausted on GPU 0.
These durations can overlap other work. The first request uploaded
152.28 GiB in prefill and 8.05 GiB in decode. Replacing almost half
that volume on each replay suggests cyclic eviction amplification.

### Expert residency cliff on a repeated 128-token prompt

Use the 128-token configuration above on the first 128 IDs of the
code fixture, now without tracing. Use a 4 GiB device reserve in **all**
arms to separate the cache budget from the headroom check. Retain the
existing default in the driver. Measure six repetitions after four
warm-ups with a fresh process for each arm. Evidence `budget128.ElKbzC`.
All 480 predictions and full logit digests matched the 128-token trace.

| Warm metric | 74 + 80 GiB | 79 + 83 GiB | 74 + 80 GiB |
|---|---:|---:|---:|
| Prefill tok/s | 38.01 [21.61, 38.74] | 59.84 [59.01, 60.13] | 39.00 [38.62, 39.07] |
| Decode tok/s | 34.71 [34.62, 34.74] | 34.45 [34.05, 34.71] | 34.67 [34.61, 34.72] |
| Decode p95 interval ms | 29.17 | 29.61 | 29.22 |
| Expert uploads per prefill GiB | 66.70 | 24.21 | 66.70 |

Paired prefill ratios were 1.572 [1.558, 2.180] and 1.535 [1.518,
1.547]. Retain the first control's outlier where GPU 1 spent 3.59 s
in upload calls. No measured host misses or decode uploads. On GPU 0,
79 GiB eliminates all warm uploads. On GPU 1, 60 evictions during
the first decode precede 1,224 reloads per prefill even at 83 GiB.
The logical budget excludes dense weights, scratch and allocator
overhead. Keep this setting experimental. It leaves limited slack
for extra state, larger contexts or additional users.

### Reducing cyclic eviction at fixed capacity

Use `--frequency-mru` to break victim ties by most recent touch
during a protected group admission. As before, choose the lowest
available frequency first and exclude all held experts. Ungrouped
access retains oldest-first ties. The motivation is sequential layer
order. Evicting yesterday's oldest tie can remove a weight needed in
the very next layer. An equally ranked weight in a recently finished
layer can have a longer time to next use. This heuristic has no
knowledge of future routes.

Repeat the preceding experiment at 74 + 80 GiB in **every** arm.
First trial `mru128.xk2Z8i` used a scratch toggle, 4 GiB reserve and
no changes to CUDA, layer order, arithmetic, score aging or host cache.
Six warm samples per arm after four discarded. All 480 predictions
and full logits matched by digest against `post128.fM6dAN`.

| Warm metric | Oldest | Newest | Oldest |
|---|---:|---:|---:|
| Prefill tok/s | 38.73 [37.96, 39.08] | 85.70 [85.01, 88.23] | 39.02 [38.37, 39.13] |
| Decode tok/s | 34.62 [34.24, 34.70] | 34.56 [34.34, 34.67] | 34.72 [34.49, 34.73] |
| Decode p95 interval ms | 29.86 | 29.31 | 29.27 |
| Upload GiB per prefill | 66.70 | 8.13 [6.59, 8.13] | 66.70 |

Paired prefill ratios were 2.219 [2.178, 2.301] and 2.207
[2.185, 2.253]. Decode ratios were 1.000 [0.992, 1.010] and
0.998 [0.991, 0.999]. No warm host misses or decode uploads.

Independent repeat with the CLI flag and the original **8 GiB**
per-card reserve, `ties128.NSaQ6J`. All 480 predictions and logit
hashes matched the trace. Same inputs, repeats and exclusion rule.

| Warm metric | Oldest | Newest | Oldest |
|---|---:|---:|---:|
| Prefill tok/s | 35.22 [34.90, 35.25] | 76.56 [76.03, 81.45] | 35.29 [35.25, 35.33] |
| Decode tok/s | 34.68 [34.62, 34.68] | 34.70 [34.67, 34.73] | 34.72 [34.69, 34.73] |
| Decode p95 interval ms | 29.21 | 29.21 | 29.21 |
| Upload GiB per prefill | 72.97 | 12.60 [9.86, 12.60] | 72.97 |

Paired prefill ratios were 2.182 [2.165, 2.273] and 2.170 [2.160,
2.269]. Decode ratios were 1.001 [1.000, 1.002] and 0.999 [0.999,
1.000]. No measured decode uploads or host misses. Bootstrap paired
ratios with 10,000 resamples and seed 91. Retain the option for further
testing. This workload repeats one real prompt with fresh sequence
state. It is favorable to cyclic eviction avoidance. Test prompt
turnover, concurrent stage owners and MTP before considering a default
change. Wider projection reuse remains necessary even with zero misses.

## Small expert MMA in both directions

On core-1, CUDA 13.5, sm_120a, two RTX PRO 6000 Max-Q GPUs, 2026-12-14.
This is a test-only numerical profile. Build the gate/up candidate with
both `-DIFN_SMALL_MMA_UP -DIFN_SMALL_MMA_DOWN`. The two projections share
Mini’s private matrix fragments. The gate/up input belongs to the prompt
row. The down input belongs to an individual expert pick, even on scalar
decode. Preserve the FP32 reduction and ordered sum. NVFP4 uses FP16
operands and MXFP8 uses BF16. The exact build remains the default.

### Resident screen

Use the matched resident panel on GPU 0 with eight rows all sharing
the same eight experts, rotating through 64 resident banks. Twelve
samples per arm after three warm-ups, 32 iterations per sample. Median
microseconds per group including both projections, lower is better.

| Single change | NVFP4 A / B / A | MXFP8 A / B / A |
|---|---:|---:|
| Exact path, four to eight rows per tile | 570 / 706 / 570 | 748 / 835 / 752 |
| Gate/up MMA only, widen gate/up alone | 427 / 401 / 428 | 561 / 528 / 563 |
| Keep gate/up at eight, replace exact down at four with MMA down at eight | 398 / 384 / 399 | 526 / 420 / 527 |
| Repeat last comparison | 399 / 384 / 399 | 527 / 420 / 528 |

The last comparison measures a replacement including its tile size.
NVFP4 time ratios against adjacent controls were 1.037 [1.031, 1.059]
and 1.040 [1.032, 1.062], MXFP8 1.245 [1.238, 1.256] and 1.248
[1.240, 1.256] (paired bootstrap, 10,000 resamples, seed 87). Small
reached 35% and 52% respectively of Mini’s normalized throughput at
full sharing. No change to Mini kernels or runtime.

### Numerical checks

Pinned full-prefix reference, six teacher-forced positions. All three
builds matched six top predictions and 288 ordered expert selections.
Peak logit errors from the captures including `mmadown.x7XnkS` follow.

| Expert arithmetic | Relative L2 | Maximum absolute error |
|---|---:|---:|
| FP32 | 0.00000218 | 0.0000749 |
| Gate/up MMA | 0.000615 | 0.0187 |
| Both MMA | 0.000810 | 0.0244 |

Run `test/inkling2_small_cuda_route.py LIB --overlap --reuse 4` on
the exact and gate/up builds and use 8 for both MMA. All passed, as
did the dual profile with `--rows 1023` on the wide build. The initial
integer fixture produced duplicate scalar results after rounding.
Spreading large inputs across exponents kept all 1,023 outputs distinct.
Both formats checked byte equality against scalar execution, partial
tiles, slot retirement, missing descriptors and abort. The resident
panel checked 240 samples with the profile’s operand rounding in the
analytical oracle. Broader generation and MTP acceptance remain open.

### Real prompt reuse

Replay the first 128 IDs of the same code prompt as the eviction
experiment. Generate 16 greedy tokens, split at layer 24, 74/80 GiB of
expert VRAM, 8 GiB reserve per card, 352 GiB host cache, 61,432 MiB
pinned, 128-row prompt, frequency MRU, overlap and decode post enabled.
Each arm starts a fresh process. Discard four of ten generations.
Decode excludes the first token. Intervals below are observed ranges.

Dual MMA, varying only `--prompt-reuse`, run `mma128.A3xALp`.

| Warm metric | Four | Eight | Four |
|---|---:|---:|---:|
| Prefill tok/s | 85.49 [85.20, 91.42] | 83.70 [78.70, 89.56] | 85.31 [84.87, 91.13] |
| Decode tok/s | 36.06 [35.84, 36.08] | 36.06 [35.83, 36.10] | 36.08 [36.04, 36.11] |
| Projection phase ms | 294 | 325 | 296 |
| Copy calls ms | 536 | 536 | 537 |

All 480 predictions matched FP32. Full logit hashes agreed across
the three dual-MMA arms. Eight-row tiles served 276,320 of 491,520
selections across ten requests. The two GPUs executed 34,540 octets,
23,660 quads, 35,970 pairs and 48,620 singles. Fewer tiles still cost
more time. Paired prefill ratios were 0.979 [0.948, 0.981] and
0.981 [0.951, 0.984] (seed 91, 10,000 resamples). Warm uploads were
12.48 GiB per prompt and zero during decode, with no host-cache misses.
Phase timers measure host elapsed time and can include device waits.
Keep four rows for this workload.

The monitor sampled up to 85,702 and 89,802 MiB in use. All warm
expert uploads came from pageable memory despite the pinned allocation.
The four-row control moved 12.48 GiB in about 536 ms of copy calls,
roughly 23 GiB/s. At the previously measured 53.6 GiB/s pinned rate,
the same traffic would still take 233 ms on sequential links. The
736 tok/s target permits only 174 ms for the whole prompt. Removing
all 536 ms from 1,497 ms would leave about 961 ms (133 tok/s) if the
rest of the timeline stayed fixed. Both transfer volume and execution
time need to fall. This subtraction is illustrative because work overlaps.

Discard the timings from `prof128.wAc16w`. An unrelated host workload
started during the second arm of the direct FP32 versus dual-MMA
comparison. Available RAM fell below the 432 GiB guard. Stopped the
runner before the final control. The first two arms reproduced the
logit hashes of their respective profiles, but the end-to-end speedup
from changing arithmetic remains unqualified.

## What Mini actually runs during prefill

The resident projection panel exercises Mini’s short forward kernels.
Longer prompts use a different execution path. In
`src/engine/prefill_cursor.h`, more than 32 remaining tokens selects
a multiple of eight, capped at 2,048 and leaving at least one token.
The tail runs at up to eight rows. For example, 96 becomes 88 + 8,
whereas 16 becomes 8 + 8. This matters when choosing a comparison.

Recount CUPTI kernel and copy starts in the last `ifn_prefill` NVTX
interval of each retained Nsight Systems trace. Use kernel short names.
These are launch counts, including operations inside the range up to
the first prediction. Only the first two columns use identical input IDs.

| Trace | Mini 16 | Small 16 | Mini 96 | Small 128 |
|---|---:|---:|---:|---:|
| Evidence | minifit.v6AccN | postprof.rJkl9O | miniprof.c6XVOf | post128.fM6dAN |
| Kernels | 1,186 | 5,841 | 2,992 | 44,033 |
| Copies | 12 | 514 | 12 | 25,632 |
| Expert linear kernels | 192 | 288 | 96 wide + 96 tail | 576 |
| Local tail + wide attention (Mini) or attention state (Small) | 96 tail | 768 | 48 wide + 48 tail | 6,144 |

Mini’s attention row excludes auxiliary global split-K and merge launches.
The 16-token Small run had no expert uploads. The absolute counts
also reflect differences in model size, precision and the driver.
The 128-token trace predates the frequency tie-break change.

### Directions to reuse

- Mini runs dense GEMMs, keeps routing and sorting on device and
  consumes the sorted ranges directly. Its wide attention evaluates
  multiple queries together. Small’s BF16 linear dispatch accepts
  eight rows but the original state kernels process them individually.
- Mini’s wide MoE in `cuda/kernels_prefill.cu` stages weight and
  activation tiles asynchronously, computes up to 32 rows per expert
  tile through 512 prompt tokens and up to 128 thereafter. A short
  final tile can handle a non-power-of-two count. It fuses activation
  into gate/up and scatters weighted down results by original slot.
  Small currently groups 4/2/1 picks, splitting resident and refilled
  groups to overlap uploads. Reusing the MMA fragments alone misses
  Mini’s shared-memory pipeline and fused output handling.
- Direct instantiation is unsafe. Mini uses contiguous banks, 128
  experts and fixed offsets for 256 tiles. Small has 384 experts and
  per-slot addresses. At K=4,608 and 32 rows, Mini’s shared-memory
  formula needs 110,592 bytes for NVFP4 and 102,400 for MXFP8, above
  its 101,376-byte limit. Retile or stream scales and check the
  resource footprint. Preserve Small’s rounding and ordered reduction.

### Route replay before a grouped GEMM

Use the first 128 IDs of the code prompt from `routes.OyVOYr`.
The original four-row trace count matches `post128.fM6dAN`.
For each (layer, expert) with k selections, count floor(k/w) plus
the population count of k mod w for the current decomposition. For
masked tails count ceil(k/w). Multiply by 17,915,904 bytes per NVFP4
tile or 32,845,824 per MXFP8 tile. Count the two projections together.

| Packing | Tiles | Logical weight GiB | Picks per tile |
|---|---:|---:|---:|
| Current four | 17,736 | 336.17 | 2.77 |
| Eight with binary tails | 14,282 | 270.09 | 3.44 |
| Sixteen with masked tails | 9,117 | 172.42 | 5.39 |
| Thirty-two with masked tails | 8,363 | 157.94 | 5.88 |
| One read per distinct expert in each layer | 8,072 | 152.27 | 6.09 |

These are logical reads for a fixed routing trace. Hardware caching,
padding, dequantization, load imbalance and register pressure determine
actual speed. A 16-row masked tile merits testing before a wider tile.

### Group temporal queries without changing FP32 arithmetic

Apply the query dimension of Mini’s wide attention to Small. One
block handles each (query, head) pair. Reuse prepared KV and give
each block its own FP32 scores in shared memory, at most 4 KiB.
Every query retains its original position, causal bound and reduction
order. Use the existing per-row dispatch for one token, independent
lanes and chunks ending beyond 1,024 positions. The 128-token input
now requests 768 attention grids instead of 6,144. The convolutions
and KV normalization are still separate launches.

Core-1, `query128.W0hgr8`, same recipe as the real prompt reuse test
but use the exact FP32 profile and four-row reuse for all arms.
Rebuild the CUDA library from 540ca7f with the attention change only.
Use CUDA 13.5, sm_120a, -O3, --fmad=false and IFN_SMALL_WIDE_PROMPT.
Two idle GPUs at each admission, available host memory above 432 GiB,
some unrelated CPU activity. Six warm samples after four excluded
per process. Ranges give minimum and maximum.

| Metric | Per row | Grouped queries | Per row |
|---|---:|---:|---:|
| Prefill tok/s | 75.39 [74.77, 79.74] | 82.13 [81.37, 87.78] | 74.76 [74.25, 79.46] |
| Decode tok/s | 34.47 [34.09, 34.66] | 34.47 [34.05, 34.58] | 34.38 [33.95, 34.52] |
| Decode p95 interval ms | 29.97 | 29.81 | 29.87 |

Paired prefill ratios were 1.098 [1.083, 1.102] and 1.100
[1.096, 1.112]. Decode ratios were 1.000 [0.991, 1.011] and
1.001 [0.996, 1.012]. Bootstrap with 10,000 resamples and seed 91.
All 480 predictions and logit hashes matched the original FP32
reference. Median warm prefill uploads stayed at 12.60 GiB with
zero warm decode uploads or host misses. The state test checks a
global layer against row-at-a-time execution at positions 1016–1032,
including an eight-row tile on either side of the boundary and one
scalar continuation. This run covers single-request greedy prefill.
Multi-request performance and MTP need separate measurements.

## Pack expert operands once per range

### Resident masked tile screen

GPU 0 on core-1, CUDA 13.5, sm_120a, -O3, --fmad=false.
Use the 128-token route replay above. Each layer has 1,024 picks
in original slot order. Use 384 resident synthetic expert banks
per format with the resident panel's alternating weights. Vary
inputs across channels and tokens. Time both projections and activation
with CUDA events. Exclude sorting, final weighted sum, tiered loading
and the rest of the model. Check every slot against the four-row
dual-MMA control byte for byte before timing. Use the same FP16
operands for NVFP4 and BF16 operands for MXFP8 throughout.

The scratch kernels pack contiguous runs of up to eight or sixteen
picks for the same expert, masking stores past the end. Sixteen
uses a second accumulator fragment. Size the grids from the actual
route counts. With eight rows this yields 11,214 tiles, fewer than
the 14,282 with binary tails. With sixteen it yields 9,117.

Sweep four / eight / four / sixteen / four with three warm-ups and
ten measured sweeps per arm per format. Sum the 40 NVFP4 layer
times and eight MXFP8 layer times by repetition index. This sum is
a projection cost estimate. The two formats ran separately. Times
are median milliseconds [minimum, maximum] for each summed sweep.

| Experiment | Four | Eight masked | Four | Sixteen masked | Four |
|---|---:|---:|---:|---:|---:|
| Convert per block | 339 [337,340] | 293 [292,293] | 342 [341,342] | 437 [437,438] | 344 [343,344] |
| Prepack masked inputs | 343 [341,343] | 135 [135,136] | 345 [344,346] | 134 [134,134] | 346 [345,346] |

Both rows use the original unpacked four-row controls. The second
row changes only the masked candidates. It includes the cost of
preparing contiguous 16-bit operands and reading them as 16-byte
vectors. Control-to-eight ratios in the first sweep were 1.158
[1.158, 1.159] and 1.167 [1.167, 1.168]. The packed eight-row
candidate reached 2.531 [2.529, 2.534] and 2.548 [2.545, 2.549]
against unpacked controls (paired bootstrap, 10,000 resamples,
seed 233). These numbers combine packing and masking. Sixteen
reduced logical weight reads but lost time on NVFP4. Keep masking
in scratch until its incremental gain over packing is established.

### Isolate packing on real weights

Use the grouped-query attention from fa574ce. Keep the four-row
binary decomposition, route order, expert weights and arithmetic
profile fixed. Each 16-channel output block previously converted
its input independently. Instead pack the operands once for a
projection range and load vectors in all 288 output blocks. Stage
the gate/up input in the unused activation buffer and pack down
operands by active slot into the retired gate/up buffer. Both
ranges retain their original FP32 inputs and separate output
slots. No extra VRAM allocation. The scalar direct and resident
decode launches still convert in place. The default exact build
does not use this experiment.

Core-1, `packed128.qlVvwg`, CUDA 13.5, sm_120a. Build both arms
with `IFN_SMALL_WIDE_PROMPT`, `IFN_SMALL_MMA_UP`, `IFN_SMALL_MMA_DOWN`
and `--fmad=false`. Use the grouped-query replay recipe above with
identical prompt IDs, 16 greedy outputs, 74/80 GiB expert budgets,
8 GiB reserve per card, 352 GiB RAM cache and 61,432 MiB pinned.
Six warm samples per process after four excluded. Both GPUs were
idle on admission. Unrelated CPU work was present.

| Metric | Convert per block | Pack once | Convert per block |
|---|---:|---:|---:|
| Prefill tok/s | 92.83 [91.22, 99.97] | 100.10 [99.21, 107.36] | 91.69 [90.76, 99.58] |
| Decode tok/s | 35.75 [35.58, 35.94] | 36.03 [35.95, 36.13] | 35.71 [35.57, 35.93] |
| Decode p95 interval ms | 28.95 | 28.24 | 28.65 |
| Prefill wall ms | 1,379 | 1,279 | 1,396 |
| Projection phase ms | 295 | 182 | 297 |
| Copy calls ms | 551 | 561 | 561 |

Paired prefill ratios were 1.081 [1.074, 1.094] and 1.093
[1.083, 1.099]. Decode ratios were 1.006 [1.004, 1.012] and
1.010 [1.002, 1.014]. Bootstrap with 10,000 resamples and seed
91. Treat decode as steady. All 480 predictions and logit hashes
matched the unpacked dual-MMA reference. The numerical differences
from FP32 documented above remain. Median warm prefill uploads
were 12.48 GiB per prompt with no warm host misses or decode
uploads. Sampled GPU memory peaked at 85,702 and 89,802 MiB.
These are solo prompt results. Repeat with rotating prompts, paired
requests and MTP before considering any numerical default change.

### Retest the masked candidates against packed inputs

Repeat the resident sweep with the packed four-row control.
Aggregated medians for four / eight / four / sixteen / four were
198.34 [197.48, 198.62] / 136.47 [136.20, 136.57] / 198.86
[198.72, 199.04] / 134.76 [134.66, 134.97] / 199.34 [199.14,
199.44] ms. Eight-row ratios were 1.454 [1.451, 1.455] and
1.457 [1.457, 1.458]. Sixteen-row ratios were 1.476 [1.475,
1.476] and 1.479 [1.478, 1.480]. The scratch candidates use a
separate packing buffer and contiguous input over the full pick set.
The driver packs by slot for split refills. These results screen
the complete kernel variants, including their packing overhead.

NVFP4 took 96.68 ms at eight versus 103.80 ms at sixteen. MXFP8
took 39.76 versus 30.97 ms respectively. Eight masked rows are a
reasonable common starting point. Check eight-row binary tails again
with packing before adding a new tile descriptor.

## Masked expert tails on real weights

Use the preceding dual-MMA packing recipe on core-1 with the same
128 code tokens, 16 greedy outputs, cold process per arm, four excluded
requests and six measured repeats. Intervals after medians are observed
ranges. Use 10,000 paired bootstrap resamples with seed 91 for ratios.
Both sweeps use the exact same 4cd6cf0 four/eight-row control binary
(SHA-256 `3c135f51e9054dd22ffdb9355de0560908fc6e4c8ef570d56fdd06e066cece44`).

### Widen binary tiles

Run `packed8.9kD0wD` with `--prompt-reuse 4`, 8, 4. Each expert
tail still decomposes into four, two and one. Seven picks therefore
need three tiles. One tile covers the same group in the next test.

| Warm metric | Four | Eight | Four |
|---|---:|---:|---:|
| Prefill tok/s | 102.90 [102.50, 110.23] | 103.35 [103.04, 111.15] | 102.79 [102.63, 110.58] |
| Decode tok/s | 36.26 [36.23, 36.31] | 36.24 [36.13, 36.35] | 36.29 [36.05, 36.32] |
| Decode p95 interval ms | 27.96 | 28.01 | 28.03 |
| Projection phase ms | 181.2 | 175.7 | 181.6 |
| Tiles across ten requests | 177,330 | 142,790 | 177,330 |

Paired prefill ratios were 1.0053 [1.0043, 1.0076] and 1.0054
[1.0037, 1.0079]. The gain from width alone was small.

### Keep the tail together

Run `masked8.7Eg0co` with `--prompt-reuse 8` throughout. Replace
the middle arm with the masked build. Each sorted residency range
gets its own bounded list of (offset, active count) pairs. The
inactive MMA columns read a valid row and suppress stores. The full
and partial tiles use the same arithmetic and scatter by original
slot. The extra range storage in dual-MMA builds costs at most 64 KiB
on the host and 64 KiB on device per wide prompt workspace. Count
each block by actual occupancy. Earlier libraries still report their
power-of-two counters through the original diagnostic calls.

| Warm metric | Binary | Masked | Binary |
|---|---:|---:|---:|
| Prefill tok/s | 103.32 [103.08, 111.37] | 107.14 [106.81, 115.94] | 103.33 [103.01, 111.02] |
| Decode tok/s | 36.28 [36.26, 36.28] | 36.28 [36.22, 36.33] | 36.28 [36.25, 36.35] |
| Decode p95 interval ms | 27.99 | 27.98 | 27.99 |
| Projection phase ms | 175.9 | 132.4 | 176.0 |
| Copy calls ms | 536.8 | 537.1 | 537.1 |
| Tiles across ten requests | 142,790 | 112,150 | 142,790 |

Paired prefill ratios were 1.0373 [1.0363, 1.0437] and 1.0382
[1.0349, 1.0441]. Decode ratios were 1.0002 [0.9995, 1.0009] and
1.0004 [0.9985, 1.0010]. For active widths one through eight the
counts were 27,130 / 16,170 / 10,650 / 7,870 / 6,640 / 4,950 /
4,200 / 34,540. The weighted total equals all 491,520 expert picks.

Both sweeps matched the retained dual-MMA reference on all 960
predictions and logit hashes. Each arm had 12.48 GiB median warm
prefill uploads, zero decode uploads and no warm host cache misses.
These are solo results on one repeated prompt. They do not measure
throughput under concurrent admission, cold starts or MTP. The
experimental profile still differs numerically from FP32.

Final follow-up `check8.1WC1xq` explicitly retained one-row dispatch
for scalar split refills and cleared the previous prompt’s tile metadata.
The final build matched 160 more predictions and hashes with identical
occupancy counts. Standalone warm medians were 104.26 [104.03, 112.96]
prefill and 35.80 [35.63, 36.24] decode tok/s, 28.51 ms p95 interval.
This separate check had no neighboring controls. The 1,023-row CUDA
route suite passed with reuse 1, 4 and 8. The late-refill test compares
9–16 rows against direct expert evaluation for both weight formats,
exercising all eight possible occupancies after a full tile.

## Pin the sources of warm expert reloads

Mini's resident expert banks avoid host refills. For Small on core-1,
a separate allocation trace (`tracepin.dce37H`, six generations)
located every prompt miss on requests five and six in layers 19–23
and 45–47. The first-fit policy had pinned earlier layers. At the
measured 53.6 GiB/s link rate, 12.48 GiB of serial transfers would
take about 233 ms, against the previous 537 ms in copy calls.

Test the final five layers of each stage with the qualification
driver's optional `--pin-layers 19 20 21 22 23 43 44 45 46 47`.
This filters eligible RAM allocations by absolute model layer.
First-fit, delay, eviction and byte limits still apply. The split
pipeline uses independent host budgets. Omit the option for the
existing unrestricted policy.

Evidence `layerpin.8Ysv3l` on both RTX PRO 6000 Max-Q GPUs, layer cut
24, 74 + 80 GiB expert VRAM, 8 GiB reserve per card, 352 GiB host
cache with at most 61,432 MiB pinned. Same masked dual-MMA binary
(SHA-256 `70957bdc14af8c865edc057420c3255c65cb0d7fbb8d2ecc0311a085de34f534`)
and eight-row configuration as `check8.1WC1xq` throughout. Each fresh
process repeated the 128-token code prompt ten times with 16 greedy
outputs. Use the last six runs, with 15 post-first decode intervals
each. No tracing in the timed processes.

| Metric | First fit | Layer filter | First fit |
|---|---:|---:|---:|
| Warm prefill tok/s median [range] | 102.77 [100.81, 112.75] | 141.61 [129.15, 144.98] | 105.13 [104.12, 113.44] |
| Warm decode tok/s median [range] | 35.83 [35.75, 36.24] | 36.08 [35.60, 36.21] | 36.04 [35.68, 36.29] |
| Decode p95 interval ms | 28.99 | 28.47 | 28.32 |
| Median copy call time ms | 565.0 | 244.8 | 553.8 |
| Median projection time ms | 132.6 | 132.0 | 132.4 |
| Median prompt uploads GiB | 12.48 | 12.44 | 12.48 |
| Peak pinned GiB | 59.98 | 42.86 | 59.98 |
| First prefill seconds, one observation | 24.15 | 21.45 | 23.78 |

Paired prefill ratios against adjacent controls were 1.3780
[1.2414, 1.4035] and 1.3509 [1.2293, 1.3600]. Decode ratios were
1.0037 [0.9945, 1.0117] and 1.0014 [0.9907, 1.0070]. Intervals
use 10,000 paired bootstrap resamples, seed 91. All 480 predictions
and logit hashes matched the retained dual-MMA reference. Each arm
accounted for 491,520 expert selections in 112,150 tiles. No warm
host misses or decode uploads occurred.

The filter covered 93.25% of warm upload bytes, up from zero. The
last request still moved 4.69 GiB from pageable sources on GPU 1.
The observed placement depends on input, cache history and stage
split. Keep this a diagnostic control pending turnover, paired and
MTP measurements. This experiment does not establish FP32 parity.

## Wider dense attention projections

Mini uses a dedicated prompt GEMM. Small was splitting attention into
eight positions per host callback, each ending in a CUDA stream sync.
Even a wider callback alone would still split the shared BF16 dispatcher
into groups of eight. Each warp there accumulates one output channel.
For 128 positions the large 6,144 × 4,608 BF16 query projection
logically reads 54 MiB sixteen times. At 1,792 GB/s that would cost
506 µs if each read reached VRAM. A sixteen-position tile halves those
logical reads. L2 reuse and arithmetic affect the actual time.

Keep Mini unchanged. For Small's optional CUDA qualification build,
give a warp four adjacent output channels and sixteen prompt positions.
Read each activation vector once for four dot products. Match the
original lane assignment, BF16 conversion, FP32 inputs, ordered FMAs
and warp reduction. Send the remaining 0–15 positions to the existing
dispatcher. Decode, verification and independent request pairs never
enter the new kernel. The expert arithmetic is a separate choice.

### Projection screen on core-1

For 128 positions rotate six device matrices with identical signed
synthetic BF16 data. Compare the entire output bytewise with the
existing dispatcher. Time 18 projections per CUDA event interval,
dropping two warm rounds and retaining seven, with controls on each
side in every round. The eight alternatives (output channels × prompt
positions per warp) were 1×16, 1×32, 2×8, 2×16, 4×8, 4×16, 8×4 and
8×8. All matched. The chosen 4×16 was close to 8×8 for the largest
matrices and also covers 48-row outputs without padding.

| Output × input | Existing µs [range] | 4×16 µs [range] |
|---|---:|---:|
| 6,144 × 4,608 | 758.94 [734.25, 763.03] | 294.28 [289.82, 294.95] |
| 4,608 × 6,144 | 766.50 [764.52, 768.71] | 307.92 [307.25, 308.26] |
| 1,024 × 4,608 | 271.29 [271.07, 271.89] | 50.99 [50.71, 52.67] |
| 768 × 4,608 | 262.90 [262.73, 263.30] | 41.10 [40.93, 41.22] |

These are shape comparisons. Model runs also include transfers, KV
updates and other kernels. The first compilation using `-arch=sm_120a`
emitted a generic target that rejected the imported FP4 instructions.
Use the explicit compute_120a to sm_120a code generation pair.

### Committed attention window

Repeat the layer-filtered code prompt protocol above. Keep the 128-row
expert sweep and four-row verifier. Change only the attention profile.
Each cell gives median warm prefill / decode tok/s, excluding the first
four of ten requests per fresh process.

| Evidence | First | Middle | Last |
|---|---:|---:|---:|
| `densetile.6AKvMS`, 8 / 128 / 8 | 144.32 / 36.33 | 162.99 / 34.89 | 144.35 / 36.31 |
| `denseflip.6v9Xqa`, 128 / 8 / 128 | 163.65 / 35.21 | 144.02 / 36.35 | 165.70 / 35.85 |
| `dense32.xjiE2m`, 8 / 32 / 8 | 143.17 / 36.26 | 167.24 / 36.27 | 144.17 / 36.32 |

Reject 128. Its paired decode ratios were 0.961 and 0.962 against the
adjacent controls. Changing run order still produced slower decode in
both wide arms. The wide kernel does not launch on a scalar step.
The source of the intermittent slowdown after a long prefill is open.

Keep 32 opt-in. The median paired prefill ratios were 1.1665
[1.1126, 1.1743] and 1.1588 [1.1071, 1.1640]. Decode ratios were
0.9997 [0.9902, 1.0062] and 0.9975 [0.9923, 1.0001] with the same
paired bootstrap method. Decode p95 intervals were 27.96 / 28.10 /
27.84 ms. Warm prefill ranged from 140.20 to 169.41 tok/s on the
candidate, and decode from 35.75 to 36.37. Median prefill time fell
from 894 / 888 ms to 765 ms at identical median upload volume
(12.44 GiB), copy time (245 ms) and expert projection time (132 ms).
All nine arms matched the retained dual-MMA reference on all 1,440
predictions and logit digests. No warm decode uploads or host misses.

To reproduce, add `-DIFN_SMALL_WIDE_DENSE` to **both** the host
and CUDA Small probe builds. The flag is independent of
`IFN_SMALL_WIDE_PROMPT` and the experimental expert MMA flags.
Additional scratch per active lane is 1.27 MiB on the host and
2.70 MiB per device sequence. Use the existing 128-position host
prompt limit for the scheduler fixture. Use the same build option
when running its CUDA counterpart.

```sh
python3 -B test/inkling2_small_prefill_test.py "$WORK/small-text.so" --wide-dense
python3 -B test/inkling2_small_cuda_state.py "$WORK/small-cuda.so" --wide-dense
```

### FP32 experts and independent requests

Rebuild the 32-position candidate without either expert MMA macro.
CUDA state tests covered causal masking, convolution history, a
17-position tail, full tiles and rejecting 33 positions. Both host
scheduler builds passed the tap, failure and ordering checks. The
route test passed on layers 0 and 40, including split refill failure.

`exactmtp.MzgH4f` repeated the `postmtp.XXllEO` 16-input, 16-output
code case. All sixteen greedy requests matched the retained FP32
tokens and logit hashes. In a separate process, width-two MTP with
draft prefix matched those 256 predictions and digests, accepting
six proposals per request. Median decode for the final twelve runs
was 426 ms [425, 427] versus 386 ms greedy. Keep greedy as the
performance control. MTP does not accelerate this case.

`exactpair.fixHuU` repeated the two 16-token prompts from
`tile8.dyPtWM/control` with FP32 experts, chained decode, four-row
expert reuse and 12 overlapping cohorts per arm. All 1,152 output
tokens and logit hashes matched the independent solo control. Use
the final eight cohorts per process. Phase rates count aggregate
useful tokens divided by elapsed phase time.

| Warm metric | 8 | 32 | 8 |
|---|---:|---:|---:|
| Prefill tok/s | 132.74 [132.18, 134.70] | 140.07 [138.97, 143.82] | 132.04 [131.45, 132.52] |
| Decode tok/s | 59.38 [57.74, 60.70] | 58.10 [57.63, 61.45] | 57.90 [57.58, 59.44] |
| End-to-end output tok/s | 42.95 | 42.91 | 42.07 |
| Median TTFT per lane ms | 155 / 241 | 147 / 228 | 156 / 242 |
| Token interval p95 ms | 44.38 | 44.40 | 44.54 |

Paired prefill ratios were 1.0555 [1.0399, 1.0569] and 1.0576
[1.0572, 1.0642]. Decode ratios were 0.9881 [0.9646, 1.0110] and
1.0013 [0.9874, 1.0415]. No reliable paired decode or overall
throughput gain. The first paired request still required 35–38 s.
These short repeated inputs do not qualify rotating prompts,
long contexts or a production serving policy.

## Group temporal convolution and KV preparation

At 128 prompt positions over 48 layers the wide projection profile
still issued five state kernels per position per layer. Mini keeps
a short rolling convolution per channel. Small needs six retained
positions to reconstruct three lags after up to three speculative
rejections. In the Small qualification driver, add
`-DIFN_SMALL_GROUP_STATE` to the CUDA build. Each channel advances
in order and writes only the final six positions into its own ring.
Static filters keep oldest-first accumulation. Dynamic filters use
the current row's taps in newest-first order. KV normalization runs
one block per input position after both convolutions. A grouped
tile must fit contiguous KV slots. Independent decode lanes keep
separate launches, cursors and histories.

The CUDA state fixture now rejects a four-row rewind and exercises
a three-row rewind after filling the ring several times. Replay with
changed inputs must agree with a separate scalar lane, including the
oldest retained tap. Run the existing state test with `--wide-dense`
for a 32-position tile. Its default fixture uses eight positions.

### Device trace

On core-1 run the layer-filtered dual-MMA recipe with 32-position
attention and six generations. Profile CUDA with Nsight Systems,
sampling and CPU context switches disabled. The two captures have
no NVTX ranges. Bound the last prefill from the first of its 1,408
dense tile kernels to the end of the next vocabulary projection
(grid X above 40,000). This excludes initial input processing.
The 47.46 ms of state kernels and 13.72 ms of gaps between adjacent
same-kind state launches put the direct opportunity at about 61 ms
before paying for the grouped replacements.

| Last prefill interval | `profkv.jA6Nb0` | `profafter.vu3m7c` |
|---|---:|---:|
| Convolution launches | 24,576 | 624 |
| KV preparation launches | 6,144 | 192 |
| Convolution GPU ms | 20.69 | 5.90 |
| KV preparation GPU ms | 26.77 | 0.90 |
| Union of kernel intervals ms | 296.86 | 255.35 |
| Copy intervals outside kernels ms | 237.24 | 236.97 |
| Neither kernels nor copies ms | 242.30 | 248.14 |
| Traced interval ms | 776.40 | 740.45 |

The 624 convolution launches comprise K, V and attention post across
four tiles plus one MLP post per layer. In the grouped trace, gaps
from 32-row attention downloads to the next attention or full MLP
upload total 59.06 + 55.38 ms. Another 38.71 ms falls between
128-row MLP downloads and 32-row attention uploads. These are elapsed
gaps across both devices. CPU work, Python transitions, copies being
submitted and synchronization need separate attribution before
selecting the next optimization.

### FP32 expert checks

`groupmtp.sq8wqk` reproduced all 256 tokens and logit hashes from
`exactmtp.MzgH4f` in greedy and independent MTP runs. With six accepted
proposals per request, MTP decode took 424 ms [423, 426] versus
388 ms [387, 388] greedy over the last twelve runs. No change to
the speculation policy.

`grouppair.P4QNxt` uses the same FP32 expert pipeline protocol as
`exactpair.fixHuU` with 32-position attention in all arms. Compare
the final eight of twelve two-request cohorts per arm. All 1,152
tokens and logit hashes matched the independent solo references.
Aggregate rates divide phase tokens by elapsed phase wall time.

| Warm metric | Previous | Grouped | Previous |
|---|---:|---:|---:|
| Prefill tok/s | 139.62 [137.91, 141.44] | 146.80 [144.69, 149.59] | 139.72 [139.10, 141.39] |
| Decode tok/s | 57.94 [57.72, 60.24] | 59.86 [57.42, 61.10] | 58.47 [57.34, 61.20] |
| End-to-end output tok/s | 42.80 | 44.48 | 43.09 |
| Median TTFT per lane ms | 147 / 229 | 140 / 218 | 147 / 229 |
| Token interval p95 ms | 44.57 | 43.91 | 44.41 |

Paired prefill ratios were 1.0471 [1.0389, 1.0736] and 1.0502
[1.0330, 1.0607]. Decode ratios were 1.0181 [0.9977, 1.0334] and
0.9999 [0.9965, 1.0296]. The paired end-to-end ratios were 1.0302
[1.0091, 1.0388] and 1.0150 [1.0073, 1.0420]. No reliable decode gain.

### Solo dual-MMA check

Keep the 128-input, 16-output layer-filtered configuration from
`dense32.xjiE2m` with 32-position attention throughout. Only the
grouped build changes. Exclude `groupkv.teTfVO` from timing because
a separate CPU workload started during the candidate. A repeat
`groupidle.uDDRYh` gave 165.89 / 178.96 / 163.09 warm prefill tok/s
but background activity appeared during the first control. Both
sweeps passed the prediction and logit comparisons. Repeat again
with host activity recorded every two seconds.

`groupagain.ZNVwWN` had no competing Java process in any of 66
samples. Use the final six of ten generations per fresh process.
The grouped CUDA binary SHA-256 was
`37803e100f0afcac244da78ef83e92e60d914ab6e218a716032993ca84e1ca11`.

| Warm metric | Previous | Grouped | Previous |
|---|---:|---:|---:|
| Prefill tok/s | 167.23 [151.64, 169.57] | 178.65 [160.22, 180.51] | 167.21 [151.81, 169.84] |
| Decode tok/s | 36.34 [36.16, 36.36] | 36.08 [34.90, 36.25] | 36.33 [36.13, 36.39] |
| Decode interval p95 ms | 27.86 | 28.07 | 27.89 |
| Prefill time ms | 765.4 | 716.5 | 765.5 |
| Expert copy calls ms | 244.6 | 244.6 | 244.6 |

Paired prefill ratios were 1.0655 [1.0577, 1.0704] and 1.0629
[1.0581, 1.0938]. Decode ratios were 0.9930 [0.9752, 0.9998] and
0.9928 [0.9777, 0.9974]. These and the pipeline intervals above
use the same 10,000 paired bootstrap resamples, seed 91. All three
arms uploaded 12.44 GiB median in warm prefill, zero in decode and
had no warm RAM misses. Every arm accounted for 491,520 expert
selections. All 480 predictions and logit hashes matched the retained
dual-MMA reference. The small solo decode regression warrants keeping
this opt-in while separating prompt launches from the scalar path.
This only measures repeated inputs. Neither trace nor sweep qualifies
unseen prompts, longer contexts or a deployment default.

## Host preparation and output placement on core-1

Mini keeps prompt activations on the GPU between projections. Small's
qualification driver returns to CPU depth mixing and normalization
between callbacks. In a separate instrumented build, time these calls
with OpenMP wall clocks over the two sequential stages, using the same
128-token prompt and 16 outputs as the grouped state experiment.

In the last six of ten generations of `hostgap.tuz9ws`, attention
input preparation took 70.67 ms median [69.79, 72.01], MLP input
preparation 45.99 ms [45.23, 46.89], residual updates 7.85 ms
[7.69, 8.45] and layer loading 0.15 ms [0.15, 0.18]. The synchronous
attention and MoE callbacks took 122.18 and 459.73 ms respectively.
Stage time was 706.93 ms [696.66, 784.92]. These timings include
waits inside calls. They cannot be added to GPU trace durations.

For `host8.gsxvEJ` remove the timers and raise the OpenMP row team
ceiling to eight (rebuild the parallel host with
`-DIFN_SMALL_ROW_LIMIT=8`, default four). Vary only `OMP_NUM_THREADS`
on cores 16–23, with dynamic teams disabled and passive waits. Each
pipeline owner can create a team, so size for both when running pairs.
Keep the grouped CUDA binary, expert budgets 74/80 GiB and 8 GiB
reserve per card. As above, take the last six of ten per fresh process.

| Warm metric | Four | Eight | Four |
|---|---:|---:|---:|
| Prefill tok/s | 178.78 [161.39, 182.11] | 191.37 [170.95, 192.82] | 179.10 [161.25, 182.33] |
| Decode tok/s | 36.17 [36.08, 36.23] | 35.81 [35.42, 36.16] | 36.03 [36.02, 36.12] |
| Decode interval p95 ms | 27.91 | 29.06 | 28.06 |

Paired prefill ratios were 1.0673 [1.0511, 1.0778] and 1.0671
[1.0528, 1.0746]. Decode ratios were 0.9915 [0.9822, 0.9978] and
0.9941 [0.9864, 0.9998]. Eight workers help the prompt at a small
cost to decode. All arms still uploaded 12.44 GiB median in warm
prefill and zero during warm decode.

### Output placement control

`head123.cQhxAR` uses eight workers, expert budgets 79/83 GiB and
a 4 GiB per-device reserve in all arms. The intervening change is
`--head-on-first`, which moves the 1.72 GiB BF16 output matrix from
GPU 1 to GPU 0. The final normalized vector is already on the host.
Keep this switch exclusive to solo two-device generation. Pipeline
ownership and MTP are unchanged. Exclude the earlier
`head123.V1StLz` timing because the final control overlapped a test.

| Warm metric | Last GPU | First GPU | Last GPU |
|---|---:|---:|---:|
| Prefill tok/s | 290.88 [284.36, 295.82] | 317.14 [312.72, 318.42] | 295.54 [288.08, 296.97] |
| Decode tok/s | 36.07 [34.91, 36.16] | 36.13 [35.81, 36.16] | 36.16 [36.11, 36.21] |
| Median prompt expert uploads GiB | 1.84 | 0 | 1.84 |

Paired ratios for prefill were 1.0928 [1.0686, 1.1041] and 1.0745
[1.0614, 1.0913]. Decode gave 1.0022 [0.9927, 1.0200] and 0.9989
[0.9912, 1.0011]. Both experiments above use the preceding paired
bootstrap protocol and include the first prediction in prefill time.
All 960 predictions across the two retained experiments matched the
dual-MMA control with identical per-generation logit hashes. The budget
change between experiments is substantial. Head placement alone
accounts for the within-table difference only. A different prompt can
exceed both budgets. See the [prefill audit](inkling2-small-prefill.md).

## GPU failure and retirement contract

The experimental driver owns a single process lifetime. Each device commits
its history before the host seals the target and publishes accepted scores.
An error after any device advances can leave different committed positions.
Ordinary draft rejection is recoverable through the checked rewind operation.
A failed rewind, native execution error, device loss, partial commit or failed
teardown is terminal for this worker. Propagate the error, stop admission
and publication, unwind owned resources and exit the process. Never retry
on its lanes, cache, pinned buffers or streams. A caller must reject an
incomplete run even if an earlier step produced valid output.

Before persistent serving, require per-request terminal errors, isolation of
unaffected workers, retirement after proven completion, and process replacement
when completion cannot be proved. Inject device loss during copies, failures
of each stage and host commit, synchronization and cleanup failures under load.
Verify that no stale result can publish and no slot can be reused after failure.
The standalone Python failure tests cover the driver boundary only.

## S-V5 singleton transition experiment

[Matched text and image trials](small-vision-contract.md#s-v5-transition-and-quality-measurements)
reproduced expert reloads in both prefill and decode on the first text
probe after either prompt. The 512-cell logo produced more reloads than
the length-matched route list. Production scheduling and kernels remain
unchanged. The paired throughput pilot was outside this experiment.

## S-V6 singleton retention experiment

[Expert residency snapshots](small-vision-contract.md#s-v6-expert-retention)
showed that the preceding prefill displaced most of the text probe's
missing experts. The six workload arms kept production policy and
budgets fixed. Further evaluation needs unrelated follow-up requests
and accounting for the cost of the preceding prefill.

## S-V7 singleton retention policy

[The fixed-capacity comparison](small-vision-retention.md) tested a
decayed resident expert score during long prefill. All three combined
workloads improved against both controls with identical greedy IDs
and routing sets. Keep this policy in diagnostic builds pending
independent replication, wider inputs and full-context qualification.

## S-V8 held-out singleton replication

[Chart and full-window results](small-vision-retention.md#s-v8-result)
showed matching output and routing but a median chart decode slowdown
of 18–33% across comparisons. Keep the existing default. The diagnostic
retention policy failed the phase regression gate.

## S-V9 decode displacement

[Offline trace analysis](small-vision-retention.md#s-v9-decode-displacement)
attributed 91.7% of the extra chart decode uploads to experts missing
at prefill exit. Many primer entries unused by the chart were needed by
the next essay. Keep the default policy and test any change in isolation.

## S-V10 inherited score cap

[The capped diagnostic](small-vision-retention.md#s-v10-results) preserved
the text follow-up gains but left chart decode 18–19% slower than default
in the paired medians. Keep the existing policy. All 490 requests matched
across builds and both five-worker comparisons completed under the guards.

## S-V11 offline cache replay

[Ordered expert replay](small-vision-retention.md#s-v11-results) matched
4,536 HTTP forward calls per native policy. Giving no inherited credit
to experts absent from the prompt brought chart decode within 38 uploads
of default across 12 trials. Keep the default until native comparisons
resolve the two charts with more than 5% extra decode payload.

## S-V12 native zero cap

[Native timing](small-vision-retention.md#s-v12-results) confirmed the
S-V11 transfer forecast. Follow-up prefill improved enough to shorten
all measured pairs. Chart 1 and chart 3 decoded more slowly in every
extra trial against both controls, exceeding the median regression
limit. Keep zero cap diagnostic and the production default unchanged.

## S-V13 selective inheritance

[Offline replay](small-vision-retention.md#s-v13-selective-inheritance)
identified zero-seed experts occupying slots needed at chart decode.
Requiring four prompt picks for inherited credit reduced predicted
chart decode uploads from 3,760 to 3,404 across 12 trials. Full-window
decode payload increased 1.17%. Keep the default pending matched native
timings, quality checks and independent image fixtures.

## S-V14 native four-use minimum

[Guarded timing](small-vision-retention.md#s-v14-results) confirmed
the predicted 3,404 chart decode uploads. Median request pairs were
0.93–4.36% faster across eight workloads and two controls. All 456
requests passed. Chart 6 decoded more slowly on its single trial, and
chart 3 timings varied. Keep the default until independent replication.

## S-V15 native replication

[Fresh S-V14 controls](small-vision-retention.md#s-v15-results)
confirmed faster pairs on all 66 matched trials with exact greedy
agreement across 618 requests. Full-window prefill improved 6.46–6.66%
and decode slowed 0.19–0.56%. Keep four uses diagnostic pending wider
quality and sustained stability checks.

## S-V16 stability and visual answers

[Two mixed passes and a separate prompt comparison](small-vision-retention.md#s-v16-mixed-workload-and-answer-quality)
showed exact output parity between policies and 3.51–3.63% faster
median cycles with four uses. Half-context decode increased 0.66–1.01%.
Both policies failed the same strict visual answer checks even with a
larger token budget. Keep the default and investigate answer formatting.

## S-V17 image answer channels

[Offline prompt and channel replay](small-vision-retention.md#s-v17-image-answer-channels)
matched the pinned template and native rendering across S-V16. Thirteen
extended-budget misses contained two text sections. None had explicit
thinking markers. Preserve all text parts and keep the exact-answer
gate. Test prompt wording separately before changing serving behavior.

## S-V18 prompt comparison

[Three formulations](small-vision-retention.md#s-v18-prompt-comparison)
scored 22/36, 31/36 and 16/36. A separate task-specific comparison
passed all 72 cases per worker with the same strict scoring and
16-token limit. The new layouts still cover only three synthetic
tasks. Keep the four-use policy diagnostic.

## S-V19 real photographs

[All three workers](small-vision-retention.md#s-v19-results) scored
60/60 on direct photo prompts and 47/60 with padding to 1,024 positions.
Twelve responses ran out of tokens and one gave the wrong label.
Four uses reduced median paired forward time by 1.06–2.27% directly
and 2.63–3.85% with padding. Keep the default while investigating the
shared failures.

## S-V20 retention decision

[Increasing the photo output limit to 256](small-vision-retention.md#s-v20-photo-answer-budget)
recovered ten padded answers. Both policies scored 60/60 direct and
57/60 padded. Four uses improved padded pair time against both controls
but effectively tied the second direct control. Close the experiment
with the standard cache policy unchanged.
