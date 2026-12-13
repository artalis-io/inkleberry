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
