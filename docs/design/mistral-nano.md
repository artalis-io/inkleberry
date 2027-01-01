# Mistral 5 Nano experimental text decoder

**Independent numerical acceptance remains open.** Nano is an opt-in
qualification build for the pinned NemoChonk Nano preview. The source
archive includes the implementation and its tests so that `make check`
can run synthetic CPU checks. Native Nano execution requires explicit
qualification targets and external weights. The installed SDK, runtime
and server expose no Nano provider or model selector.

The [connected decoder](nano-port.md#m5-connected-device-control)
runs ordinary greedy text through all 40 mixers. The
[Track A checkpoint](nano-125.md#track-a-checkpoint) at `d54cbf3`
measured 159.25 ordinary tokens/s with fixed-grid parity graphs
on one RTX PRO 6000 Blackwell Max-Q with
a 35-token prompt and 31 generated tokens. The vector profile
reproduced its frozen traces at all 36 teacher-forced positions and
passed the 4096- and 8064-token retrieval fixtures. These two examples
do not qualify the full 8192-token admission limit.

The [independent comparison](nano-precision.md#three-connected-reference-comparisons)
matched greedy predictions at 29 of 36 positions for vector and 31 of
36 for ordered. Both profiles failed the strict comparisons. The
fifth prediction still differs between profiles. The current evidence
supports experimental regression testing only.

## Checkpoint evidence

The [preview revision](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
contains four consolidated safetensors shards. [Pins](../../config/mistral-nano-pins.json)
record file sizes and SHA-256 digests. The complete shard digests come from
the publisher's LFS metadata. The initial inventory used only metadata and headers.
On 27 December 2026 the full private checkpoint passed all nine file
digests and the mapped native gate. See the [M4d measurements](nano-port.md#m4d-results)
for what the real-weight tests cover.

The [offline inventory](../../tools/mistral_inventory.py) reconciled every
index key against its owning shard, shape, physical dtype and contiguous
extent. There were 60,861 tensors and 112 distinct name-pattern, dtype and
shape combinations. The grouping below assigns `mtp_*` to speculation and
the vision encoder, projector norm, patch merger and vision-language adapter
to vision. Everything else counts toward text.

| Group | Stored tensor bytes |
| --- | ---: |
| Text | 58,066,149,822 |
| Vision | 3,339,231,232 |
| MTP | 1,878,470,656 |
| Total | 63,283,851,710 |

The text payload alone is about 54.08 GiB. Plan device memory separately
for repacking, live conversion buffers, recurrent state, indexed KV, logits,
scratch and runtime reserves. The published maximum of 1,048,576 positions
does not establish an achievable context on this hardware.

## Model-owned execution

Compare the [parameters](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/params.json)
with the pinned upstream [schedule parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/common/layer_pattern.py)
and [NVIDIA model](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py).
The reference was inspected statically. Pin its runtime dependencies and
confirm the selected implementation before generating comparison vectors.

- The 72 checkpoint sublayers form 40 mixer blocks. There are 32 Gated
  DeltaProduct mixers and eight sparse attention mixers. Four dense and
  28 MoE sublayers attach to the preceding mixer. Eight mixers have no
  feed-forward sublayer. Keep sublayer and block indices distinct.
- Width is 3,072 with three residual streams. GDP uses 24 heads, query/key
  width 128, value width 64, four-tap convolutions and three Householder
  transformations. It needs separate recurrent and convolution histories.
  Sparse MQA uses 16 query heads, one KV head, width 256 and an indexer
  selecting up to 2,048 positions. Record indexer state separately.
- Each MoE has 512 routed experts, top ten and one shared expert. Preserve
  the 768-wide latent projection, normalized sigmoid routing, selection
  bias, routed scale 3.16 and shortcut ordering. Check these per stage
  against the reference before combining operators.
- Routed MXFP4 weights and scales are physically U8. Each text expert has
  W1 [4096,384] with scale [4096,24] and W2 [768,2048] with scale [768,128].
  Other tensors include BF16 projections with companion scales and F32
  values. A dtype alone cannot select a decoder. Match unpacking, scaling,
  FP8 conversion and activation rounding before testing fused arithmetic.
  Preserve clamped squared ReLU, RMS normalization and FP32 output logits.

## Input and output contract

Tekken v15 has 261,144 vocabulary entries and 1,000 special slots. Its
262,144 IDs include BOS 1, EOS 2, instruction delimiters 3/4, thinking
34/35 and settings 36/37. Token IDs alone cannot establish chat semantics.
Use a dedicated family adapter for tokenization, chat rendering and counting.
Verify exact IDs for multilingual text, whitespace, special-token literals,
settings and conversation history. Compare incremental decode at UTF-8
boundaries, reasoning channel changes, stop handling and terminal usage.
Keep tools, images and speculative execution disabled until separately tested.

## Reproduce the inventory

Use a private directory outside the checkout. Obtain the five non-shard files
listed in the pins from the exact revision. For each shard save only bytes
0 through `header_bytes - 1` inclusive as `<shard filename>.header`.
The following example uses curl with bounded responses from the pinned repo.
The default mode reads only those files. Neither mode initializes a GPU.

```sh
set -eu
mkdir -p "$OUT"
python3 - "$OUT" <<'PY'
import json, pathlib, subprocess, sys
pins = json.loads(pathlib.Path("config/mistral-nano-pins.json").read_text())
base = "https://huggingface.co/{repository}/resolve/{revision}/".format(**pins)
for name, spec in pins["files"].items():
    url = base + name
    size = spec.get("header_bytes", spec["bytes"])
    args = ["curl", "-fsSL", "--max-filesize", str(size)]
    if "header_bytes" in spec:
        args += ["--range", f"0-{size-1}"]
        name += ".header"
    subprocess.run(args + [url, "-o", str(pathlib.Path(sys.argv[1]) / name)], check=True)
PY
python3 tools/mistral_inventory.py "$OUT" > "$OUT/inventory.json"
```

## M1 offline preflight

The [physical layout](../../tools/mistral_layout.py) enumerates keys,
storage types and shapes independently of the checkpoint index. The
72 schedule positions use two different conventions for feed-forward
weights. Dense sublayers keep their own indices (1, 3, 69 and 71).
Each routed sublayer shares the preceding mixer index. For example,
the sparse mixer at position 5 and the routed sublayer at position 6
both use `layers.5`. The four headers matched all 60,861 roles, including
the vision and MTP tensors excluded from text execution.

To check a local full checkpoint, put the five pinned metadata files
and four complete shards in the same private directory. Keep all files
immutable throughout the check. The tool hashes each shard in bounded
chunks, checks its embedded header and ignores any sidecar headers.

```sh
python3 -B tools/mistral_inventory.py --full "$CHECKPOINT"
```

Only a successful full run reports `full_shards_verified` as true.
The [CPU regression tests](../../test/mistral_preflight.py) exercise
payload verification with synthetic files. Header verification alone
cannot establish the identity of the weights.

## Native qualification

Run `make nano-check ordered-shard-check` for synthetic coverage.
With an immutable local checkpoint on a qualified host, run
`.build/nano-checkpoint "$CHECKPOINT"` for native digest admission.
For the three isolated real-weight comparisons run
`make nano-real-check NANO_CHECKPOINT="$CHECKPOINT"` on Linux with NumPy.
The [connected run](nano-port.md#connected-cpu-lane) adds two complete
token steps and a separate single-turn chat probe. Its higher-precision
numerical gate remains open. The separate `.build/nano-mixer --checkpoint "$CHECKPOINT"` verifies
the same files again and emits a layer-zero diagnostic trace on synthetic
normalized inputs. It does not tokenize, run a whole block or verify the
trace against Mistral. See the [integration record](nano-port.md)
for reference methods, gaps and next gates.

## License scope

Review the [pinned license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md)
before expanding scope. Section 1 covers notice retention. Section 2 sets
commercial licensing conditions for model-as-a-service businesses and an
affiliate-inclusive revenue threshold. Section 3 describes an exception
for temporary internal testing, evaluation or benchmarking without
third-party access. Confirm applicability before any deployment or
redistribution. Keep upstream artifacts external to Inkleberry packages.
