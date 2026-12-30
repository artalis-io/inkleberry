# Source and dependency provenance

The project license is Apache-2.0; [LICENSE](LICENSE) and [NOTICE](NOTICE) retain
upstream terms and attribution. This inventory applies to the maintained library and generated distributions.

| Material | Source | Treatment |
|---|---|---|
| Retained CUDA kernels/bridge | tensorfish/squid5090 `d10c0abb2c8990be81c08ba84c66a8333a691b33` | CUDA identifiers adapted to the project namespace; reversing `config/native-namespace.json` and reviewed host-only error adapters in `config/native-host-adaptations.json` and platform hooks in `config/native-platform-adaptations.json` reproduces every original hash in `UPSTREAM.json`. Retired host implementation removed; Apache-2.0 and existing NOTICE chain |
| `src/model/safetensors.c` | Translation/rework of pinned `src/safetensors.zig` | Apache-2.0; original author and changes identified in file header |
| `src/cuda_abi.h`, `test/cuda_abi_c.c`, `test/cuda_abi_probe.cu` | Generated from `abi/cuda.json`; initial declarations derived from pinned `src/cuda.zig`, compared against actual CUDA bridge | Apache-2.0; generated attribution and exact-byte CI verification |
| `.clang-format` | artalis-io/jev-bush `85fd51f8c99b1b8b7ea26d33e02413e681a9271d` | Copied formatting policy, 0BSD |
| Makefile/API/error/testing conventions | Same Jev Bush revision | Adapted engineering patterns; no Jev model/numerical engine imported |
| `src/model/tokenizer.c`, `src/model/tokenizer_load.c` | Translation/rework of pinned `src/tokenizer.zig` | Apache-2.0; original author, changed validation/ownership and preserved lexer/merge behavior identified |
| `src/model/inkling.c` | Architecture/role binding derived from pinned `src/weights.zig` and `src/constants.zig` | Apache-2.0; layout validation only, no packing math replacement |
| `src/model/tokenizer_profile.h` | Public Inkling ByteLevel configuration | Supported-profile schema only; no vocabulary, merges or model bytes embedded |
| `src/core/json.c` | Extracted first-port JSON primitives plus strict configuration comparison | Apache-2.0; reused across checkpoint and tokenizer readers |
| MXFP8 GEMV in [cuda/spark_mxfp8.cuh](cuda/spark_mxfp8.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_fp8.cuh#L46-L146) | MIT grant included in the header. Single-vector FP32 accumulation, ordinary vector loads and explicit E8M0 endpoints. Qualification only. |
| MXFP8 projection in [cuda/mxfp8_project.cuh](cuda/mxfp8_project.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_fp8.cuh#L46-L146) | Further adaptation of the pinned MXFP8 GEMV for one or two rows per warp and BF16 writeback. The projection and residual experiment share the same device dot function including lane-zero rounding. The two-input diagnostic reuses each decoded group for two independent FP32 sums. MIT grant retained in the header. Qualification only. |
| BF16 GEMV in [cuda/spark_bf16.cuh](cuda/spark_bf16.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_fp8.cuh#L1145-L1211) | MIT grant included in the header. Single-vector FMA and XOR reduction adapted to FP32 input. Qualification only. |
| Bitonic selection in [cuda/spark_select.cuh](cuda/spark_select.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_dsa.cuh#L833-L863) | MIT grant included in the header. Adapted full bitonic sort over position IDs. No shortlist. Qualification only. |
| Parallel top-k in [cuda/spark_route.cuh](cuda/spark_route.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_moe_v10_fast.cuh#L996-L1080) | MIT grant included in the header. Adapted packed ranks and two-stage selection. Ordered sigmoid and normalization retained. Qualification only. |
| MXFP4 GEMV in [cuda/spark_mxfp4.cuh](cuda/spark_mxfp4.cuh) | [André Ginja, spark.cu](https://github.com/andginja/spark.cu/blob/8f84f48030416ac967a8b6b0ae47247e3a1d873e/src/kernels_mxfp4.cuh#L732) | MIT grant included in the header. Adapted FP32 dot, vector loads, E2M1 conversion and subgroup reduction. Qualification only. No weights or engine imported. |
| Small qualification kernels in `experimental/small/cuda/project_maya/` | [Project Maya](https://github.com/mw00/project-maya/tree/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2), `ik2_main.cu` and `ik2_kernels.cu` | [MIT notices](experimental/small/cuda/project_maya/LICENSE). Adapted for safetensors, FP32 scratch, exact reduction and Inkleberry routing. Experimental Small provider and qualification builds only. |
| `config/nano/tekken-16.txt` | [UnicodeData.txt 16.0.0](https://www.unicode.org/Public/16.0.0/ucd/UnicodeData.txt), SHA-256 `ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f` | Derived category transitions for private Nano builds by `tools/tekken_classes.py`. [Unicode License v3](config/nano/LICENSE) |
| Other C host/test/helper additions | Artalis | Apache-2.0 |
| Amalgamation distribution pattern | Jev Bush `85fd51f8c99b1b8b7ea26d33e02413e681a9271d` | Generated from this project’s modules; no numerical code imported |
| CUDA runtime/cuBLAS/toolkit | Operator's installed NVIDIA toolkit | Not vendored; NVIDIA terms govern separately |
| Inkling model/tokenizer | External operator-supplied checkpoint | Not included in source/build contexts; model license/AUP remains separate from the library license |

The retained upstream NOTICE identifies ingine, AtomicBot and optimization-skill
influences. Retain that attribution chain; changing the host language does not
remove it. Neither model payloads nor SDK binaries are redistributed here.

Jev Bush's 0BSD grant for copied formatting/adapted build conventions:

> Copyright (C) 2026 Artalis
>
> Permission to use, copy, modify, and/or distribute this software for any
> purpose with or without fee is hereby granted.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH
> REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY
> AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT,
> INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
> LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR
> OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
> PERFORMANCE OF THIS SOFTWARE.

## Windows environment helper

`scripts/msvc-env.sh` is adapted from `artalis-io/keel` at
`ff25928069ee1822c3529479f840a248999f644d`, copyright 2026 Artalis, MIT.
The complete MIT notice is retained in that script.

## Development audit material

The repository-local `.claude/skills/c-audit/SKILL.md` adapts the C-audit checklist
from `artalis-io/bitnet.c` commit `ab9e8e8661371ee33fb086980b675aae88246de5`.
Its MIT notice is retained in `.claude/skills/c-audit/LICENSE.bitnet`.
The call-graph/lexical audit method in `tools/check_audit_boundaries.py` adapts
Jev Bush's BSD-0-Clause tools at `85fd51f8c99b1b8b7ea26d33e02413e681a9271d`.
These are developer audits, not imported model algorithms or runtime dependencies.

## Optional serving dependencies (not linked into inference)
Keel v3.6.9, MIT, commit f3dc96c5f37b6d4151e4b79368e0dd5ee95adf9b.
Sources in vendor/keel are an unmodified build subset from that release.

The optional HTTP protocol uses yyjson 0.13.0 (MIT), commit
`6447536015f3d600f3d65323b10976103b337ca7`; see `vendor/yyjson/LICENSE`.
Both dependency inventories are pinned in `config/serving-dependencies.json`.
Neither dependency is linked into the inference runtime or amalgamation.

Keel bundles llhttp 9.3.1 (MIT). Its upstream license is retained separately in
`vendor/serving-licenses/llhttp.LICENSE`, with release provenance in the same
dependency manifest; the Keel export itself remains unmodified.

## Serving image codec

`vendor/stb/stb_image.h` is stb_image 2.34, pinned to
`nothings/stb@1da9ade1e66195252114f5da497f244704a6c58d`. The MIT alternative
is selected; its notice is retained in the header and `vendor/stb/LICENSE`.
A reviewed one-line adaptation skips zero-byte IDAT reads before pointer arithmetic;
this preserves legal empty IDAT chunks and fixes a UBSan finding from the image
fuzzer. The original upstream SHA256 and adapted bytes are recorded in the pin.
Only the optional serving image adapter compiles PNG/JPEG, without stdio, HDR,
linear output, SIMD or other formats. All allocation uses its bounded injected
arena. The dependency checker verifies exact bytes. Core/provider have no codec
dependency.

The codec translation unit uses `-fwrapv` on GCC/Clang to define the wrapping
32-bit arithmetic used by JPEG fixed-point IDCT on extreme compressed coefficients.
The flag is local to the serving codec, its fuzz driver and mutation-test object;
it never changes core, decoder, encoder or CUDA arithmetic. ASan/UBSan remain enabled
for codec qualification, including malformed JPEG and allocation-failure inputs.
