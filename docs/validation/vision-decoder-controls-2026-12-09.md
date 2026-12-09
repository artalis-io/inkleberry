# Decoder precision controls — 9 December 2026

The first numerical divergence is now identified and reproduced independently:
the released native embedding normalization has an intermediate BF16 rounding
step that the pinned HF normalization does not have. The first dense projection
also computes a different represented weight matrix under the native NVFP4
profile. Independent same-operand tests distinguish those facts from arithmetic
failure. Neither kernels nor goldens were changed.

This completes the requested text-only/control investigation, not a claim of
full-model HF parity or vision task quality. V1 has not been started. The
boundary evidence is ready for review under the explicit released numerical
profile; later decoder differences are not exhaustively attributed.

## Experiments

Native source `fc4ba6f`, RTX PRO 6000 Blackwell Max-Q
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, CUDA `sm_120a`/13.5.37, driver
620.70.10. Same pinned model/projector and existing `0/ar` text golden as the
[initial handoff qualification](vision-handoff-2026-12-09.md). The source inventory
and executable hash are retained in the external launch record.

The native probe ran the two image cases and a third 2,065-token text-only case,
with the identical chunk layout and teacher-forced continuation. It used the
released NVFP4 weight profile, FP8 KV, greedy seed 42, no graphs/speculation/MTP.

- Both original image cases passed their boundary/scalar placement checks.
- Text-only case 2 contained no image placeholders and performed no override.
- The existing 38-token golden matched before the cases and after **each** case:
  **4/4 exact**, same loaded session with normal reset only.
- The 72 vectors shared with the earlier native probe are **byte-identical**,
  despite the additional observers and control case.
- All **204** expected case vectors were captured and compared against the
  offline, pinned FP32 reference. No native encoder was executed.

### First divergence: embedding normalization

`tools/vision_embedding_reference.py` reads only token 40's original BF16 embedding
row and its original BF16 norm weights. It computes the variance independently
with FP64 `fsum`, then evaluates two explicit BF16 round-to-nearest-even policies.
It does not reproduce the GPU reduction tree.

| Independent policy | Native matches | Pinned HF BF16 matches |
| --- | ---: | ---: |
| One final BF16 cast after norm-weight multiplication | 2,277/2,304 | 2,304/2,304 |
| Intermediate BF16 cast, norm-weight multiplication, final BF16 cast | 2,304/2,304 | 2,277/2,304 |

All 27 differing channels are explained for this captured token; maximum absolute
difference is 0.0625. This is measured agreement with the declared rounding
policies, not a CUDA reduction-tree proof or a recommendation to copy legacy
rounding into a new numerical profile. Image rows bypass this embedding
normalization and remain bit-exact frozen projector vectors.

### First projection: represented weights versus arithmetic

The probe reuses the established first-prefill Q/R/G/S operand capture and
`projection_reference.analyse`, preserving its independent NVFP4 decode, FP16
products, FP64 accumulation and pre-existing FP32 error bound.

- **15,095,808** prepared weight elements verified independently in each case.
- **Zero arithmetic-bound violations** in all three cases.
- Input, represented weights and first-token projection output are byte-identical
  across the image and text-only cases.

A separate original-weight control concatenates the four original BF16 source
roles in the documented order and uses the **same captured FP16 input**. Its
original-weight output is a CPU FP64 calculation, not an invented GPU run.

| Comparison | Relative L2 error |
| --- | ---: |
| Native output versus independently decoded represented weights | 0.000001777 |
| Native output versus original BF16 weights, same input | 0.049915607 |
| Represented weights versus original BF16 weights, same input | 0.049915572 |

At this operator, the approximately 5% original-weight difference is overwhelmingly
weight-representation error rather than accumulation error. This does not assign
all later model differences to this one operator or validate every quantized
kernel. No source-precision/GPU run was fabricated.

## Matched text-only comparison

These are maximum relative RMSE values over the sampled positions. The reference
uses original weights expanded to FP32 and its own cache arithmetic; the native
profile uses mixed quantization and FP8 KV. The compared execution profiles are
explicitly different.

| Stage | Text-only case | Image cases |
| --- | ---: | ---: |
| Embedding | 0.001697 | 0.001697 |
| First-layer normalized attention input | 0.002621 | 0.002621 |
| First-layer key projection, before convolution | 0.081608 | 0.081608 |
| Final normalized decoder state | 0.258128 | 0.523630 |
| Teacher-forced logits | 0.235435 | 0.218335 |

Top-1 agreement is 3/4 for the text-only control and 5/8 across the two image
cases. Substantial differences therefore occur without any images. The larger
image-case final-state error is retained explicitly; it is not waived by a
newly chosen tolerance or claimed fully explained. The control evidence does
not support exact HF token/logit equivalence as a gate for the released native
profile, and it does not establish universal image-conditioned quality.

The defensible conclusions are narrower: tested placement/reset are correct,
legacy output is preserved, the first rounding difference is explained exactly,
and represented-weight first-projection arithmetic satisfies its existing bound.
Further numerical-equivalence claims require compatible operator/profile
contracts or additional probes, rather than changing kernels to force a match.

## Recovery, tests and reproduction

The existing vLLM service was paused and restored once through hsctl under the
operator's authorization, with an empty request queue and the existing idle-GPU
guard. Its cold startup was monitored to HTTP 200 readiness. Original
87,286/87,310 MiB GPU allocations, active/running state and zero unexpected
systemd restarts were verified. No runtime, gateway, credential, service
configuration or host provisioning was changed. CPU references required no
additional pause.

Executed: full local host/installed-consumer/installation-contract suite, lint,
13 Python grader/control regressions, focused ASan/UBSan placement tests, native
`sm_120a` build and guarded execution, independent normalization and projection
oracles, and complete pinned FP32 reference collection. Hosted CI applies to its
recorded revision; latest checks are on the PR.

Commands follow [the existing guide](../vision-handoff.md), with `--controls`
appended to the native invocation and `--dtype fp32` on the reference collector.
For independent first-projection validation:

```python
from projection_reference import analyse
for case in range(3):
    report = analyse(captures, run=case)
    assert report['arithmetic']['bound_violations'] == 0
```

The original-weight control is reproducible with:

```sh
CUDA_VISIBLE_DEVICES= /external/reference/python tools/vision_projection_control.py \
  --checkpoint /external/pinned-checkpoint --captures /external/native-controls \
  --output /external/new-original-weight-control.json
```

The [machine-readable report](vision-decoder-controls-2026-12-09.json) retains
scalar results and artifact checksums. Raw vectors and represented/original
weight operands remain external:

- `core:/data/scratch/ifn-vision-decoder-controls-20261209/`
- `~/artalis.io/data/ifn-vision-decoder-controls-20261209/`

No numerical acceptance threshold, production default or golden was changed.
