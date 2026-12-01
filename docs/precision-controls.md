# Frozen RTX 8K precision controls

`test/precision_probe.c` is a diagnostic AR consumer. It changes no engine code,
kernels, defaults or goldens. Four explicit configurations isolate source-preserving
(`exact`) versus NVFP4 weight execution and BF16 versus FP8 KV. Graphs stay enabled,
MTP stays disabled, context capacity stays 65,536, greedy settings and the 1,536-token
budget are unchanged. Only the original 8K code/prose cases are used. `exact` retains the checkpoint’s
mixed NVFP4/MXFP8 experts and BF16 dense stages; it is not an all-BF16 or
mathematically exact reference. A weight profile changes packing/execution paths
as well as representation, so this matrix cannot isolate an individual kernel.

Each configuration executes two fresh-cache generations per case. The first is
unobserved; the second replays the final LM head at the first differing token
against the recorded HF sequence. Replay uses the existing `logit_boundary.c`
mechanism with independent output buffers, borrowed normalized state/position and
unchanged weights. Its argmax must agree with the actual sampled token, and the
entire observed output must equal the unobserved one. These checks fail collection
if capture changes generation; they do not prove all possible observers harmless.

The identical prompt and generated prefix is checked at each divergence boundary.
Native full logits are compared with the recorded HF top-ten logits at that exact
step. At output index zero, the retained full HF vector also permits complete
vector comparison. At later indexes only top-ten reference values are available:
if the native choice is absent, its reference rank/logit remains unknown and only
a margin lower bound is reported. Equal logits share a rank regardless of the
reference top-k list’s tie ordering. No after-divergence vector is compared. No
arbitrary numeric threshold or golden is introduced.

```sh
make -j2 CUDA_ARCH=120a .build/precision-probe
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 \
PYTHONPATH=/external/pinned-transformers/src \
/existing/reference-env/bin/python tools/qualify_precision.py \
  --binary .build/precision-probe --model /external/inkling-2-mini \
  --reference-root /external/completed-hf-reference/reference \
  --gpu '<approved idle RTX UUID>' --source-revision '<clean revision>' \
  --output /external/new-precision-controls
```

Reuse the existing pinned tokenizer environment; no packages are installed.
`--source-manifest` supports attested archives. The prior HF reference and its
parent `device-release.json` must identify the same approved GPU. The parent stays
CPU-only, and each native child is guarded/supervised with a 20-minute bound.
The baseline must reproduce all six earlier native AR output hashes before any
other configuration is admitted to comparison. Source, reference, model, input
and executable hashes are checked before/after. Full receipts and vectors stay
external; failed quality and incomplete runs are retained rather than relabeled.

C outputs use the existing restricted grammar, C11 compiler and numeric harness;
prose still needs manual review. All timings are diagnostic, not serving-speed
comparisons. Different arithmetic paths can yield different plausible responses.
Passing a case cannot establish universal numerical fidelity or justify an
unreviewed default change. No service is stopped by these tools.
