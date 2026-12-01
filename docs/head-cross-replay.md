# Frozen-state output-head diagnostic

This test isolates the output projection from the upstream forward pass. It does
not change inference policy, kernels, defaults or golden sequences. A different
head selecting a better first token does not establish end-to-end quality.

`make CUDA_ARCH=120a .build/head-replay` builds the test-only executable. Capture
uses the public generation path for two fresh-cache, one-token requests. It saves
the entire final normalized prefill batch, the actual device position and full
own-head logits. Repetitions must agree byte-for-byte, and the selected token must
be an argmax. Replay loads the original checkpoint through existing weight
preparation, binds the existing head, and projects the frozen batch without any
session or forward pass. Each projection is repeated twice. Outputs are exclusive
files; a failed directory is retained and must not be reused.

On an explicitly approved idle RTX, from a clean pinned checkout or attested source
archive, run:

```sh
python3 tools/qualify_head_replay.py \
  --binary "$PWD/.build/head-replay" \
  --model /external/inkling-model \
  --reference-root /external/hf-reference/reference \
  --precision-root /external/precision-controls/matrix \
  --output /external/new-head-replay \
  --gpu GPU-APPROVED-UUID \
  --source-revision FULL_COMMIT_SHA
```

Archived sources additionally require `--source-manifest` from
`tools/qualification_source.py`. The command runs each child through the existing
idle-device guard and process-tree supervisor. It requires the audited HF and
precision reports, the identical original checkpoint and tokenizer, and the exact
8K code prompt. It records source, executable, model, input and capture hashes,
validates them after execution and refuses incomplete or incompatible evidence.
The binary's raw int32/float32 files use native byte order; this campaign is
qualified on little-endian Linux x86-64 only.

Four upstream states (NVFP4/FP8 KV, NVFP4/BF16 KV, exact/BF16 KV and exact/FP8 KV)
are projected with three heads (NVFP4, FP8 and BF16). Own-head replay must match
captured logits byte-for-byte. The two NVFP4 states must also reproduce the prior
full-generation boundary captures byte-for-byte. All first tokens must match
those previously recorded full generations. Thus eight one-token requests and
24 projections exercise reproducibility rather than throughput.

Here `exact` means BF16 dense stages and output head, with the established mixed
expert precision retained. It does not mean an all-BF16 model. Graphs remain on,
MTP is off, context capacity is 65,536, and requests are greedy. Cross-head rows
are diagnostic projections, not generated responses. Logit-vector distances and
unit-temperature softmax comparisons are descriptive; they are not quality gates
or proof that a packing or CUDA kernel implementation is defective.

CPU regression coverage checks strict receipt counters, exact own-head calibration
and tied ranking. Real CUDA replay, complete byte identity and cleanup require
the guarded model-backed campaign; host checks cannot substitute for them.
