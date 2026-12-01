# Sparse aligned layer traces

This diagnostic locates observable differences between existing execution
profiles. It does not change arithmetic, establish a numerical tolerance, or
attribute a defect to a quantizer or kernel. Profiles differ in weight precision
and execution paths; native `exact` retains mixed NVFP4/MXFP8 experts.

Build the test client with `make CUDA_ARCH=120a .build/layer-trace`. It links the
existing `IFN_TEST_NUMERICS` versions of forward/prefill rather than the production
archive members. No trace hook or numerical implementation is added to runtime.
The client executes one output token on the frozen code prompt, using eager
execution because synchronous observation is incompatible with graph capture.
It first runs unobserved, then performs two fresh-cache traced repetitions. Final
normalized batches, positions and selected tokens must agree across all three.
The runner also requires byte identity with the earlier graph-enabled captures.

At the first prompt token, positions 2047, 4095, 6143, 8191 and the final prompt
token, it records complete vectors at every existing trace stage/visit. Thus this
8K campaign includes every visit at six positions, not every token. Available
prefill stages differ from the final small-batch forward stages; prefill does not
have a standalone MoE-output tap. Expert IDs are read alongside the existing
router-weight hook from the live corresponding routing buffers. No selection is
reconstructed from logits. ID comparisons report set overlap and ordering;
router-weight vector comparisons retain slot order rather than matching by ID.

Each traced repetition has an exclusive `trace-N.bin` payload and JSONL index.
The loader requires exact coverage, shapes, offsets, payload length, finite
floating values and eight distinct valid expert IDs. Trace indexes and payloads
must match byte-for-byte across repetitions. The traced final normalized row must
match its independently captured batch. Failures retain their directory for
inspection; do not reuse an incomplete output directory.

From a clean checkout or attested archive, on an explicitly approved idle RTX:

```sh
python3 tools/qualify_layers.py \
  --binary "$PWD/.build/layer-trace" \
  --model /external/inkling-model \
  --head-root /external/head-cross-replay/matrix \
  --output /external/new-layer-traces \
  --gpu GPU-APPROVED-UUID \
  --source-revision FULL_COMMIT_SHA
```

Archived sources also require `--source-manifest` from
`tools/qualification_source.py`. The head experiment must be complete on the same
device and model; its exact prompt, final normalized batches and first tokens
are reused as controls. The runner uses the idle-GPU guard and process-tree
supervisor, verifies source/executable/model/input hashes before and after, and
records completion only after all checks pass. No installed Python packages are
needed. Raw files are little-endian float32/int32; the command refuses big-endian
or non-Linux hosts.

Four profiles produce twelve one-token generations: one unobserved plus two
observed per profile. Analysis compares weights at fixed KV precision and KV
precision at fixed weights. Metrics include maximum absolute difference, RMS,
relative L2 (right vector as reference), cosine, and actual expert-set overlap.
Zero reference norms produce a null relative L2. A nonzero difference is a
measurement, not an acceptance failure. The first difference is ordered by
execution chunk, visit, stage, then sampled position. No sampled trace can prove
what happened at unobserved token positions or establish end-to-end task quality.

CPU regression tests cover missing/duplicate tensors, shape/offset/counter
validation, truncated/trailing data, non-finite values, invalid expert selections,
execution ordering and metric interpretation. The guarded model-backed campaign
is required to establish observer neutrality and reproducibility on the GPU.
