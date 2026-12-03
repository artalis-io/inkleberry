# Second-RTX projection experiment — 2 December 2026 (CET)

Replacing only the first physical layer's Q/R/G/S output with an original-BF16
weight calculation recovered the frozen code task: **all 625 HF output tokens
matched**, and its generated C compiled and passed the original numeric harness.
NVFP4 replay through the same replacement operator remained identical to the
failing NVFP4 code output. This distinguishes the targeted weight change from
merely changing that operator's decode dispatch/reduction path for this case.

[Compact receipt](rtx-second-gpu-projection-2026-12-02.json) ·
[Method and reproduction](../projection-intervention.md) ·
[Earlier quantizer audit](rtx-quantization-diagnosis-2026-12-01.md)

Executed on core's explicitly approved **GPU1**, UUID
`GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a`, RTX PRO 6000 Blackwell Max-Q,
300 W configured limit. Source: `510e29835800afffc6eb805f8ddd9709bac58181`.
The original GPU0 endurance worker remained running with PID 399349. The source
build used `nice -n 10 make -j2 CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda
.build/projection-intervention`. Build and all four native variants completed.

The controller used the documented command with explicit
`--gpu GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a
--reference-gpu GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05` and attested source
manifest. No saved reference was changed: fresh baseline and dense-BF16 controls
on GPU1 reproduced the original GPU0 control tokens and finish reasons exactly.
Actual target and reference UUIDs remain separate in the receipt.

| Variant | Code tokens | Code checks | First HF divergence |
| --- | ---: | --- | ---: |
| Unchanged NVFP4 | 769 | Fails grammar/compilation | 0 |
| Unchanged dense-BF16 control | 625 | All pass; complete HF token match | None |
| First Q/R/G/S NVFP4 replay | 769 | Same failing output as baseline | 0 |
| First Q/R/G/S BF16 replacement | 625 | All pass; complete HF token match | None |

| Variant | Prose tokens | Prose checks | First HF divergence |
| --- | ---: | --- | ---: |
| Unchanged NVFP4 | 542 | Fails word count | 14 |
| Unchanged dense-BF16 control | 696 | All pass | 26 |
| First Q/R/G/S NVFP4 replay | 541 | Fails word count | 12 |
| First Q/R/G/S BF16 replacement | 664 | All pass | 26 |

The replacement prose is **not** identical to the dense-BF16 or HF prose.
NVFP4 replay also changes the prose token sequence, demonstrating that arithmetic
path changes can affect this task. Do not generalize the code's byte-identical
replay result to every prompt or output.

Each cell contains two fresh-cache generations, observed versus unobserved, with
identical complete token sequences and finish reasons. Graphs stayed enabled,
MTP disabled, FP8 KV, 65,536 context capacity and the original 1,536-token output
budget. Both active replacements recorded 16 prefill and five forward **host
hook calls** over their two tasks; graph replays are not counted as host calls.
Both retained NVFP4 model mode and verified model-descriptor preservation. Only
the test hook's targeted output was replaced; no runtime, kernels, defaults,
goldens, public ABI or dependency changes were made.

Source, model/tokenizer, original operands, reference, input and binary identities
passed pre/post checks. Native subprocesses exited successfully. GPU1 returned
to its original 26 MiB display allocation with no compute process. Bulk receipts,
responses, vectors, build logs and exact argument/environment records remain at
`/data/scratch/ifn-rtx-projection-gpu1-20261201`. Receipts and logs are also saved
in the matching external controller data directory. Immutable input operands
were reused, not copied into Git.

This is scoped positive evidence for selective precision, not a production fix.
It covers two frozen tasks with two repetitions each, on the second RTX. It does
not qualify unseen tasks, other architectures, isolated speed or serving
endurance. Concurrent host/GPU work is recorded; no performance claim follows.
The original GPU0 endurance run and its queued same-device repeat remain pending.

Next: confirm the same-device repeat after endurance, then test the selective
policy on held-out tasks before considering a production implementation or
precision-default change. Keep kernels and goldens unchanged meanwhile.
