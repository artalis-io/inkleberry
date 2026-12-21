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
