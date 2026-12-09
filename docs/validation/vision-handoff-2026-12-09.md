# Reference-feature decoder handoff — 9 December 2026

**Native feature placement and text recovery passed. Numerical qualification is
still open; V1 is not promoted.** No production decoder, kernel, numerical profile
or golden was changed. The raw traces remain outside Git; the checked-in
[machine-readable summary](vision-handoff-2026-12-09.json) pins their hashes.

## Executed native qualification

Source `208139836fff6dd229d9b9bd73b5a97b354b9297`, native CUDA `sm_120a`,
RTX PRO 6000 Blackwell Max-Q UUID
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, NVIDIA driver 620.70.10,
CUDA compiler 13.5.37. The native source archive inventory was verified before
execution. Checkpoint/tokenizer/MTP hashes were checked against the existing
`test/fixtures/inkling-golden-v1.json`; golden `0/ar` was used without changing its
38 expected output tokens. Its canonical prompt has 27 tokens.

The native profile was NVFP4, FP8 KV, greedy seed 42, graphs/speculation/MTP/lookup
disabled, context capacity 8,192. The existing released AR golden was required to
match this eager configuration before images and after each image request; all
three comparisons matched exactly. This establishes that tested compatibility,
not universal equivalence between execution profiles.

| Check | Result |
| --- | --- |
| Frozen `[4,2304]` BF16 projector artifact identity | Passed |
| Span at 2,047 crossing the 2,048-token prefill boundary | Passed |
| Span at 2,061 ending at final prompt position 2,064 | Passed |
| Each image row copied exactly once; bulk/chunk/scalar paths verified | Passed |
| Image vectors observed after text embedding normalization | Bit-exact in both cases |
| Teacher-forced tokens `[40,12,309,17]`; states/logits finite and positions checked | Passed |
| Existing text golden before images and after each case, same loaded session | 3/3 exact |
| Resource cleanup and guarded process exit | Exit 0 |

Both prompts contain 2,065 tokens. All 72 expected capture files were produced.
The probe uses only existing test-only numerical hooks; no native encoder ran.
These observer-heavy diagnostic calls are not performance measurements.

## Reference comparisons

The offline reference used the V0-pinned Transformers revision
`2ee140de2a64a4fcfc9a31a1f8d81422c9343ba7` and checkpoint revision
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Torch 2.13.0 on CPU with eight
threads and eager attention/experts. The frozen features were inserted after the
reference embedding normalization. No reference vision encoder ran. Separate
BF16 and FP32 decoder runs completed and passed artifact/coverage/finite checks.
FP32 is a reference precision control, not a native execution change.

| Metric | BF16 reference | FP32 reference control |
| --- | ---: | ---: |
| Complete captures | 72/72 | 72/72 |
| Teacher-forced top-1 agreement | 6/8 | 5/8 |
| Maximum embedding relative RMSE, including text rows | 0.001450 | 0.001697 |
| Maximum final-norm relative RMSE | 0.454819 | 0.523630 |
| Maximum logit relative RMSE | 0.285396 | 0.218335 |

Image embedding rows themselves are exact; the embedding errors above come from
text rows. These tables are **not numerical parity passes**. The official
reference expands weights to BF16/FP32 and uses its own cache arithmetic; the
native default uses mixed quantization and FP8 KV. Those are material confounders,
not a demonstrated explanation for every discrepancy.

Differences already exist before the first image: native versus FP32 final-norm
relative RMSE is about 0.0681 at position 0 and 0.2581 at position 2,046. Therefore
this run does not establish that the differences originate in image placement.
It also does not establish that they are harmless.

The two cases share the same text prefix through position 2,046. Native prefix
states were bit-identical across cases. The BF16 reference prefix states varied
(RMSE 0.0174 at position 0 and 0.1267 at position 2,046); FP32 reduced those values
to approximately `9.03e-7` and `1.08e-6`. This demonstrates a strong reference
precision sensitivity. It does not by itself identify a specific accumulation
operator or exclude other numerical differences. The comparator now exposes
these controls and logit margins, with a CPU regression covering reference-prefix
variation. It continues to report **pending numerical review**, even for zero-error
synthetic grader fixtures.

**Remaining gate:** a profile-aware decoder precision/control investigation and
review of the teacher-forced state/logit discrepancies. Do not waive this gate,
change kernels or rewrite goldens to make these results pass. The evidence supports
correct tested placement and recovery; it does not justify a numerical-fidelity
claim for image-conditioned decoding yet.

## Pause, restoration and provenance

The existing vLLM service occupied both cards. With explicit authorization, the
controller used hsctl to stop only `ds41-1017-rig` on `rtx-85b4`, after confirming
zero running/waiting requests. The existing HS gateway was inactive/disabled and
was left that way. The idle guard saw 2 MiB used on the selected RTX before the
native run. A controller `finally` block restarted the same service through hsctl.

Stop/native/start job orchestration took about 52 seconds. This is **not the
service outage duration**: vLLM had a longer cold startup and initially failed the
readiness polling window. Subsequent read-only verification confirmed HTTP 200,
active/running service, zero unexpected systemd restarts, and original GPU memory
allocations of 87,286/87,310 MiB. No service definition, runtime, credential,
gateway policy or machine configuration was changed. Reference collection ran on
CPU after the GPU reservation; it required no further service interruption.

Evidence roots:

- `core:/data/scratch/ifn-vision-handoff-20261209/`
- Controller: `~/artalis.io/data/ifn-vision-handoff-20261209/`

They contain the launch/source manifests, native binary hash, frozen golden
input, native/reference captures, collector hashes, comparison JSON, controller
stop/start record and verified restoration-health receipt. The source and golden
inputs are not regenerated from a new model answer. Reproduction commands are in
[the qualification guide](../vision-handoff.md).

All 11 hosted checks passed for `2081398`, including the corrected GCC isolated
build and MSVC compile checks. The local isolated reference-free suite also passed.
Later changes add reference precision controls, report fields and evidence only;
track their checks separately on [PR #126](https://github.com/artalis-io/inkleberry/pull/126).
