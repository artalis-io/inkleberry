# V2 native vision → decoder qualification — 10 December 2026

**The private FP32 encoder/decoder handoff passed on the reserved RTX.**
The encoder's earlier 13/13 FP32 qualification remains separate. This change
connects it to the native singleton decoder; it does not enable public images.

## Exact configuration

- Implementation: `e2ad662894d1057e0648e727f358c03054b8520f`.
- RTX PRO 6000 Blackwell Max-Q, GPU UUID
  `GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, 97,887 MiB, 300 W limit.
- Driver 620.70.10; CUDA 13.5.37; native build `CUDA_ARCH=120a`.
- Inkling-2-Mini `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, original
  19,526,019,168-byte checkpoint; SHA256
  `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
  A fresh whole-file checksum matches the retained acquisition manifest.
- Vision `inkling2-vision-fp32-v1`; explicit BF16-RNE handoff, represented as FP32.
  Decoder NVFP4 weights / FP8 KV, greedy AR, no graphs/MTP/prefix reuse, 8,192-token
  session. The prepared encoder reserves at most 512 image tokens for this run.
- Pinned Transformers `2ee140de2a64a4fcfc9a31a1f8d81422c9343ba7`; reference
  receipt SHA256 `2996af46846100c4fdf77c76c97e850a447bfabd91fac9ab6cdca99c1278b02a`.
  Existing text golden SHA256
  `acc28a18df02bd9ee99f4e118026c344921cd02a332ea0c900691ba8336624a4`.
- Native executable SHA256
  `1246b609ddbfcbef9b414d6c472c52b6afddf27e0697ac677fdd29c850ac7a42`.

See the [scalar receipt](vision-native-handoff-2026-12-10.json) and
[reproduction guide](../vision-native-handoff.md). Inputs, weights and vectors stay
external under `core:/data/scratch/ifn-vision-native-handoff-20261210/`;
controller receipts and scalar copies are under
`~/artalis.io/data/ifn-vision-native-handoff-20261210/`.

## Executed native results

| Check | Result |
| --- | --- |
| Image span crosses 2,048-token prefill boundary | 68/68 sampled vectors exactly match identical-feature legacy replay |
| Image span ends at final prompt token | 68/68 exactly match identical-feature replay, including scalar tail |
| Greedy first-token heads | Exact agreement in both replay pairs |
| Coverage | All 476 required vectors across seven cases present and finite |
| Same loaded worker, text recovery | 14/14 existing golden checks; no restart or special state repair |
| Cancellation | Encoding, partial-image prefill, decode: cancellation, attachment retirement and next-text recovery pass |
| Real public-logo questions | 3/3 expected answers |
| Public inference ABI before/after | Both pass, including cancellation, prefix/scope isolation, BUSY, adaptive/lookup and stop handling |
| Compute Sanitizer memcheck, leak check | Complete harness passes; zero errors, zero leaked bytes; independent comparator also passes on instrumented captures/answers |
| Portability changes | All 476 vectors bit-identical between initial `6a3fecf` and final implementation; greedy heads unchanged |

The logo is the pinned public 1,280×640 image, producing 512 image tokens. The
pinned official chat template is used; literal marker strings are not substituted
for image spans.

| Question | Final answer | Native reported output tokens | Encoding + prefill + generation |
| --- | --- | ---: | ---: |
| Exact written name | Inkleberry Finn | 81 | 0.738 s |
| Character's headwear | A straw hat. | 55 | 0.611 s |
| Water or road | On water. | 68 | 0.668 s |

Decoded external outputs also contain reasoning; the table quotes their final
answers. These are one measured native request each, not serving TTFT or repeated
throughput benchmarks. The complete uninstrumented harness took 9.28 seconds;
peak sampled device memory was 17,804 MiB and maximum host RSS 18,831,596 KiB.
Sampling is not an exact allocator peak. Compute Sanitizer timing is excluded.

## What the comparison establishes

The strict handoff gate uses the same native features through two independent
insertion paths: the new runtime hook and the established test-only post-normalization replay. It requires exact embeddings, first-layer states, final norms,
teacher-forced logits and greedy heads. The native encoder itself is rerun for
the new path; this also checks reproducible features.

The pinned CPU FP32 projector features are a separate sensitivity diagnostic.
Small feature differences can cross BF16 rounding boundaries; the quantized
recurrent decoder amplifies them. Maximum sampled embedding relative RMSE was
0.0001064. Maximum final-norm relative RMSE was 0.11253 / 0.07511 and logit
relative RMSE 0.05691 / 0.03647 for crossing/final spans respectively. All eight
sampled teacher-forced top-1 decisions agreed. These are different-input results,
not full HF decoder parity and not a post-hoc relaxation of the exact-input gate.
The original BF16 encoder result remains 5/13; no goldens, profiles or numerical
budgets were replaced.

## Host/build verification and scope

The private owner tests cover BF16 ties-to-even/nonfinite rejection, bad spans,
unsupported graphs, encoder cancellation, host allocation failure, failed async
copy, failed synchronization with retained bytes, and successful close retry.
Linux ASan/UBSan passes these on the final implementation. The full Linux host
sanitizer campaign and modular/amalgamated fuzz smoke at `c9a5278` also passed;
the final attachment implementation was rechecked with ASan/UBSan. The Linux
compiler commands explicitly select the existing GCC 13 runtime because the
host's incomplete GCC 14 tree otherwise misleads Clang's auto-detection.
No host toolchain was installed or changed.

The frozen singleton launch-trace suite remains 128/128 exact. Host/install,
extracted-source/release, C/C++ consumers, formatting and hosted Linux/Windows
checks passed on the implementation revision, including MSVC, clang-cl, Linux
GCC/Clang, ASan/UBSan, TSan and TLC/Lean. Run IDs are recorded in the scalar
receipt; documentation-only follow-up CI is tracked on the PR. Earlier local concurrent runs saw two unrelated
HTTP timeout/incomplete-read flakes; isolated affected checks passed without
changing serving code or deadlines. Early qualification-tool return-type and
MSVC warning failures were corrected before the final native revision. The first
mock test touched intentionally inaccessible fake GPU pages; its copy adapter
was corrected, and current owner/sanitizer checks pass.

Existing text-cohort proof mappings were reviewed and refreshed because shared
runtime files changed. Their original text/cohort scope remains unchanged. They
do not prove the new image attachment; image ownership is tested here separately.

Public typed provider images, codecs/HTTP/HS integration, queued-text latency,
image graphs/prefix/batching/speculation, long-image serving endurance and a
dedicated default-text throughput comparison remain later gates. No public image
endpoint, production rollout or default numerical-profile change occurred.

## Operations

Both reservations checked the existing vLLM queue was empty, then used hsctl to
pause and restore only `ds41-1017-rig` on `rtx-85b4`. The controller restores it in
`finally`, including failed native execution. The initial reservation completed
with HTTP 200, active/running, zero restarts and the original 87,286/87,310 MiB
allocations. The final reservation completed at **10:01:26 UTC** with HTTP 200. Its external
`reservation-run-02.json` is copied into the scalar receipt. A separate final
readiness/state/allocation check confirmed HTTP 200, active/running, zero restarts
and the original 87,286/87,310 MiB allocations. Readiness was never inferred
merely from systemd reporting running.
