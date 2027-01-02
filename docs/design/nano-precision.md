# Nano ordinary decode · precision investigation

This is qualification evidence for the private text lane. All arithmetic
profiles remain experimental. The [original acceptance gates](nano-port.md#independent-five-position-logits)
and the existing Inkling contracts are unchanged.

## Numerical contracts for Nano-150

Keep three verdicts per build. A pass in one column cannot promote
another. The existing [acceptance gates](nano-port.md#independent-five-position-logits)
remain binding. Do not select a profile based on the fifth greedy ID.

| Contract | Test and failure condition | Current verdict |
| --- | --- | --- |
| Deterministic execution | Repeat the same image, forced IDs and state transitions. Reject changed checked logits or inconsistent reset, prefill, retry and incremental results. | Passed on the vector fixture and tested lifecycle transitions. |
| Profile equivalence | Compare all captured fields with the frozen build of the declared profile, including ordered IDs, weights, states and full vocabulary. Reject any byte drift on vector controls. | Both fusion builds matched Nano-125 on 36 positions. Vector fails ordered equivalence. |
| Mathematical accuracy | Evaluate fixed operands against independent arithmetic and compare connected execution with independent model evidence. Record discrete decisions even near ties. | Open. Both reductions miss some correctly rounded results. Both fail the mixed reference comparison. |

Ordered is the historical regression reference for its own reduction
order. Vector was more accurate on the evaluated feed projections by
mean accumulation error and aggregate BF16 miss count. Neither profile
is an independently qualified full-model oracle.
Exact final rounding is a diagnostic here. Requiring it for every
production reduction would impose a new contract. Neither sample
frequencies nor observed error maxima define tolerances.

### First-block interventions on SM120a

Signed 5c7d1f7 and 8b0c35c replayed both native five-position traces
with NumPy on CPU. The six GDP projections used identical layer inputs
for each position. The reconstruction matched recorded QKV, convolution,
state, gated output and update on each path. The raw output gate, beta
and decay are reconstructed, not separately recorded. Exact dot products
at the first input exposed two different decisions.

* WV row 1805 rounds to .109375 under the exact sum and vector tree.
  Replacing just this value in either direction changed 128 state
  elements through position five. No gated output or mixer update
  changed in that window. Later effects are unknown.
* Output gate 277 has exact dot −.0504150533088250. Ordered yields
  −.0504153445363045 and vector −.0504150092601776. Rounding once
  agrees with ordered at −.050537109375. Crossing this gate leaves
  state intact, changes gated element 277 and update 2044, and
  reproduces the other schedule's update. Only residual (0, 2044)
  survives the two writes. The feed input and activation are identical.
* Dense feed W2 row 580 has exact decoded dot
  22.687498391722328960895538330078125, about .843 FP32 ULP below the
  22.6875 BF16 midpoint. Ordered 22.6875057220458984375 rounds to
  22.75. Vector 22.687496185302734375 rounds to 22.625, agreeing with
  the exact dot rounded once. Only residual (2, 580) changes from
  crossing the shared output. The two effects are disjoint and together
  reproduce the donor residual in both directions.

Signed a6b44f7 used the private step observer after block zero, input
zero. An ordinary vector control matched SHA-256
`b56b3322322de2295c9d97ebcf37d5901c9d572553d6450c36e90eb9a8e07e16`.
The observer verified both source values before replacing the selected
coordinates with the ordered values. History stayed on the vector
schedule. The five input IDs remained fixed for all four passes.
Every other captured field in the first block matched the control.

| Substitution | Changed expert sets / 140 | Fifth ID | Margin | KL from vector | Common top ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gate residual only | 0 | 1682 | .455618 | 0 | 10 |
| Shared residual only | 85 | 3704 | .313768 | .056359 | 8 |
| Both | 85 | 3704 | .313768 | .056359 | 8 |

Gate-only preserved all five logit rows. Shared-only changed all
262144 logits at each position. Its first changed set was input zero,
sublayer 30. Fifth maximum and mean absolute errors were 1.514838
and .207422. Its fifth top ten were 3704 (8.851137), 1682 (8.537369),
1050 (8.438231), 1266 (8.342827), 1049 (8.280949), 1332 (8.122887),
1010 (7.921200), 2104 (7.891982), 1032 (7.765664), 1115 (7.764304).
This establishes sensitivity to one first-block rounding choice.
It does not reproduce ordered ID 3980 or prove that this row alone
explains the disagreement between complete profiles.

### Exact MXFP8 W2 census

The preselected first, middle and last blocks (indices 0, 20, 39)
cover dense, shared and dense W2. For each of five forced positions
use both native activation sources, with each source fixed while
switching reductions. Count all 3072 outputs per case. The 92,160
observations include repeated inputs and are not independent samples.
The native reduction reproduced the recorded BF16 output for every
row on its own input. The test reuses the independent E4M3 decoder
and dynamic activation reference. It judges accumulation on decoded
operands, excluding original weight conversion error.

Signed d40213b rejects nonfinite operands and products that cannot
be represented exactly in FP32. Bin signed significands by exponent.
At most 12288 terms of at most 24 significand bits each keep every
bin below 2^38 in magnitude. Combine bins with Python
integers in units of 2^-149. Round once using integer quotient and
ties-to-even. The oracle uses neither tested reduction. Negative
controls cover extreme cancellation, subnormals, midpoint ties,
double rounding and inexact products.

| Layer | Rows | Reduction disagreements | Ordered misses | Vector misses | Both miss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 30720 | 4 | 4 | 0 | 0 |
| 36 | 30720 | 6 | 2 | 4 | 0 |
| 70 | 30720 | 2 | 3 | 1 | 1 |
| Total | 92160 | 12 | 9 | 5 | 1 |

Only two observations fell within one FP32 ULP of the nearest BF16
midpoint, both at layer zero. Both crossed it. There were no exact
ties. Both profiles missed on the same vector input at layer 70,
zero-based position 2. On ordered inputs the miss counts were 4 and
2 respectively. On vector inputs they were 5 and 3.

| Error measure | Ordered | Vector |
| --- | ---: | ---: |
| Mean absolute before BF16 | 6.78944e-6 | 1.58423e-6 |
| Maximum absolute before BF16 | .00202532 | .000316337 |
| Maximum absolute after BF16 vs rounded oracle | .5 | .000488281 |
| Maximum relative after BF16, nonzero oracle | .006803 | .005917 |

Router replay reproduced logits, selected IDs in order and weights for
both traces. On each profile's own shortcut, an FP64 dot and sigmoid
with the same selection bias changed zero memberships out of 140.
Across profiles 90 memberships differed. The first was (0, 14), with
tenth-to-eleventh score gaps 4.8243e-5 ordered and 9.0748e-6 vector.
Median gaps across all groups were .002046 and .002518. Minimum gaps
were 1.4678e-5 and 9.0748e-6. Upstream input differences matter here.
The separate 42-change ordered/wide study below uses a different pair.

Rechecked the private [mixed reference](nano-port.md#projection-launch-controls)
with logit SHA-256 `c010954441e790f4b73a45c1bcfc0e3dea94dd6fd3e057d12d7cac82cf2bacee`.
It combines selected Mistral and NeMo operators. Full official
packed execution remains unverified. KL is native to mixed.

| Native | Greedy agreement | Top-ten overlap | Changed sets | Mean KL | Fifth KL | Fifth ID and margin |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ordered | 2/5 | 41/50 | 88/140 | .210773 | .185627 | 3980, .011566 |
| Vector | 2/5 | 39/50 | 96/140 | .355427 | .263931 | 1682, .455618 |

Mixed chose 1050 with margin .119318. A close ordered decision
coexists with a wider vector margin. Lower local W2 error did not
produce better agreement with this mixed execution. Both strict
comparisons failed.

Reproduce with private inputs and an empty output directory. Use
the same idle-device guard and exclusive reservation as Nano-125.
The cross-lane target uses the Nano-125 prefix ending in
`dual-fork-half-cross-lane`. No substitutions enter the timing binary.

```sh
python3 -B test/nano_trace_controls.py
python3 -B test/nano_projection_origin.py "$ROOT" "$ORDERED" "$VECTOR"
python3 -B test/nano_mx_accuracy.py "$ROOT" "$ORDERED" "$VECTOR"
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME" "$CROSS_LANE" "$ROOT" \
    "$OUT/vector.bin" --five "$OUT/gate.bin" "$OUT/shared.bin" "$OUT/both.bin"
cmp "$VECTOR" "$OUT/vector.bin"
python3 -B test/nano_projection_origin.py --cross "$OUT" "$ORDERED"
python3 -B test/nano_nemo_compare.py "$VECTOR" "$MIXED" --router-detail
python3 -B test/nano_nemo_compare.py "$ORDERED" "$MIXED" --router-detail
```

### Matched task smoke

On core-1 SM120a, CUDA 13.5, the d40213b build of nano-full-lane
reproduced the five-position ordered capture byte for byte
(SHA-256 `d3cc975601bfa595653bde991f84dec1990639ca1852de8ee8cd975b763a5eaf`).
Then run the [predeclared typed exact-answer test](nano-port.md#repeated-exact-answers)
using nano-full-chat from that build and the three hashed vector chat
binaries. Each build served seven different prompts and a repeat in
one isolated low-effort greedy session. The EOS and repeat checks,
visible UTF-8 bytes and request accounting passed on all 32 requests.

| Build | Requests passed | Generated tokens including EOS, in fixture order |
| --- | ---: | --- |
| d40213b ordered resident | 8/8 | 31, 21, 51, 30, 24, 19, 31, 31 |
| 907a33b frozen vector | 8/8 | 31, 21, 49, 30, 24, 19, 31, 31 |
| e858d39 feed fusion | 8/8 | 31, 21, 49, 30, 24, 19, 31, 31 |
| 23eba10 all writes | 8/8 | 31, 21, 49, 30, 24, 19, 31, 31 |

The Python slice returned `tra` in every case. The scoring logs for
all three vector images were byte-identical. These tasks cannot
establish equality of hidden sequences or estimate a population
quality difference. A held-out workload and a full independent
model reference remain open. No promotion or deployment.

## Independent source review

* [Mistral vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia),
  Apache-2.0. In `mxfp4_routed_experts.py:490–511` SM90 takes a
  separate expert path. The other packed path calls the configuration
  check at lines 172–184. `flashinfer_cutedsl_mxfp4_moe.py:253–261`
  accepts CUDA capabilities 100 or 103 with FlashInfer. Thus the pinned
  native packed backend is unavailable on both lab GPUs. The GDP
  fallback at `gdp.py:706–757` and Triton sparse attention cannot
  remove the expert requirement. `gdp.py:891–902,947–965` confirms
  FP32 default recurrence and head-major three-update layout.
  `moe.py:52–129` distinguishes scoring bias from the uncorrected
  sigmoid used for weights. The checkpoint specifies score-space bias.
* [NVIDIA NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel/tree/24c5cfc7bb12a0f4007d78cdc04c0a12f220b549/nemo_automodel/components/models/nemochonk),
  Apache-2.0. `model.py:21–30` inherits Nemotron Shortcut and unpacks
  routed weights into BF16. `config.py:459–492` enables FP32 update
  gates and maps the decay lower bound (null here). The adapter
  `state_dict_adapter.py:121–133,235–252` transposes the head and
  update axes before combining projections. The [Shortcut GDP loop](https://github.com/NVIDIA-NeMo/Automodel/blob/24c5cfc7bb12a0f4007d78cdc04c0a12f220b549/nemo_automodel/components/models/nemotron_shortcut/gdp.py#L145-L257)
  uses FP32 state and scales the query before the dot. It can execute
  with ordinary PyTorch tensors on CPU and has no SM100-only operation.
  CPU and RTX results follow below. Its full BF16 model would require about
  190 GB just for weights, beyond either single lab device. The
  [all-block reference](#all-block-nemo-method-comparisons-on-core-1)
  instead loads selected expert rows on demand and binds individual
  NeMo methods without distributed setup.
* [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a7309679fed956cbe27856a5e013835b8c658db5),
  MIT. `src/models/nemochonk.cpp:255–267,319–342,377–428` reads
  the shortcut before the mixer, normalizes after latent aggregation,
  folds three updates into the time dimension and pads 64 values to a
  128-square state. `ggml/src/ggml-cpu/ops.cpp:11324–11608` and
  `ggml/src/ggml-cuda/gated_delta_net.cu:384–387,638–654` supply
  CPU and CUDA implementations including width 128. Both lab targets
  are plausible CUDA builds. `conversion/nemochonk.py:94–137` reorders
  updates and skips qscale sidecars on BF16 weights when making GGUF.
  Its arithmetic therefore needs separate controls for dynamic MXFP8
  projections. Source reviewed only. No GGUF conversion or run.
* [spark.cu](https://github.com/andginja/spark.cu/tree/8f84f48030416ac967a8b6b0ae47247e3a1d873e),
  MIT. For a conservative comparison use `Makefile:1–23` with
  `ARCH=sm_120a` or `sm_121a` and `EXACT=1`. Review
  `src/model.hpp:174–216,227,258` directly. Keep checkpoint projections,
  ten native MXFP4 experts, FP32 state, no half2 FP8, MTP, prefix
  snapshots, pruning, graphs or speculation. Defaults include half2 FP8
  and MTP loading. `src/model.cu:4008–4032` selects state storage.
  `src/kernels_gdp.cuh:33–52,72–84` uses warp reductions and rounded
  convolution. Disabling FMA cannot make those reductions serial.
  This is a CUDA comparison candidate on both GPUs, with no CPU
  decoder. See the [external capture](#external-sparkcu-capture-on-core-1)
  for the measured disagreement on SM120a.

No third-party source was copied into the runtime. The optional
NeMo and Mistral comparisons use separately supplied, hash-checked
Apache-2.0 sources. The spark.cu consumer links only in an isolated
external build.
The model license is recorded separately in [checkpoint provenance](mistral-nano.md).

## Paired observations

All runs start from reset. Teacher-force IDs **1, 42, 17, 42, 2047**
in one session, one token per step. No sampled token enters the next
step. The 200 block observations per image include post-mixer updates,
residual streams and routed experts. Each original private trace is
184004640 bytes. SHA-256 digests are
`d3cc975601bfa595653bde991f84dec1990639ca1852de8ee8cd975b763a5eaf`
(ordered) and
`8a6abc0cf453712bc59ee6d9ebed6ddfbcc6162e985e6084175ea1bb935adc99`
(wide). Full weights were reverified at revision
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`.

### Fifth prediction

| Rank | Ordered ID | Logit | Wide ID | Logit |
|---:|---:|---:|---:|---:|
|1|3980|7.877186|33852|8.168239|
|2|33852|7.865620|3980|7.937958|
|3|1049|7.738305|3704|7.877413|
|4|2104|7.730382|1097|7.867151|
|5|1110|7.712955|2104|7.851188|
|6|1097|7.698915|1096|7.833370|
|7|3704|7.686066|1049|7.823170|
|8|1096|7.631626|1110|7.736293|
|9|8683|7.412706|1050|7.581277|
|10|1065|7.404766|1115|7.541096|

Margins are 0.01156616 and 0.23028088. KL(ordered || wide) is
0.012504395 nats. Eight IDs overlap and zero ranks match. Maximum
absolute error is 0.981423 and mean absolute error is 0.137882.

### Where the difference survives

At position zero, sublayer 0 state entry 0 already differs
(−4.92853214e−5 versus −4.92853142e−5). The first unequal gated
output occurs at sublayer 4 channel 135. The first changed mixer
projection is at 34. These earlier differences do not change the
residual passed to the next block at that position. Recurrent banks can
still carry different values forward to later positions.

At 38 the incoming streams, normalized inputs, projections and convolution
are equal. All eight crossings of state, query and normalization
precision reproduce the same BF16 readout before gating. Channel 43
depends on the gated normalization. Holding that readout fixed, only
the joint wider SiLU product, RMS and final gain calculation gives
−0.181640625 instead of −0.1826171875. Pre-round values are
−0.1821289119614343 wide and −0.1821289360523224 ordered. The former
rounds through FP32 to the exact BF16 midpoint −0.18212890625,
then to the even neighbor. This is a rounding boundary, before any
expert change. Both output projections reproduced exactly. Crossing
the update with each writer yielded zero changed streams with the
ordered update and eleven changed entries with the wide update.
Entry 1254 goes from −2.390625 to −2.375. The next normalized input
differs at 39 and expert 130 displaces 194 at 50.

The initial diagnostic reused an FP32-only dot helper and failed its
wide endpoint assertion. At 7e37c67 both endpoints reproduce and all
mixed reductions retain their chosen dtype. Run
`python3 -B test/nano_gdp_origin.py "$ROOT" "$ORDERED" "$WIDE"`.

### Matched component controls

Six additional SM120a executables used clean signed 04cff28, GCC 13,
CUDA 13.5, the same checkpoint and the same test driver with `--five`.
For each, start in a fresh build directory. Set `NANO_FORWARD_OBJECTS`
for the private `.build/nano-device-lane` link to the five .build objects.
Keep `checked-experts.o` fixed. Replace `checked-ordered.o` with
`wide-gdp.o` for G, `checked-residual.o` with `wide-residual.o` for R,
`checked-scaled.o` with `wide-scaled.o` for S and `checked-sparse.o`
with `wide-sparse.o` for A. Use the same assignment when invoking
`nano-device-lane-check NANO_FIVE=1` under the repository reservation
and GPU guard. Avoid reusing a linked executable across object lists.
R includes layer normalization and residual coefficients. S changes
the dense/shared activation path. A changes the attention reduction.

| Wide components | Fifth ID | Margin | KL from ordered | Changed expert sets / 140 |
|---|---:|---:|---:|---:|
| None |3980|0.01156616|0|0|
| G |33852|0.02554893|0.01204991|40|
| R |33852|0.14460182|0.01098624|23|
| S |3980|0.01156616|0|0|
| A |3980|0.01156616|0|0|
| R, S, A |33852|0.14460182|0.01098624|23|
| G, R, A |33852|0.23028088|0.01250439|42|
| All |33852|0.23028088|0.01250439|42|

G alone reproduces the first stream change at 38. R alone first changes
stream entry 4932 at position zero, sublayer 52, from 0.07080078125 to
0.0703125, without any earlier captured difference. Its first changed
routing order occurs at position one, sublayer 39. Either change
suffices to change the fifth decision on this sequence. The two
effects interact. Zero KL here concerns only final logits at position
four. It does not imply matching internal values. All six sessions
passed their cancellation, retry, reset and prefill controls. Both RTX
devices returned to 2 and 26 MiB with no compute processes. Inference
was inactive and metrics active at teardown.

### NeMo CPU cross-check

On core-1 use an isolated Python 3.12 environment with NumPy 1.26.4
and PyTorch 2.12.1+cpu. Supply the original NVIDIA Apache-2.0
`nemotron_shortcut/gdp.py` from the revision above as `$GDP`, SHA-256
`f8220455d4584e67e7eafdde797c7e3728ff05ed44ac01cf4848a9bc067922bc`.
The harness verifies bytes before compiling only five reviewed definitions,
without module setup, distributed imports or accelerator initialization.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python3 -B test/nano_nemo_gdp.py "$ROOT" "$GDP" "$ORDERED" "$WIDE"
python3 -B test/nano_nemo_replay.py "$ROOT" "$GDP" "$ORDERED" nemo.bin
```

With each trace's convolution and projected gate inputs fixed, batch
and one-token NeMo recurrence readouts agreed across 32 GDP layers
and five positions. Among 31457280 state values per profile, the
maximum absolute error was 9.536743e−7 in both cases. None exceeded
2e−6. Mean absolute errors were 7.498e−10 ordered and 4.987e−10
wide. Of 245760 gated values, 47 and 35 differed exactly, with maxima
0.00390625 and 0.0009765625 respectively. At position zero layer 38
NeMo matched the ordered gated output and differed at one wide entry.

The second command is a separate **failed** differential. It propagates
NeMo recurrence, decay and gated RMS outputs through all blocks and
tokens with the remaining NumPy ordered operators. No captured value
is fed back. The original comparator raises after recording the trace.
The first changed streams relative to ordered are at position zero
sublayer 63. Its fifth winner **2104** has margin 0.07498837, with
KL(ordered || hybrid) 0.02103615 and KL(hybrid || ordered) 0.02108064.
This is a third arithmetic path and does not establish Mistral's winner.

### Expert membership audit

```sh
python3 -B test/nano_profile_delta.py "$ORDERED" "$WIDE" --root "$ROOT" >paired.json
python3 -B test/nano_route_effect.py "$ROOT" "$ORDERED" "$WIDE"
```

Keep full JSON, traces and weights in private storage. The report
recomputes gate projections, rankings and normalized weights for all
280 routing decisions. For each changed set it records both 512-element
raw logits, sigmoid scores, additive biases, corrected scores, selected
IDs, weights and runner-up. It also records first changed entries, counts
and absolute errors by tensor. All 280 decisions reproduced exactly.
Recomputing the dot, sigmoid and rank in FP64 with each shortcut fixed
changed zero memberships. Input differences propagated to the router.

Each row below is one changed group. P and L are zero-based position
and mixer sublayer. Lost and gained show ID followed by corrected
score ordered/wide. Margin is rank ten minus eleven in each profile.
Shift is the largest absolute corrected score change across 512 experts.
Up and Stream give maximum absolute differences after expansion and
block write. The final two columns isolate the effect of replacing only
the membership on wide inputs. The control first reconstructs the
unmodified wide expansion and streams exactly. Then it imposes the
ordered set, sorts by wide rank, normalizes wide scores and evaluates
missing experts from the wide latent input. Local gives maximum
absolute stream change and N the number of changed entries out of
9216. This is a local intervention, with no claim that any single swap
caused the final token. All 42 interventions changed the residual.

| P | L | Lost | Gained | Margin | Shift | Up | Stream | Local | N |
|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| 0 | 50 | 194 0.140139/0.138967 | 130 0.1400685/0.1392894 | 7.042289e-05/0.0003224313 | 0.002353519 | 0.1640625 | 0.5 | 0.12500 | 4188 |
| 0 | 57 | 71 0.3383428/0.3357039 | 7 0.3362529/0.3380358 | 0.002089858/0.002331883 | 0.003398642 | 0.96875 | 1 | 0.43750 | 2678 |
| 1 | 39 | 125 0.2848792/0.2841483 | 165 0.2846218/0.2842373 | 0.0002574325/8.898973e-05 | 0.001873955 | 0.421875 | 0.25 | 0.12500 | 5050 |
| 1 | 48 | 148 0.2716972/0.2639178 | 242 0.2657517/0.2687231 | 0.001185417/0.001253843 | 0.01786926 | 2.5 | 2.242188 | 0.87500 | 5842 |
| 1 | 50 | 477 0.2276989/0.2063822 | 20 0.2210908/0.2231044 | 0.003435805/0.01017609 | 0.04837632 | 1.291016 | 2.125 | 0.34180 | 7041 |
| 1 | 57 | 450 0.1489216/0.1444887 | 168 0.1485585/0.1510387 | 0.0003630966/0.005402893 | 0.04636151 | 1.488281 | 5 | 0.64844 | 2984 |
| 1 | 59 | 305 0.2435682/0.2096704 | 158 0.1990456/0.2151875 | 0.0005041361/0.0001000464 | 0.04706544 | 3.339844 | 4 | 1.2500 | 4830 |
| 1 | 61 | 169 0.3245459/0.2505347, 313 0.2817752/0.2469343 | 158 0.2723555/0.2824411, 159 0.2693225/0.2787055 | 0.003434956/0.01414907 | 0.07401121 | 2.8125 | 3.5 | 1.7744 | 5973 |
| 1 | 66 | 10 0.2321835/0.2252764 | 181 0.2251783/0.2400866 | 0.001137033/0.005271256 | 0.05035567 | 3.46875 | 3.5 | 1.5625 | 8876 |
| 2 | 27 | 384 0.1684132/0.1671383 | 268 0.1663507/0.1679534 | 0.0002188236/0.0006756634 | 0.002545409 | 0.078125 | 0.0390625 | 0.015625 | 3380 |
| 2 | 32 | 437 0.1544451/0.1549421 | 28 0.1538902/0.156438 | 0.0005548745/0.0007314682 | 0.005050451 | 0.05859375 | 0.1875 | 0.031250 | 2624 |
| 2 | 43 | 273 0.1277256/0.1280428 | 489 0.1268585/0.1295209 | 0.000682056/0.0004987419 | 0.003693059 | 0.3945312 | 0.5 | 0.20313 | 5328 |
| 2 | 52 | 109 0.0917328/0.09122762 | 403 0.09047845/0.09136311 | 0.00125435/0.0001354888 | 0.007058904 | 0.28125 | 1 | 0.10938 | 5344 |
| 2 | 57 | 389 0.15246/0.1472889 | 351 0.1519937/0.1483429 | 0.000466302/0.001054034 | 0.01228154 | 0.90625 | 1 | 0.34375 | 2893 |
| 2 | 66 | 19 0.1800432/0.1747727 | 398 0.1788137/0.1785126 | 0.00122948/0.002654597 | 0.01204014 | 0.375 | 3 | 0.25000 | 5795 |
| 3 | 23 | 169 0.1511209/0.1496781 | 389 0.1499104/0.1531284 | 0.001210436/0.001452193 | 0.004037946 | 0.6914062 | 0.1132812 | 0.11328 | 8909 |
| 3 | 25 | 358 0.2069989/0.1951633 | 101 0.1938499/0.2004171 | 0.006051585/0.002976432 | 0.02164724 | 0.9492188 | 0.1503906 | 0.10156 | 8745 |
| 3 | 27 | 203 0.1782083/0.1712084 | 175 0.1702727/0.173398 | 0.007935643/0.002189547 | 0.03410146 | 0.7451172 | 0.1933594 | 0.062500 | 6858 |
| 3 | 30 | 65 0.1467741/0.1397318 | 58 0.140562/0.1410718 | 0.006212085/0.001340032 | 0.01839489 | 0.9960938 | 0.5 | 0.22461 | 8263 |
| 3 | 32 | 3 0.2493115/0.2222195 | 159 0.2324055/0.2575165 | 0.00255315/0.02007899 | 0.04454625 | 1.203125 | 0.6171875 | 0.37500 | 7251 |
| 3 | 34 | 83 0.1925443/0.1872313 | 312 0.1835135/0.2103993 | 0.005549312/0.008136153 | 0.02697494 | 0.7265625 | 0.6914062 | 0.31445 | 6680 |
| 3 | 36 | 219 0.2209463/0.1964215 | 214 0.2164728/0.2042163 | 0.004473567/0.007794768 | 0.05263257 | 0.78125 | 1 | 0.25000 | 7036 |
| 3 | 41 | 426 0.1752367/0.1621328 | 107 0.1474804/0.1763107 | 0.006525382/0.002766147 | 0.05605292 | 1.653809 | 1.375 | 0.73438 | 8719 |
| 3 | 43 | 154 0.1512489/0.1394225 | 339 0.1287941/0.1522687 | 0.004613593/0.01043193 | 0.08118877 | 0.8337402 | 1.75 | 0.13867 | 5353 |
| 3 | 45 | 190 0.2187832/0.2229098 | 507 0.1939152/0.2252047 | 0.003754675/0.002294883 | 0.03128955 | 4.212891 | 5.359375 | 8.5000 | 2979 |
| 3 | 48 | 195 0.204016/0.18798, 295 0.2037341/0.1895877 | 202 0.1840302/0.19066, 326 0.1927377/0.2147492 | 0.001646206/0.001072302 | 0.04354411 | 3.509766 | 4.1875 | 1.1250 | 5966 |
| 3 | 50 | 389 0.20477/0.1818947 | 129 0.2031564/0.2214921 | 0.001613542/0.007597312 | 0.06432414 | 2.189453 | 3.533203 | 0.65430 | 8212 |
| 3 | 52 | 396 0.1532829/0.1368032 | 498 0.133327/0.1469236 | 0.007688195/9.462237e-05 | 0.1269427 | 1.408203 | 3.167969 | 0.30469 | 6147 |
| 3 | 54 | 96 0.1849003/0.1716096 | 509 0.1802449/0.1876993 | 0.004655406/0.00602439 | 0.04635191 | 1.635742 | 4 | 0.50000 | 7789 |
| 3 | 57 | 511 0.1970057/0.1913411 | 318 0.1816342/0.1985358 | 0.00838089/0.0005270541 | 0.08740692 | 2.8125 | 2.523438 | 1.0000 | 2997 |
| 3 | 59 | 184 0.1273628/0.1236604 | 336 0.1250043/0.141138 | 0.002358526/0.0006011128 | 0.03670001 | 2.300781 | 2.471191 | 0.48438 | 4293 |
| 3 | 61 | 22 0.2526929/0.2379978 | 485 0.2174341/0.238461 | 0.02128109/0.0004632026 | 0.05329445 | 2.21875 | 2.5625 | 1.0938 | 5913 |
| 3 | 64 | 167 0.2262698/0.165749, 482 0.2123322/0.2058754 | 124 0.203123/0.2059897, 136 0.2010094/0.2125105 | 0.00920926/0.0001142919 | 0.07487351 | 6.609375 | 3.359375 | 1.7813 | 8337 |
| 3 | 66 | 101 0.2173589/0.1837942, 324 0.2197775/0.2245373 | 284 0.2173239/0.2348001, 336 0.2059474/0.2445192 | 3.497303e-05/0.00930953 | 0.09308156 | 3.625 | 2.828125 | 1.3125 | 8883 |
| 4 | 18 | 217 0.2509054/0.243017 | 186 0.2491845/0.249594 | 0.0010387/0.002469942 | 0.008345544 | 1.347656 | 0.125 | 0.071289 | 8275 |
| 4 | 34 | 443 0.2125308/0.2088824 | 179 0.2122191/0.2187191 | 0.0003116429/0.009836733 | 0.03753132 | 0.8710938 | 0.7119141 | 0.36426 | 6641 |
| 4 | 41 | 426 0.1738419/0.1712124 | 84 0.153171/0.1775367 | 0.006660849/0.005434245 | 0.03730442 | 1.375 | 0.9589844 | 0.59375 | 8334 |
| 4 | 50 | 106 0.1847457/0.1815458, 378 0.1878449/0.1685991 | 221 0.1756398/0.1865205, 252 0.1831722/0.1887016 | 0.001573533/0.0004001707 | 0.03345323 | 1.972717 | 2.679688 | 0.81250 | 8339 |
| 4 | 52 | 83 0.1548855/0.1342296 | 44 0.1500833/0.1404285 | 0.004802257/0.003881693 | 0.06523931 | 1.21875 | 2.28125 | 0.25000 | 5972 |
| 4 | 59 | 5 0.1465383/0.1113999 | 306 0.1145808/0.1240908 | 0.01184023/0.0126909 | 0.08187726 | 1.65625 | 6.5 | 0.59375 | 4423 |
| 4 | 61 | 166 0.2133753/0.2182402 | 447 0.2075394/0.2236678 | 0.0002351403/0.003299072 | 0.05008382 | 1.082031 | 7 | 0.68750 | 5619 |
| 4 | 66 | 63 0.3237779/0.3151289 | 410 0.2714562/0.336409 | 0.03030854/0.007333428 | 0.06495282 | 2.75 | 3 | 1.5215 | 8934 |

There were 47 substitutions across 42 groups. Some cutoffs are narrow,
others move by much more than an FP32 rounding step. Sparse attention
changes were permutations only on this short input. The experiment
demonstrates sensitivity to arithmetic and BF16 rounding amplified by
routing. No checkpoint reinterpretation, new compression or change to
model composition was needed to reproduce the flip. A shared error
in both paths remains possible. This evidence cannot select a production
arithmetic profile or justify relaxation of a gate.

### Crossing the original expert sets

At 5683876 the core-1 CPU replay checks both original capture hashes
and runs all five teacher-forced positions. The recipient computes its
own logits, normalization, expert outputs and subsequent state. Only
the selected expert identities are imported from the other capture.
Use each of the 140 donor sets, including the 98 unchanged sets. This
prevents an earlier intervention from changing a later selection.
Either rerank the ten within each set by the current biased FP32 scores
or also import their order. A fixed donor schedule is a diagnostic
change to model semantics. It is never available to inference.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B test/nano_route_intervention.py "$ROOT" "$ORDERED" "$WIDE" free.bin --recipient ordered >free.log
python3 -B test/nano_route_intervention.py "$ROOT" "$ORDERED" "$WIDE" ranked.bin --recipient ordered --swap membership >ranked.log
python3 -B test/nano_route_intervention.py "$ROOT" "$ORDERED" "$WIDE" fixed.bin --recipient ordered --swap order >fixed.log
python3 -B test/nano_profile_delta.py "$ORDERED" ranked.bin >ranked.json
python3 -B test/nano_profile_delta.py "$ORDERED" fixed.bin >fixed.json
python3 -B test/nano_route_rounding.py ranked.bin fixed.bin --orders
```

Repeat with recipient `wide`, fresh outputs and `"$WIDE"` first in the
two paired comparisons. The intervention commands intentionally retain
the comparator's failing exit on changes. Use `nano_trace_summary.py`
with `--five` to verify complete logs. The free ordered replay matched
all 46001210 checks and reproduced the original hash. Free wide replay
failed one exact FP32 state check at position 3, sublayer 41, index
127037. All five vocabulary vectors and all selections matched its
original GPU capture.

| Recipient | Donor | Slots changed, reranked / fixed | Fifth ID | Margin | KL from recipient | KL from donor |
|---|---|---:|---:|---:|---:|---:|
| Ordered | Wide | 297 / 295 | 33852 | .165168 | .013418 | .005711 |
| Wide | Ordered | 282 / 295 | 33852 | .111903 | .010880 | .004108 |

In both directions the donor changed precisely 42 memberships with
47 substitutions. Reranking changed 201 slots relative to wide donor
order and 181 relative to ordered donor order. The order comparison at
50e6925 found identical residual streams and logits within each pair
despite these permutations. All KL values are in nats with the named
baseline as the first argument. The full wide membership schedule
suffices to change the ordered winner. Restoring ordered membership
on wide does not restore 3980. The differences outside expert selection
also matter. This comparison cannot determine an official winner.

At bb4999b repeat each recipient with `--swap first` and a fresh output.
Locate the first unequal membership, require identical pre-intervention
gate logits to the recipient and change only that group. Return to free
selection immediately. Both captures first differ at position 0,
sublayer 50, slot 9. Ordered replaces 194 with 130. Wide does the reverse.
Every other changed selection follows from the decoder's own outputs.

| Recipient | Changed sets including intervention | Changed slots | Fifth ID | Margin | KL from recipient |
|---|---:|---:|---:|---:|---:|
| Ordered | 5 | 33 | 3980 | .082343 | .002072 |
| Wide | 4 | 42 | 33852 | .140728 | .002127 |

Both retain all five original winners. The earlier [single GDP gate
change](#propagating-only-one-changed-value) also exchanges 194 for
130 at that site but flips the fifth prediction. Forcing the first
substitution in isolation does not reproduce that effect.

## Capturing the official path

A reference capture is unnecessary to reproduce the flip. To determine
**which logits the unmodified Mistral backend produces**, the available
alternatives leave specific gaps. The NeMo loop uses a different
reduction order and no full official packed expert kernels. GGUF
conversion changes projection handling. spark.cu uses its own kernels.
The official capability check above prevents a run of that packed
backend on either lab GPU. An existing independently captured file with
the same provenance would suffice. Do not select a profile by majority
vote among arithmetic variants.

Use a separate, operator-reserved idle Linux GPU, TP=1. The
[pinned upstream requirements](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/README.md#requirements)
list H100/H200 or B200/GB200/B300/GB300, Python 3.11–3.14,
CUDA 13.x (13.2 tested), PyTorch 2.14.0, FlashInfer 0.7.6.post1
and mistral-common >=2.0.0rc1. Use NumPy and an unmodified editable
build of Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`
with its CUDA requirements and device-specific kernels. Prepare the
environment offline before taking the reservation. Supply the complete
local nine-file checkpoint, this source tree and a new private output
path. Set `CUDA_RUNTIME_PATH` to the required library search path and
`INKLEBERRY_TEST_GPU_UUID` to the approved device. Keep the reservation
through cleanup and check device processes and service state afterward.

```sh
umask 077
export INKLEBERRY_TEST_TIMEOUT_SECONDS=1800
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_official_capture.py "$ROOT" "$OUTPUT"
python3 -B test/nano_logits.py --raw-reference "$OUTPUT/logits.f32" "$ORDERED"
python3 -B test/nano_logits.py --raw-reference "$OUTPUT/logits.f32" "$WIDE"
```

The optional script verifies the local checkpoint and editable checkout,
uses one eager worker with no prefix reuse or speculation and hooks the
decoder logits processor after warmup. It copies each unmodified FP32
row before forcing the next supplied ID. It checks prompt and generated
IDs, shape, finiteness, final greedy result and row count before writing
`logits.f32` and `manifest.json`. Preserve the worker log recording
kernel selections and package versions. The script starts no endpoint.
CPU-only `test/nano_official_controls.py` passed two tests with plain
and wrapped mock modules, including wrong shapes, NaN and missing
rows. Real official worker invocation and its hook remain unverified.

## Official operator execution on SM120a

The packed expert restriction does **not** prevent testing independent
Triton operators. At 8e77845 on core-1, Python 3.12, PyTorch 2.14.0+cu130,
Triton 3.8.0 and NumPy 1.26.4 ran Mistral's score-space top-k,
residual write and clamped square directly. The optional harness verifies
the three external file digests, then loads only the reviewed functions.
Supply the NVIDIA directory of the pinned Apache-2.0 Mistral source as
`MISTRAL_OPS`. Keep CUDA and Triton caches in the isolated workspace.
Use the same locks, guard, private output permissions and teardown checks
as the connected GPU runs. Set `R_ONLY` to the R control above.

```sh
umask 077
export TRITON_CACHE_DIR="$PWD/.triton" CUDA_CACHE_PATH="$PWD/.cuda"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export INKLEBERRY_TEST_TIMEOUT_SECONDS=900
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_mistral_ops.py "$ROOT" "$MISTRAL_OPS" \
    "$ORDERED" "$WIDE" "$R_ONLY" --curve curve.bin
```

The check **failed**. Each run uses the captured router logits, incoming
streams and branch updates for its own path. The residual kernel runs
with PDL off, FP fusion disabled, 16 warps, no second read and no FP8
writeout. Only its updated streams are compared. The first stream miss
on all three paths is position zero, sublayer 30, entry 1912. This
comparison is distinct from the first split between ordered and wide.

| Inputs | Ordered ID mismatches / 1400 | Weights outside 2e−7 | Maximum weight error | Unequal stream entries / 1843200 | Maximum stream error |
|---|---:|---:|---:|---:|---:|
| Ordered |0|2|2.38419e−7|56|0.015625|
| Wide |0|1|3.57628e−7|60|0.015625|
| R only |0|2|2.38419e−7|53|0.03125|

At sublayer 38 the Mistral writer reproduced each profile's own
entry 1254. At 52 on R inputs it gave 0.07080078125, matching the
ordered writer instead of 0.0703125. The official router's generated
PTX uses approximate base-2 exponentiation, division and a parallel
sum. The ordered implementation uses a rounded exponential and
serial sum. ID agreement does not imply identical weighting.

The exhaustive clamped square check differed on seven of 32640 finite
nonnegative BF16 codes (13576, 13592, 13608, 14728, 14744, 14760, 16561).
At 642624c the second guarded run reproduced these differences and saved
the private curve before reporting failure. Its SHA-256 was
`ab6a041a85588695311951c5bc61087f54904551dfba721c2de1a2b69a1d7cb8`.
Run the following offline even when the previous differential fails.

```sh
python3 -B test/nano_activation_effect.py "$ROOT" "$ORDERED" curve.bin
```

The independent W1 reconstruction and original scalar activation matched
the ordered trace. Substituting the official curve changed 133 of
819200 activations across 24 dense or shared feeds. All 24 converted
to identical dynamic MXFP8 vectors. With unchanged W2 weights the inputs
are therefore identical. The activation gate still fails. This rules
out those local differences as a source of the flip for these inputs.
No result here covers the routed expert activation or the full official
decoder. Both guarded launches released GPU 0 and left services unchanged.

At 4e3b474 the ordinary and wide lanes, executor and chat linked on
x86-64 with CUDA 13.5. Each executable contained ten sm_121a device
images verified by cuobjdump. GB10 execution remains pending.

### Mistral fallback recurrence

At bfedddf on core-1 the same guarded PyTorch and Triton environment
also executed the Mistral fallback recurrence with FP32 state and the
official grouped RMS kernel. Supply the pinned fork's NVIDIA `gdp.py`
and [FLA operators](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/third_party/flash_linear_attention/ops)
`fused_recurrent.py` and `layernorm_guard.py` together in a private
directory. Preserve the upstream notices on these external files,
including vLLM's Apache-2.0 and the retained MIT attribution to Songlin
Yang and Yu Zhang. No source was vendored. The test verifies file
digests and loads just the reviewed functions. It binds the default
`tl.exp` from `op.py`, with fast ops disabled.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_mistral_gdp.py "$ROOT" "$MISTRAL_OPS" "$ORDERED" "$WIDE"
```

The test holds each trace's convolution input to the recurrence fixed.
It reconstructs gate and decay projections with the ordered NumPy
profile. The Mistral functions expand the three updates, apply decay
once and read on the last update. For every GDP mixer, slot one evolves
for all five positions and slot zero must remain empty. This tests the
FLA fallback explicitly, independent of automatic backend selection.
It does not execute the FlashInfer Cake kernel, an official full-model
prefill or the packed expert backend.

| Inputs | Max state error | Mean state error | Entries above 2e−6 | Unequal gated values | Max gated error |
|---|---:|---:|---:|---:|---:|
| Ordered |1.907349e−6|7.90517e−10|0 / 31457280|47 / 245760|0.00390625|
| Wide |1.430511e−6|4.93587e−10|0 / 31457280|27 / 245760|0.001953125|

The exact differential **failed**. At the position zero, sublayer 38
boundary the official fallback produced −0.181640625 for channel 43
on both input sets. This agrees with wide there, whereas the NeMo CPU
loop agrees with ordered. The Mistral residual writer separately agrees
with ordered at the R-only split at 52. Different rounding decisions
at different boundaries make either wholesale promotion unjustified.
The GPU process exited, both cards returned to idle and service state
was unchanged.

## Routed expert precision on SM120a

The earlier 42 changes compare two **BF16-input** expert profiles.
Their independent replays cannot answer whether MXFP8 expert inputs
would leave decisions unchanged. They do not. This is a separate
experiment using the same checkpoint and teacher-forced tokens.

### Which boundaries does the pinned implementation use?

The Mistral fork above pins `flashinfer-python==0.7.6.post1` in
`requirements/cuda.txt`. Its NVIDIA `flashinfer_cutedsl_mxfp4_moe.py`
lines 103–110, 214–246 and 322–337 use unit weight multipliers, dynamic
MXFP8 inputs, W4A8, swap-AB, routing after W2 and fused finalization
for one token. The routing weights are FP32 (`moe.py:121–123`).
`vllm/model_executor/layers/fused_moe/utils.py:412–425` selects
32-element groups.

Source review used the [PyPI archive](https://pypi.org/project/flashinfer-python/0.7.6.post1/#files),
SHA256 `17ba456befb092d4a20a23c2ac52a9b11335ab5c024b15476d69c06c20541f79`.
The reviewed swap-AB kernel carries NVIDIA's BSD-3-Clause notice.
No FlashInfer code was installed, run or copied into the project.

* Under `flashinfer/fused_moe/cute_dsl`, `fused_moe.py:992–1008,1425–1464`
  selects the swap-AB functions. In `blackwell/moe_swap_ab_kernel.py:632–655`
  the clamp and square operate on FP32 accumulator pairs.
  `common/kernel_utils.py:176–179,215–221` uses twice a sigmoid minus
  one with approximate reciprocal. The FP32 diagnostic below uses
  binary64 tanh rounded to FP32 instead. No fast math was enabled.
* The same kernel at 736–743 chooses an E8M0 scale from the peak
  times the FP32 reciprocal of 448. In
  `flashinfer/quantization/quantization_cute_dsl_utils.py:159–238`
  a scale byte of zero gives an inverse multiplier of zero. The
  separate Torch reference treats zero as exponent −127.
* `blackwell/moe_swap_ab_kernel.py:509–515,783–804,1113–1138`
  weights the W2 accumulator before BF16 conversion and adds BF16
  pairs atomically. This does not specify a unique serial order.
  Our controls keep W2 rounding and selection-order FP32 reduction
  unchanged. Neither simulates a complete FlashInfer execution.

### Matched input conversions

`nano-a8-lane-check` at a9dd769 converts the projected latent and the
squared activation separately with the existing ordered MXFP8 codec.
`nano-a8-f32-lane-check` at 1b5b305 also removes BF16 rounding of W1,
the clamp and square. Each target has its own binary. Both use the
original model mapping, stream and history owner. Neither changes the
ordinary provider. On core-1 with CUDA 13.5 both passed cancellation,
retry, context bounds, reset and bitwise last-logit agreement between
prefill/decode and token steps. Each used 254934288 workspace bytes
and 63410176 history bytes. Both SM121a images were cross-compiled
and inspected only.

| Left → right | First changed membership (position, layer) | Changed groups / 140 | Exchanges | Reordered sparse slots / 120 | Fifth KL (left ‖ right) | Top-10 overlap |
|---|---|---:|---:|---:|---:|---:|
| Ordered → A8 | 0, 16 | 79 | 155 | 8 | 0.08205397 | 6 |
| Ordered → A8 FP32 | 0, 14 | 83 | 158 | 12 | 0.05663864 | 8 |
| A8 → A8 FP32 | 0, 14 | 80 | 124 | 4 | 0.05024626 | 8 |

A8 chose 1468, 1010, 1032, 1010, 1682. A8 FP32 chose 1035, 1010,
1032, 1010, 33852. Its first margin was 0.00125313. Fifth margins
were 0.00199127 and 0.09749603 respectively. Agreement with wide
on the last token does not resolve the first-token disagreement.

| Rank | A8 ID | Logit | A8 FP32 ID | Logit |
|---:|---:|---:|---:|---:|
|1|1682|8.062805|33852|8.196003|
|2|1266|8.060814|1049|8.098507|
|3|1050|8.008087|1097|8.082375|
|4|1115|7.988119|3704|8.071486|
|5|1097|7.972291|1050|8.014763|
|6|1049|7.884769|2104|7.959187|
|7|3704|7.830146|3980|7.917891|
|8|3980|7.715946|1115|7.752381|
|9|2104|7.681271|1065|7.690169|
|10|33852|7.557627|1110|7.689148|

At 60d7c11 `test/nano_expert_boundaries.py` verified identical inputs
through the first routed latent (position zero, layer 5) and exactly
reconstructed all ten expert rows and their weighted sum for each
capture. Changing just W1 input conversion changed 640/768 sum entries.
Changing just W2 input conversion changed 764. Both together changed
765. Removing intermediate BF16 rounding on A8 changed 766 more
relative to A8. Thus the earliest change precedes routing divergence.

For that A8 FP32 block, the probe also held unrounded W2 products fixed,
weighted them before BF16 rounding and bounded every serial order of
ten BF16 additions. For each subset and possible last term it propagates
the two endpoints, since rounded addition is monotone. A four-term
cancellation fixture checks this against exhaustive permutations.
All 768 channels had a nonzero range, maximum width 0.0029296875.
Reversing the ten terms changed 444 channels. Thirteen FP32-control
sums fell outside the corresponding per-channel ranges. These bounds
do not assert that every combination is realizable by a GPU schedule.

### Independent quantization check

At f1412b2, CPU Torch 2.12.1 replayed the pinned fork's
`vllm/model_executor/layers/quantization/utils/mxfp8_utils.py:40–87`.
The harness verifies the module digest and executes only
`_mxfp8_e4m3_quantize_torch` without swizzling. It keeps the captured
latent, ordered weights and dot products, recomputes the clamp with
Torch and feeds the reconstructed Torch values into both products.
Across 5841920 inputs, seven differed from the device zero-group rule
(maximum 2.63311e−36, first at position 0, layer 7, slot 0, W2 input
1776). One differed from the unbounded mathematical scale
(maximum 2.86986e−42, layer 23, slot 4, input 3344). The exact
conversion comparison **failed**. All 1400 final expert rows matched
the A8 FP32 capture exactly. This distinguishes a real scale-policy
difference from the much larger effect of introducing A8.

Use the same guarded launch procedure as the original lane, with
`NANO_FIVE=1` and separate new private trace paths. Replay offline
with the reviewed source and read-only checkpoint.

```sh
python3 -B test/nano_expert_boundaries.py "$ROOT" "$ORDERED" "$A8" "$A8_F32"
python3 -B test/nano_mistral_mx.py "$MX_SOURCE" "$ROOT" "$A8_F32"
python3 -B test/nano_connected.py unused "$ROOT" --trace "$A8" --five --expert-a8
python3 -B test/nano_connected.py unused "$ROOT" --trace "$A8_F32" --five --expert-a8-f32
```

Append `--device-diagnostic --free-running` to each connected replay
for independent propagation of rounded arithmetic. Keep raw logs private.

Both rounded replays matched all 46001210 comparisons exactly, including
the five logit vectors and top tens. KL was zero at each position.
The higher-precision gates **failed** on both images.

| Field | A8 misses | A8 FP32 misses |
|---|---:|---:|
| Convolution | 1 | 1 |
| Recurrent state | 1 | 0 |
| Gated | 43 | 39 |
| Feed input | 4 | 3 |
| Dense activation | 26 | 26 |
| Residual streams | 25 | 25 |
| Attention | 17 | 18 |
| Router weights | 1 | 1 |
| Total | 118 | 113 |

A8 peak state error was 2.00714e−6 against 2e−6. Maximum weight
errors were 2.22021e−7 and 2.16449e−7 against 2e−7. Neither profile
passes by rounding a metric for display. These replays keep captured
block inputs at the specified comparison boundaries. Zero KL on the
rounded replay cannot qualify an official arithmetic profile.

## Binary64 GDP carry control

At 2a6244d the private `nano-carry-lane-check` image combines the
existing wide operators with a binary64 convolution sum and SiLU,
and a separate binary64 recurrent row retained between tokens.
It keeps BF16 convolution outputs and an FP32 state observation.
Only this diagnostic allocates the extra rows, inside both existing
transactional banks. For five positions the history charge changed
from 63410176 to 164073472 bytes. Workspace remained 254931088 bytes.
This differs from Mistral's default FP32 recurrence.

The first run at 2e3ef17 failed before the first history commit. The
original finite check interpreted double storage as pairs of floats.
The revised diagnostic scans history and the observation as floats
and the carry as doubles. A deliberate infinity in the last element
of the last mixer now returns IFN_FORMAT at position zero without
publishing state. Retry, cancellation, capacity rejection, reset and
prefill followed by decode passed on SM120a. Both architectures built.
The trace SHA256 is
`d11d944b0a5c96ff931331a88b2bfdd2e1c298ce50399e9c560a0ed7289b3993`.

**All 46001210 higher-precision comparisons passed** on this image
with the existing limits. These are local comparisons at the specified
captured boundaries. Convolution and gated errors are against unrounded
values with the original BF16 error bounds.

| Field | Count | Maximum absolute error | Mean absolute error | Maximum relative error |
|---|---:|---:|---:|---:|
| Convolution | 2703360 | 0.0942383 | 8.25165e−5 | 0.00389103 |
| Gated | 245760 | 0.246413 | 0.000452789 | 0.00388973 |
| State | 31457280 | 4.29198e−7 | 1.11938e−10 | 5.96001e−8 |
| Expert weights | 1400 | 1.80119e−7 | 2.07207e−8 | 2.98740e−7 |
| Logits | 1310720 | 0 | 0 | 0 |

The separate free-running exact replay **failed** at two state
observations. The per-token checks of all expert IDs, sparse IDs,
logits and ordered top tens passed with KL zero. At de906e8 the
decimal replay recomputed each affected row from zero, using captured
inputs and convolution results. At 60 and 100 digits all 128 entries
of each row round to the observed FP32 values. This supports the GPU
rounding at these entries and does not change the exact test result.

| Position | Layer | Flat index | Absolute difference | Distance to FP32 midpoint in ULP |
|---:|---:|---:|---:|---:|
| 3 | 16 | 92677 | 1.81899e−12 | 7.77819e−8 |
| 3 | 66 | 24491 | 4.44089e−16 | 0.00723291 |

Relative to wide, the first non-state difference is a convolution at
position zero, layer 45. There are 29 changed membership groups. All five
greedy IDs match wide. Fifth token 33852 leads 3704 by 0.169558, with
nine top-ten IDs in common and KL(wide ‖ carry) 0.00847152.

```sh
python3 -B test/nano_connected.py unused "$ROOT" --trace "$CARRY" --five
python3 -B test/nano_connected.py unused "$ROOT" --trace "$CARRY" --five --carry-diagnostic --free-running
python3 -B test/nano_state_rounding.py "$ROOT" "$CARRY" 3 16 92677 --carry
python3 -B test/nano_state_rounding.py "$ROOT" "$CARRY" 3 66 24491 --carry
```

## External spark.cu capture on core-1

The earlier source-only assessment is superseded for the five-token
SM120a comparison. At 9016fc5 the isolated external consumer compiled
with the MIT source at 8f84f48030416ac967a8b6b0ae47247e3a1d873e.
The source archive contained `LICENSE` and `src` only. No upstream
automation or server ran. No external object is linked into Inkleberry.
The signed consumer invokes `forward_trunk` with T=1, explicit positions,
slot zero and one reset per sequence. Native MXFP4, ten experts, FP32
state and the original projection configuration are retained. The
consumer disables half2 FP8, MTP loading, prefix snapshots, CUDA graphs
and INT8 wide residual prefill. The legacy indexer is explicit. No
derived weights, shortlist or preset. Build separately with CUDA 13.5
and GCC 13 on the verified checkout.

```sh
nvcc -gencode arch=compute_120a,code=sm_120a -O3 -std=c++17 -Isrc \
  -Xcompiler -pthread -DCHONK_EXACT_MATH=1 --fmad=false src/model.cu \
  "$IFN/test/nano_spark_capture.cu" src/safetensors.cpp -lcublas -lcublasLt -o capture
```

Only after verifying the checkpoint and acquiring the approved exclusive
reservation, with the selected UUID exported, a private output directory
and no SPARK_SHORTLIST, run the guarded consumer. Store results outside Git.

```sh
SPARK_LEGACY_INDEXER=1 python3 -B "$IFN/tools/run_cuda_smoke.py" "$CUDA_ROOT/lib64" \
  ./capture "$ROOT" "$PRIVATE/capture.bin"
python3 -B "$IFN/test/nano_spark_compare.py" "$ROOT" "$PRIVATE/capture.bin" \
  "$ORDERED" "$WIDE" "$A8" "$A8_F32" "$CARRY" > "$PRIVATE/comparison.json"
```

The measured build used separate compilation with the same device flags.
File SHA256 `3967634f64f663434d90659ab73fb130700473a94f79ae673467ec0f75cd27f9`.
At d47923b the reader validated all five embeddings, all 72 sublayer
tags per token, final streams and tap readouts. Truncation, a malformed
first tag and a nonfinite logit were rejected on synthetic data.
Taps disable some fusion in `model.cu:9024–9029`. All 1310720 logits
matched the untapped runs on both sides exactly. All five native
profiles differ from spark.cu at all 200 block endpoints. The first
endpoint at layer zero differs in 3697/9216 channels, max 0.0703125,
mean 0.00539419. The first mismatching stream entry is channel zero.

The external greedy sequence was 1035, 1010, 1032, 1010, 1050. Fifth
margin 0.05554771. KL is computed over the vocabulary with spark.cu
as the left distribution. All differences here are cross-engine.

| Native profile | Greedy agreement | Fifth KL | Fifth top-10 overlap | Fifth max absolute | Fifth mean absolute |
|---|---:|---:|---:|---:|---:|
| Ordered | 3/5 | 0.116739 | 4 | 2.51702 | 0.349973 |
| Wide | 3/5 | 0.115354 | 6 | 2.30064 | 0.315709 |
| A8 | 3/5 | 0.064580 | 7 | 1.77709 | 0.244386 |
| A8 FP32 | 4/5 | 0.081215 | 6 | 2.28328 | 0.265508 |
| Carry | 3/5 | 0.119437 | 5 | 2.51410 | 0.329379 |

| Rank | External token | Fifth logit |
|---:|---:|---:|
|1|1050|8.368691|
|2|2104|8.313144|
|3|1097|8.209055|
|4|3704|8.202607|
|5|1049|8.194547|
|6|1682|8.023549|
|7|1010|7.988559|
|8|1115|7.821805|
|9|35909|7.814637|
|10|1332|7.751257|

These observations rule out using the external greedy token as a
tie-breaker between the two initial controls. They do not establish
official Mistral output or performance parity.

## Earlier cross-engine divergence and repeatability

The exact three-way repeat above applies only to the original binary
and capture. For a second experiment on core-1 a private copy of
spark.cu model.cu was instrumented immediately before the first GDP
writer (after line 9128). With a tap, block zero and T=1 only, synchronize
the model stream and observe the normalized input, QKVZ, decay/beta
projections, recurrent state, gated vector and projected update in that
order. State is FP32, other taps BF16. The original translation unit
had SHA-256 `d9945921c7253890b598bcc83ea925da4f3c1a44bcbaadbb07b7ddedffe7f7bb`.
The instrumented copy had SHA-256
`928b76f32a4373375c78c5720f6179af3f9c6d7809868a1798d6cf68998c4b99`.
No external sources or weights were added to the library.

Two runs retained all five greedy IDs. In run one the ordinary pass
matched the pristine capture, but the tapped and reset passes differed
at all 262,144 fifth logits (peak 0.0954201, KL 0.000200843). The first
changed block endpoint on the tapped pass was position 4, sublayer 36,
293 channels. In run two ordinary and reset reproduced that drift.
The tapped pass differed from the pristine run starting at position 1,
sublayer 48, three channels, with peak logit error 0.106418 over the
sequence. The observation does not identify a cause. The whole-sequence
identity check in `test/nano_spark_first.py` remains failed. The first
token matched across captures, including all 40 residual endpoints.

On that token the embeddings agree. At the first normalized read,
the three channels below differ. Mistral's pinned Triton read, the
instrumented external engine and the FP64 calculation rounded to BF16
agree on all 3072 channels. The native ordered, wide and residual-only
controls share the same serial FP32 RMS here.

| Channel | Native | Mistral, external and FP64 |
|---:|---:|---:|
|613|−1.2890625|−1.28125|
|1533|−0.1611328125|−0.16015625|
|2179|−0.64453125|−0.640625|

The first external versus ordered QKV tensors differ in 1162 of 16896
elements. The state differs in 195238 of 196608 (peak 0.000360053),
the gated vector in 304 of 1536, and the update in 666 of 3072.
With the respective captured updates the independent native writer
reproduces the native dense input and the complete two-write endpoint.
At the external post-GDP tap it differs by 0.0001220703125 in one
channel (7613). The post-GDP tap precedes the dense write.

At f19af5f `test/nano_mistral_ops.py` ran Mistral's read with WRITE
disabled and fixed incoming streams at every mixer. An independent
serial replay matched all native reads exactly. Changing just the
sum of squares from serial to adjacent pairs changes the initial sum
from 0.03222613409161568 to 0.03222629055380821 (FP64
0.03222629244142804) and removes the three initial differences.
Each column below counts BF16 mismatches against the official read
on the same 614400 values per row.

| Captured inputs | Serial | Pairwise | FP64 |
|---|---:|---:|---:|
| Ordered |242|1|6|
| Wide |219|2|6|
| Residual-only |235|0|4|

These are local substitutions, with no downstream propagation.
The shared first read cannot explain the original ordered versus wide
split. Their first propagated difference remains at sublayer 38.

## Propagation and packed arithmetic controls

At 5f12d6f the separate `nano-tree-lane-check` image changes only the
residual RMS sum order, including shortcut, latent and final RMS.
A binary carry folds each complete pair on device. NumPy pads an
independent complete tree in `test/nano_connected.py --pairwise-rms`.
The original serial control remains the default. CUDA 13.5 produced
SM120a and SM121a images on x86-64. Only SM120a ran. The guarded
five-token test passed cancellation, retry, bound, reset and exact
prefill versus decode, with 254931088 workspace and 63410176 history
bytes. On the first token both external instrumented runs now agree
exactly with this control's normalized input, QKV, gated vector and
update. The state still differs in 141657 entries (peak 8.94e-8,
mean 2.27e-10).

The pairwise lane chose 1468, 2142, 1032, 1010 and 2104. Fifth margin
0.12815666. Relative to ordered, 84/140 expert memberships changed
at the group level. Relative to wide, 83/140 changed. The first
ordered ID vector difference for both comparisons was position zero,
sublayer 5. Fifth KL from ordered was 0.11394819 (six top-ten IDs
shared) and from wide 0.09725961 (four shared).

| Rank | Pairwise token | Fifth logit |
|---:|---:|---:|
|1|2104|8.779839|
|2|8683|8.651682|
|3|3704|8.519419|
|4|1097|8.447319|
|5|1073|8.440151|
|6|1065|8.268206|
|7|21424|8.226013|
|8|35909|8.129876|
|9|1049|8.118611|
|10|1266|8.037284|

At 36d0333 the local differential reconstructed the reduction layout
observed in the SM120a Triton 3.8 read kernel. Each of 512 lanes
takes eight adjacent BF16 values, adds even and odd FP32 squares
separately, then combines them. XOR exchanges reduce 32 lanes and
then 16 warps. On the same three fixed-input traces, separate FP32
square root and division missed 2/2/1 values. With Torch GPU rsqrt
the reconstructed reads matched all 1843200 official values. This
result is specific to the observed compiler, layout and device.
The complete official operator comparison still fails, including
the original writer and expert weight differences.

At b301920 the free-running NumPy pairwise replay matched all
46001210 captured entries exactly. The higher-precision gate failed
on 126 entries (41 gated, 23 activations, 23 index queries, 19 stream
elements, 15 attended, three feed reads, one convolution, one expert
weight). Maximum state error 1.384e-6 remained inside 2e-6. Neither
gate was changed.

### Checked packed residual image

The separate 5f60e62 `nano-packed-lane-check` image uses the observed
4096-element RMS tile for widths 2049–4096 and fast device sigmoid
for writer coefficients. It retains the original stream mix and
narrow RMS. This is an independently implemented diagnostic of
compiler-specific arithmetic. It uses no copied upstream kernels.
Both targets compiled with CUDA 13.5 on x86-64. cuobjdump confirmed
the SM121a image. Only the guarded SM120a image ran. The same workspace
and history sizes, cancellation, retry, bounds, reset and exact
prefill versus decode checks passed. The greedy IDs were 1468, 1010,
1032, 1266 and 1050. Fifth margin 0.15562344. Fifth KL from ordered
was 0.13365123 (four top-ten IDs shared) and from wide 0.13020824
(six shared). Membership changed in 94 groups versus ordered and
92 versus wide. The fifth ID alone agrees with the pristine external
fifth decision. The full sequences differ.

| Rank | Packed residual token | Fifth logit |
|---|---:|---:|
|1|1050|8.110551|
|2|1682|7.954927|
|3|1266|7.910408|
|4|3704|7.841475|
|5|1049|7.823264|
|6|1115|7.720956|
|7|35909|7.559351|
|8|2286|7.544800|
|9|3980|7.513132|
|10|1097|7.479619|

At 2f1a543 the official read and write kernels consumed each block's
captured incoming streams and updates on SM120a. The feed read follows
the official attention write, so it includes any propagation through
that write. The counts are mismatched entries, with a 2e-7 absolute
gate on weights and exact agreement required elsewhere in the table.

| Input trace | Mixer / 614400 | Feed / 491520 | Endpoint / 1843200 | IDs / 1400 | Weights / 1400 |
|---|---:|---:|---:|---:|---:|
| Ordered |242|164|56|0|2|
| Pairwise |2|6|63|0|2|
| Packed residual |0|0|0|0|3|

The packed residual result isolates one reproducible source of
disagreement. It does not validate the GDP, expert, sparse or readout
arithmetic of that trajectory. The exact ordered serial replay is
also expected to reject the other two images. No default was changed.

### Optional official endpoints

At fdfd65a add `--blocks` to the guarded official capture command
above to request a second pass in the same eager worker. Forward hooks
on the pinned decoder layers (`nvidia/model.py:818–822`) snapshot
the three output streams before another layer can modify them. The
capture requires the identical five logit rows and sampled IDs before
publishing `blocks.f32` and its manifest digest. Keep all outputs private.
Compare with the 8e2dd2a reader, for example

```sh
python3 -B test/nano_logits.py --raw-reference --blocks "$OUTPUT/blocks.f32" \
    "$OUTPUT/logits.f32" "$ORDERED"
```

The position-major file holds five positions by 40 blocks by 9216
little-endian FP32 values. The reader reports all endpoints and exits
nonzero on any changed residual or greedy disagreement. Three CPU
mock hook tests and eight trace controls passed. Repacking the native
packed capture reproduced all 205 records. Comparing that repack
with ordered found the first changed residual at position 0, sublayer
0, channel 13 and first greedy change at position 3. This validates
the reader only. An official model capture remains unavailable.

### Router weight adjudication

At 79e9bed the stable sigmoid and serial FP32 normalization replay
matched all 4200 native weights exactly. With captured logits and
matched expert IDs, recompute sigmoid and normalization in FP64 without
the ranking bias. Of the 1400 packed-trace weights, native had zero
violations against FP64 (peak 1.931e-7), official had one (2.052e-7).
All three native versus official failures were at position 2.

| Sublayer | Expert | Native | Official | FP64 |
|---:|---:|---:|---:|---:|
|27|449|1.368996143|1.368995905|1.368995950|
|36|72|1.465117812|1.465117574|1.465117682|
|66|5|1.194650531|1.194650769|1.194650564|

Replacing only the serial sum with the observed 16-lane tree reduces
the packed trace's three cross-engine failures to zero, peak 1.788e-7.
The same substitution leaves two failures on pairwise inputs and one
on ordered. With the direct Torch GPU sigmoid and tree the respective
counts are zero, zero and two. Against FP64 the native and official
implementations each fail once on ordered, and once and zero times
respectively on pairwise. The 2e-7 gate remains unchanged. These
counterfactuals establish sensitivity to normalization order. They do
not justify picking a router by its result on one trace or changing the
ordinary path.

## Router arithmetic through the connected lane

At 773c27d the private `nano-packed-route-lane-check` target reuses
the packed residual image and substitutes only the checked router
object. It uses fast FP32 sigmoid and division and a zero-padded
16-element FP32 reduction in descending strides 8, 4, 2, 1. Selection
is still serial with score-space bias, lower ID first on ties and no
bias in the weights. This emulates the arithmetic seen in the pinned
Triton kernel without importing any source or changing the ordinary
router. The separate `nano-tree-route-cuda-check` runs the existing
M4d fixture, including invalid counts, nonfinite bias, a near tie,
cancellation and retry. SM120a and SM121a compiled with CUDA 13.5 on
x86-64. Only SM120a executed, guarded on core-1.

The M4d fixture passed all 512 logits and ten ordered IDs. Weight
maximum absolute error 2.98e-8, mean 1.79e-8. All 7680 individual
and 768 aggregate BF16 values matched. The five-token lane passed
cancellation, retry, context bound, reset and exact prefill/decode.
Compared with the packed residual image it preserved all five greedy
IDs and all 120 selected sparse slots. The fifth margin fell from
0.15562344 to 0.05976486. KL from packed residual was 0.00259332,
with nine fifth top-ten IDs shared.

| Rank | Router control token | Fifth logit |
|---|---:|---:|
|1|1050|8.070917|
|2|1682|8.011152|
|3|3704|7.872730|
|4|1049|7.855388|
|5|1266|7.852959|
|6|1115|7.591867|
|7|1097|7.590499|
|8|35909|7.517449|
|9|2286|7.473165|
|10|1332|7.415928|

Weight values differed at 910 slots across all 140 groups, including
downstream changes. At position 0 sublayer 14 one aggregate element
changed and normalized values differed, but the up projection agreed.
At position 1 sublayer 52 one aggregate element changed, 32 projected
values differed and six stream values changed. Expert outputs first
differed at position 1 sublayer 54. Nine groups changed order or
membership. Four of those changed membership.

| Position | Sublayer | Removed | Added |
|---:|---:|---:|---:|
|1|57|52|307|
|1|61|320|92|
|2|64|338|256|
|4|61|299|68|

At b3f83c4 the pinned Triton kernels ran against the new trajectory
on SM120a. All 614400 mixer inputs, 491520 feed inputs, 1843200 output
stream elements, 1400 expert IDs and 1400 weights matched exactly on
fixed inputs. Peak weight error against FP64 was 1.40631e-7 for both
implementations. This is local operator agreement. It cannot certify
the upstream inputs, full model or FP64 agreement on other traces.

The intervention in `test/nano_mistral_ops.py` first reproduces each
native sum from the stored BF16 W2 outputs and the captured weights,
including the exact sequence of FP32 additions. Substitute the official
weights, then separately FP64 reference weights rounded to FP32, leaving
all ten expert rows fixed. Each column of sums compares 107520 BF16
elements. The fixture catches a one-ulp weight perturbation on a BF16
rounding midpoint. All nine CPU controls passed.

| Inputs | Weight differences vs official / 1400 | Changed sums, official weights | Changed sums, reference weights |
|---|---:|---:|---:|
| Ordered |827|11|13|
| Packed residual |823|3|2|
| Packed residual and router |0|0|4|

The multi-profile test still exits nonzero. Its original independent
serial checks, alternate arithmetic comparisons and activation test
remain active. This experiment keeps the ordinary expert reduction
and does not simulate the FlashInfer atomic finalizer.

## Weighted W2 before BF16 rounding

The 9d300ab `nano-a8-sum-lane-check` image pairs with
`nano-a8-f32-lane-check`. Both use dynamic MXFP8 expert inputs,
MXFP4 checkpoint weights and FP32 W1 and clamp. Only the W2 reduction
changes. Multiply the FP32 W2 result by its route weight before
rounding to BF16, then round each addition to BF16 in selection order.
Keep the unweighted BF16 row as an observation. This is one possible
addition order, without claiming the scheduling or accumulation
behavior of any particular FlashInfer launch. Neither image is an
installed provider.

At 2cd1a3f the guarded SM120a five-token run passed cancellation,
retry, context bound, reset and exact prefill/decode, using 254934288
workspace and 63410176 history bytes. CUDA 13.5 produced both SM120a
and SM121a images on x86-64. On the first routed block the inputs,
IDs, weights and unweighted outputs agreed, while 455 aggregate
elements changed, followed by 2291 projected values and 1503 stream
elements. The first changed ID vector was at position zero, sublayer
7. Across five positions 70/140 groups changed membership, 585/1400
expert slots changed and 10/120 selected sparse slots changed.
Greedy IDs were 1468, 1010, 1032, 1010, 1097. Fifth margin 0.11252213,
KL from A8 FP32 0.07769321, six common top-ten IDs.

| Rank | Weighted W2 token | Fifth logit |
|---|---:|---:|
|1|1097|8.248730|
|2|1049|8.136208|
|3|33852|8.116922|
|4|1073|8.059939|
|5|2104|8.022178|
|6|1120|7.979626|
|7|1110|7.970711|
|8|21424|7.944126|
|9|8683|7.899750|
|10|1115|7.884768|

CPU Torch 2.12.1 with `test/nano_mistral_mx.py --bf16-sum` rejected
the earlier A8 FP32 trace on 455 of 768 values at the first sum.
With the new trace, the pinned Torch quantizer and independent BF16
addition replay matched all 1400 expert rows and all 140 sums.
The conversion test still failed. Of 5841920 inputs, the mathematical
reference had zero mismatches against Torch and the reconstructed
device zero-group policy had eight (maximum 2.257e-36). First at
position zero, sublayer 7, expert slot 0, W2 input 1776. This is
a comparison of encoding policies using reconstructed operands,
not a capture of every device scale byte.

The a58632b NumPy replay using `--expert-a8-sum --five` with
`--device-diagnostic --free-running` reproduced all 46001210 observed
values exactly, including all five top tens, with zero KL. The
higher-precision comparison failed on 151 values (84 gated, 20 index
queries, 19 activations, 17 stream elements, nine attended, one feed
read and one convolution). Peak state error 1.420e-6 and peak weight
error 1.844e-7 passed their respective gates.

## GDP query and gate interventions

At 585e8de `test/nano_mistral_gdp.py --split-ordered` compared
ordinary FP32-state traces with the pinned Mistral FLA fallback
on SM120a. Reconstruct the native BF16 query contraction from the
captured state and convolution, verifying the native gated result
exactly. Apply the official gated RMS to that contraction. Next apply
the official query and gate to the native post-update state, forcing
zero beta and zero log decay and verifying both state slots are
unchanged. Finally substitute the official recurrence from reset.
All comparisons use identical convolution and projection inputs,
32 GDP layers by five positions. Counts in the middle three columns
are adjacent interventions, so cancellations can occur.

| Trace | Gate only | Then official query | Then official state | Native vs official gated / 245760 | Peak state error |
|---|---:|---:|---:|---:|---:|
| Ordered |5|26|38|47|1.90735e-6|
| Packed residual and router |1|36|34|53|1.43051e-6|

All 31457280 state entries per trace passed the 2e-6 gate. Exact
gated comparisons failed. At position zero, sublayer 38, channel 43,
the ordered trace changes from −0.1826171875 to −0.181640625 on the
gate intervention alone. Both further substitutions retain the latter
value. The pre-gate contractions agree there. On the packed residual
and router trajectory the same coordinate stays at −0.1826171875
through all interventions. This isolates the gate on the original
inputs and demonstrates why its result cannot be extrapolated to a
different trajectory.

## Sparse kernel comparison on SM120a

At 4a6ed86, `test/nano_mistral_sparse.py` verified SHA-256
`be480627a7927882ecd835fcc35dce887139dd99ddee4c7099666adc8dc5155b`
of the pinned Mistral NVIDIA `sparse_mqa_triton.py` (Apache-2.0) and
loaded only the five reviewed definitions for online softmax, BF16
and FP8 tiles and their final kernels. The external source stayed
outside the repository. The guarded core-1 run used Torch 2.14.0+cu130
and Triton 3.8.0. The optional command after the usual reservation,
guard and private cache setup is

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_mistral_sparse.py "$MISTRAL_OPS/sparse_mqa_triton.py" \
    "$ORDERED" "$PACKED_ROUTE"
```

For each of 40 sparse steps, use the captured BF16 query, selected
positions and causal keys and values. Repack each FP8 row as four
groups of 128 E4M3FN codes followed by four FP32 power-of-two scales.
Verify every reconstructed element against the captured cache before
launch. This recovers equivalent values, without proving identical
original scale bytes. Launch one unsplit tile with 16 heads and 64
positions. The trace has at most five visible positions. No conclusions
about long-context selection, split-K or the official indexer follow.

Both official kernels round unnormalized softmax weights to BF16 in
the value product and retain the FP32 denominator (lines 108–118,
195–213). The FP8 kernel also moves scales outside the two key products
and inside the rounded probability operand for each value group.
Counts below are differences across 163840 BF16 output elements per
trace. The FP64 control rounds only the final attention vector. The
rounded numerator control also rounds the exponential before the value
product, retaining FP64 summation.

| Inputs | FP8 vs BF16 kernel | FP8 vs native | Native vs FP64 | FP8 vs FP64 | FP8 vs rounded numerator |
|---|---:|---:|---:|---:|---:|
| Ordered |4|20153|19|20148|63|
| Packed residual and router |58|19669|18|19666|2|

The first FP8 versus ordered difference was position 1, sublayer 5,
channel 5. Peak 0.03125, mean absolute 0.0002132825. At that same
position and sublayer the packed residual and router trace first
differed at channel 1, peak 0.015625 and mean absolute 0.0001931691
over its full comparison. All exact cross-engine checks remain enforced.
The ordered implementation is substantially closer to FP64 on these
inputs. Reproducing the external rounding boundary is a separate
experiment from choosing the production arithmetic.

At b121e5f `nano-bf16-p-lane-check` paired with the ordinary lane
changes only the numerator operand after adding the full exponential
to the FP32 denominator. It preserves index scoring, selection and
value accumulation order. Both SM120a and SM121a images compiled on
x86-64. The guarded core-1 run passed the same five-position lifecycle
and prefill/decode controls, using 254931088 workspace and 63410176
history bytes. Repeating the sparse differential with `--bf16-p`
verified all 163840 native results against the ordered NumPy replay
of this arithmetic. On these new inputs the official FP8 kernel
differed in five entries, first at position 1 sublayer 5 channel 126,
maximum 0.0078125. The native control differed from FP64 in 20046
entries and the official FP8 kernel in 20049.

The first stream change versus ordinary was at position 1 sublayer 5
(7165 entries). Membership changed in 66/140 groups and 529/1400
expert slots differed, with four sparse slots reordered. All five
greedy IDs were preserved. Fifth margin 0.05029488, KL from ordinary
0.03429579 and eight shared top-ten IDs.

| Rank | Rounded numerator token | Fifth logit |
|---|---:|---:|
|1|3980|8.355096|
|2|33852|8.304801|
|3|1097|8.208818|
|4|2104|8.150230|
|5|1096|8.025414|
|6|3704|8.005552|
|7|1049|8.003315|
|8|1050|7.866789|
|9|1120|7.719787|
|10|1065|7.719198|

At 532c2fa both numerator policies were replayed on identical inputs
for each earlier trace, verifying all original native outputs before
the intervention. On ordered inputs the number of differences against
official FP8 fell from 20153 to five, peak 0.0078125. On packed
residual and router inputs it fell from 19669 to four, peak 0.00390625.
The rounded replay differed from the official BF16 kernel three and
60 times respectively. Both comparisons still fail exact agreement.

## Which gate operation changes channel 43?

At 897d137 the same SM120a FLA differential used
`--split-ordered` to test all eight combinations of three arithmetic
choices with the native contraction held fixed. The stable sigmoid
uses the native negative absolute exponent, direct uses Torch GPU
sigmoid. The serial sum uses the original 64 FP32 squares. The tree
emulates an odd square rounded first, a fused even square plus that
addend, then a 32-lane XOR reduction with strides 16 through 1.
The inverse is either division by a rounded FP32 square root or
GPU reciprocal square root. Counts against Mistral's gated RMS on
the same input cover 245760 elements per column.

| Sigmoid | Reduction | Inverse | Ordered | Packed residual and router |
|---|---|---|---:|---:|
| Stable | Serial | Divide |5|1|
| Stable | Serial | rsqrt |3|0|
| Stable | Tree | Divide |4|1|
| Stable | Tree | rsqrt |2|0|
| Direct | Serial | Divide |2|1|
| Direct | Serial | rsqrt |1|0|
| Direct | Tree | Divide |2|1|
| Direct | Tree | rsqrt |1|0|

At position zero, sublayer 38, channel 43 on ordered inputs, all four
divide variants gave −0.1826171875. All four rsqrt variants gave
−0.181640625, which equals Mistral's value. This identifies the
decisive operation for this coordinate on these inputs. It does not
imply that every GDP disagreement has that cause.

### Connected single-operation intervention

At 0f203af the guarded SM120a `nano-rsqrt-lane-check` image
changes only the GDP gate inverse from separate FP32 square root and
division to device rsqrt. This applies to every GDP gate, without
changing the query or key norm, update, stored state format, experts,
weights, topology or sampling. CUDA 13.5 produced both SM120a and
SM121a images on x86-64. The five-position run passed cancellation,
retry, bound, reset and exact prefill/decode, with 254931088 workspace
and 63410176 history bytes. The Linux host, install and install contract
checks passed, as did Small preflight, admission, GCC and Clang protocols,
recovery and 66 HTTP tests. The Linux extracted release and reference-free
checks passed at b121e5f. No protected source or expectation changed.

Against ordered, **every observed value before position 0 sublayer
38 agrees**. At that sublayer the state agrees. One gated value
changes at channel 43, from −0.1826171875 to −0.181640625. This
changes 58 output projection elements and 11 residual values. The
first changed stream value is 1254, from −2.390625 to −2.375.
The first changed expert set appears later at position 0 sublayer
50, replacing 194 with 130. In total 27/140 groups change membership
with 31 substitutions, 176/1400 ordered expert slots differ and two
sparse slots exchange order at position 4 sublayer 48.

Greedy IDs were 1468, 1010, 1032, 1010 and 33852. The fifth margin
is 0.03992844, KL from ordered 0.00772884 and from wide 0.01375291,
with eight common top-ten IDs against each. Token 3980 drops from
first to eighth. The inverse RMS policy alone is sufficient to flip
the original fifth decision on this sequence. The intervention did
not patch one coordinate in isolation. It establishes neither a unique
cause across all profiles nor the official full-model prediction.

| Rank | GDP rsqrt token | Fifth logit |
|---|---:|---:|
|1|33852|8.027624|
|2|2104|7.987696|
|3|1110|7.922372|
|4|1097|7.872688|
|5|1049|7.864926|
|6|1096|7.850933|
|7|3704|7.827187|
|8|3980|7.760742|
|9|1266|7.666774|
|10|35909|7.578091|

With `--split-rsqrt` the independent contraction and gate replay
reproduced all 245760 gated outputs of this image exactly. Mistral's
FLA fallback agreed at channel 43 and all 31457280 state elements
passed the 2e-6 bound (peak 1.431e-6). The full fallback still
differed at 48 gated outputs, including four discrepancies when only
the gate was replaced. This comparison therefore fails. No arithmetic
profile was promoted.

### One FP32 step to a BF16 tie

`test/nano_gate_rounding.py` takes the checkpoint root, ordered
capture and rsqrt capture. It locates the first observed difference
and requires a single gated output. At 0d2d9f2 the two values must
also be adjacent finite BF16 numbers. Hold the BF16 contraction,
projected gate and gain fixed. Evaluate all 64 SiLU products, RMS
with decimal epsilon 0.00001 and final gain at 80 and 140 decimal
digits. Both evaluations agreed within 1e-70. This isolates the gate
and does not certify the inputs or the full model.

At (0, 38, 43), the result begins −0.182128911961434303658457168155420.
It lies 0.00000584851 BF16 spacings below the midpoint −0.18212890625.
Nearest BF16 on those fixed inputs is the ordered value. A second
calculation retains the native serial FP32 variance and separate FP32
multiplications. The guarded `--device` probe at 34a0608 used Torch
CUDA rsqrt on SM120a and reproduced the donor output.

| Inverse of RMS | FP32 bits | Pre-round value minus midpoint | BF16 |
|---|---|---:|---:|
| Divide after sqrt | 0x439397e8 | −2.98023223876953125e−8 | −0.1826171875 |
| Nearest FP32 to decimal reciprocal of sqrt | 0x439397e8 | −2.98023223876953125e−8 | −0.1826171875 |
| Device rsqrt | 0x439397e7 | 0 | −0.181640625 |

The device result lands **on** the midpoint and ties to even.
Agreement with the Mistral gate at this coordinate and agreement
with the more precise calculation give different answers. None
of these observations justifies changing the existing tolerances.

### Propagating only one changed value

At e20f958 run `test/nano_gate_intervention.py` with the checkpoint
root, ordered capture, rsqrt capture and a new private destination.
The fixed input IDs are 1, 42, 17, 42 and 2047. The first different
field must be a gate with exactly one changed channel. The independent
NumPy ordered replay checks its entire pre-intervention gate vector
against the ordered capture. It substitutes only that one output,
then continues ordinary arithmetic with its own recurrent states,
streams, routing and cache. No subsequent donor value enters the
calculation. The normal comparator must still fail on differences.
Use `test/nano_profile_delta.py` on the complete saved output to
check its layout and quantify propagation separately.

On core-1, the complete 184004640-byte private trace has SHA-256
`940952a01aa1a2043eed137306e543731eed85304de8d615a31ede2b0eeaa2eb`.
The original comparator failed as expected. Against ordered, the first
observed differences are gate, projection and streams at (0, 38).
The first expert membership change at (0, 50) exchanges 194 for 130.
Across 140 groups, 26 change membership with 30 substitutions. There
are 174 changed ordered expert slots and two changed attention slots.

| Position | Ordered greedy | Single substitution greedy | KL from ordered | Top ten overlap |
|---:|---:|---:|---:|---:|
|0|1468|1468|0.00023124|10|
|1|1010|1010|0.07530219|9|
|2|1032|1032|0.00269020|9|
|3|1010|1010|0.07087841|9|
|4|3980|33852|0.00615755|8|

The fifth margin changes from 0.01156616 to 0.20134211. Absolute
logit error has maximum 0.60106528 and mean 0.09726294. Maximum
relative error over nonzero references is 2935.19, sensitive to
near-zero denominators. No zero reference changed.

| Rank | Single substitution ID | Fifth logit |
|---:|---:|---:|
|1|33852|8.017659|
|2|1096|7.816317|
|3|2104|7.811217|
|4|1097|7.803536|
|5|1049|7.795734|
|6|3704|7.795634|
|7|3980|7.792012|
|8|1110|7.761466|
|9|1266|7.689487|
|10|35909|7.570091|

**One changed BF16 output is sufficient to flip the fifth decision**
in the independent replay. All observed fields match the full rsqrt
image until position 2 sublayer 56. Against that image only one expert
set differs, at (4, 66), exchanging 205 for 63. The fifth top-ten set
agrees with that image, with KL 0.00369256 from it. The experiment
demonstrates sensitivity under the fixed sequence. It does not show
necessity, settle the separate wide trajectory or select an official
full-model answer.

At 0d2d9f2 the repeated-input control found a one-unit difference
in the last decimal digit at precision 28. At 4718c05 extra accumulator
precision removed that artifact with the assertion unchanged. All 11
Linux trace controls passed and the checkpoint-backed decimal result
retained the reported digits. At 5eb01a9 Linux Clang ASan/UBSan
passed Nano and ordered shard checks including pinned Tekken input
probes. Linux reference-free and extracted release checks also passed.

## All-block NeMo method comparisons on core-1

We can now evaluate the five fixed IDs through the whole decoder
using an independent implementation without loading 190 GB of BF16
weights at once. This is a short-sequence reference with selective
expert loading. It does not instantiate the distributed NeMo model or
run the official Mistral serving backend.

### Reproduce the reference

Use the pinned NVIDIA Automodel revision in the source review above.
Provide the original Apache-2.0 files `gdp.py`, `layers.py`, `regions.py`,
`moe.py` and `model.py` from `nemo_automodel/components/models/nemotron_shortcut`
in an isolated directory. The digests and selected definitions are in
`test/nano_nemo_blocks.py`. The loader checks source bytes before
compiling the reviewed functions. No module initialization or weight
download code runs. No NVIDIA source was copied into the library.

* `model.py:132–171` drives the embedding, stream expansion, layer loop
  and final norm. `layers.py:683–717,765–796` composes single and
  shortcut blocks. `regions.py:200–244` implements stream arithmetic.
* `gdp.py:989–1029,1031–1090` runs the convolution and mixer using the
  reviewed FP32 sequence loop. The binding converts released per-head
  value, key and beta triplets to update-major order. `layers.py:555–631`
  takes the short causal SDPA path. All five positions are below 2048.
  This check says nothing about long-context index selection.
* `moe.py:30–64,84–93,164–185` supplies the clamped activation, dense
  and shared branches, and latent projection sequence. The harness
  supplies Torch RMS, linear and SDPA adapters, FP32 sigmoid plus
  score-space bias, stable sorted top ten, normalization and scale
  3.16, independent MXFP4 lookup and E8M0 unpacking. It weights the
  activation before W2 per NeMo, then sums in FP32 before BF16.
  The vocabulary projection uses FP32 operands. The optional scaled
  control uses E4M3 round trips for attention and dense/shared MLP
  projections with the released scales and dynamic input scales.
  It does not simulate FlashInfer routed expert arithmetic.

With Linux Python 3.12, NumPy 1.26.4 and Torch 2.12.1+cpu, run in a
private directory. The three capture files contain all five vocabulary
vectors, 200 block outputs and 140 ordered routes. The reference does
not read native outputs. The comparison and fixed-input probe do.

```sh
umask 077
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python3 -B test/nano_nemo_controls.py
python3 -B test/nano_nemo_text.py "$ROOT" "$SHORTCUT" bf
python3 -B test/nano_nemo_text.py "$ROOT" "$SHORTCUT" mx --scaled
python3 -B test/nano_nemo_probe.py "$ROOT" "$SHORTCUT" "$ORDERED"
python3 -B test/nano_nemo_compare.py "$ORDERED" mx >mx.json
```

For RTX use the same GPU reservation, UUID and teardown requirements
as the Mistral kernels. Torch 2.14.0+cu130 ran with TF32 and reduced
precision BF16 reductions disabled and deterministic cuDNN convolution.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_nemo_text.py "$ROOT" "$SHORTCUT" fixed \
    --device --scaled --causal --fixed
```

### Causality before comparing results

At 15d9bbe, changing only the fifth input from 2047 to 2048 left
the CPU scaled prefix intact. A second baseline matched 7af32dd
byte for byte. The first RTX scaled run **failed**. At 31605cf
the repeated unpadded reference was stable with unchanged inputs.
Changing the last token altered 524288 earlier logit entries, 284025
block entries and 54 expert slots. The first residual difference
was position 2, block 22 (sublayer 39), entry 106. Those results
are excluded from the differential.

The only change for the fixed control was padding the selected rows
of each expert to five with zero values and zero weights, then discarding
padding after W2. This holds both GEMM row counts fixed when the fifth
token joins an earlier expert. All earlier logits, block outputs and
expert IDs then agreed exactly. The last position changed at 262144
logits, 368126 block entries and 276 expert slots. An identical repeat
matched all three arrays exactly. This implicates row-dependent
arithmetic in the reference. It does not identify a particular GEMM
instruction. The independent native token loop does not group experts
from different positions.

### Results against ordered SM120a

All three comparisons at 1a4a082 **failed**. The first differing
block is zero in every case. Counts give changed memberships out of
140, substitutions, then changed ordered slots out of 1400. KL is
from native to reference on position four.

| Reference | Greedy IDs | Membership / substitutions / slots | Fifth margin | KL | Overlap |
|---|---|---|---:|---:|---:|
| CPU BF16 |1035 2142 1032 1266 3704|100 / 256 / 800|0.170574|0.195831|5|
| CPU scaled |1468 2142 1032 1266 3704|93 / 239 / 739|0.133478|0.246227|3|
| RTX scaled fixed |1468 2142 1032 1010 3704|95 / 243 / 778|0.092419|0.148306|4|

The first RTX membership change at (0, 16) substitutes 215 for
161. The first block already has 4245 different values for token
zero. Across all blocks 1725495 of 1843200 values differ. Fifth
logit absolute error peaks at 2.529315 with mean 0.343184. Maximum
relative error over nonzero references is 23067.92. No zero changes.

| Rank | RTX fixed ID | Fifth logit |
|---:|---:|---:|
|1|3704|8.426034|
|2|1050|8.333615|
|3|1266|8.175593|
|4|1049|8.136375|
|5|1010|7.825993|
|6|1115|7.776392|
|7|1097|7.627193|
|8|1110|7.488867|
|9|1083|7.456647|
|10|4504|7.392481|

The fixed-input CPU probe at 4dbb6d8 found **zero** differences
between packed and direct QKV (2703360 values), gate (245760),
decay (3840) and beta (11520). Reordered taps matched exactly.
Using the same normalized inputs, Torch and native QKV differed at
720 values. On identical projection histories, the BF16 Conv1d
result followed by SiLU differed at 674245 entries. Deferring the
round until after FP32 SiLU reduced this to 30. Likewise, on fixed
incoming streams, full FP32 read coefficients yielded 196854
normalized input differences of 614400. Rounding just the coefficients
to BF16 reduced that to 241. For position zero in block zero the
counts are 432 and three. These discrepancies precede any expert
selection. Shared fifth ID 3704 across the three profiles is
insufficient to adjudicate the official serving trajectory.

### Connected rounding controls

At 5054d4a use `--scaled --fixed` on CPU and independently vary
`--rounded-read` (R) and `--fp32-conv` (C). The former rounds the
read factors including shortcut and final read. The latter defers
BF16 rounding until after SiLU. Unlike the preceding probe the
decoder runs from embeddings and consumes its own results throughout.
The original comparisons still fail.

| R | C | Changed outputs at (0, 0) | First changed membership sublayer | Changed groups | Fifth KL from ordered |
|---|---|---:|---:|---:|---:|
|off|off|4260|5|93|0.266561|
|on|off|4154|50|92|0.158364|
|off|on|4128|30|92|0.139305|
|on|on|3962|16|95|0.208755|

All four predict 1468, 2142 and 1032 first. C changes the fourth
winner from 1266 to 1010. The fifth remains 3704. Matching an
individual rounding boundary more closely is insufficient to select
a connected precision policy. The CPU fixed and variable expert
shapes also differ. Keep their results separate.

On RTX at 5054d4a run the same guarded fixed command with a fresh
destination and both `--rounded-read --fp32-conv`. The control passed
causality and exact repeatability for logits, blocks and expert IDs.
The independent comparison still failed. The greedy sequence was
1035, 1104, 1032, 1010 and 3704. Although position-zero block-zero
differences fell from 4245 to 3970, the first changed expert set
moved from sublayer 16 to 5. There were 97 changed groups, 251
substitutions and 734 changed slots. Fifth KL rose from 0.148306
to 0.189198 with margin 0.150338 and four common top-ten IDs.
The GPU returned to 2 MiB, the peer to 26 MiB and no compute
processes remained. Both services retained their initial states.
No native precision setting changed. Five CPU binding controls
and eleven trace controls passed at 1a4a082.

## Connected Mistral operators on RTX

The earlier isolated operator tests feed captured inputs into each
kernel. Here each layer consumes the preceding layer's output, starting
from the same five IDs. The native trace is only opened for comparison.
This is a mixed reference. Mistral's original serving process, packed
FlashInfer expert kernel and distributed reductions are absent. A
matching greedy result would not suffice to qualify either implementation.

Use the same pinned checkpoint, Linux RTX environment, isolated caches,
permissions, reservation locks, idle checks and teardown as above. The
reviewed NVIDIA NeMo methods supply the decoder loop and layer composition.
The Mistral source directory must contain the original files listed in
the router, FLA, sparse and MXFP8 tests. The bindings import those tests'
digest-checked loaders. They add no runtime dependencies. External source
remains outside the tree.

```sh
export TRITON_CACHE_DIR="$PWD/.triton" CUDA_CACHE_PATH="$PWD/.cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_nemo_text.py "$ROOT" "$SHORTCUT" allops \
    --device --scaled --causal --fixed --fp32-conv --rounded-read \
    --mistral "$MISTRAL_OPS" --w4a8 --fla --sparse --wide
python3 -B test/nano_nemo_compare.py "$ORDERED" allops >ordered-vs-allops.json
```

The comparison fails on any changed block output, ordered route or
logit. The table shows cumulative additions to the fixed, scaled
NeMo reference with both rounding switches. Use a fresh private output
directory each time. Every row passed the independent fifth-input
perturbation and exact repeat. Every comparison against the native
ordered capture failed. KL is from ordered to the reference.

| Revision | Added switch | Greedy IDs | Changed groups / substitutions | Fifth margin | Fifth KL | Top ten overlap |
|---|---|---|---|---:|---:|---:|
|d9b4e8d|--mistral|1468 1032 1032 1010 3704|93 / 251|0.569418|0.203673|3|
|d9b4e8d|--w4a8|1035 2142 1032 1010 3704|89 / 230|0.603473|0.151937|6|
|d98d8a7|--fla|1468 1010 1032 1266 3704|91 / 226|0.145254|0.187395|4|
|b6a53f8|--sparse|1468 1010 1032 1266 3704|97 / 243|0.249084|0.196388|5|
|6da0539|--wide|1468 1104 1032 1266 1050|88 / 242|0.119318|0.185627|6|

* The first row uses the actual Mistral score-space router and
  dense/shared clamped-square kernels. The next adds Torch MXFP8
  quantization from the pinned fork at both expert projections.
  Torch uses FP32 products on decoded weights, FP32 tanh and square,
  a weighted W2 before BF16 conversion and deterministic BF16 sums
  in selected order. No claim of atomic ordering or FlashInfer
  equivalence follows.
* FLA uses the pinned decay function, three updates per token,
  FP32 state, and Mistral gated RMS. Only the last update supplies
  a readout. Each mixer starts with a fresh state. The unused slot
  and state finiteness are checked.
* Sparse uses independently projected and quantized index vectors,
  Torch score ordering with stable ties and the Mistral FP8 final
  attention kernel. All visible rows fit the top-k limit. It does
  not exercise the official long-context indexer or split reduction.
* Wide calls the pinned Triton residual kernel through NeMo's region
  interface. It combines the BF16 routed and shared updates in FP32
  before the write. Independent reads use separate launches. PDL,
  fused read quantization and compiler FP fusion are disabled.
  Input and output GEMMs still use Torch. The first changed expert
  set against ordered is at (0, 30), replacing 65 with 177.

On SM120a, allops logits have SHA-256
`c010954441e790f4b73a45c1bcfc0e3dea94dd6fd3e057d12d7cac82cf2bacee`.
Changing only the last ID changed 262144 logits, 368086 residual
entries and 272 expert slots at that position. None changed earlier.

### Joint native diagnostic against the mixed reference

At 057e660 the private `nano-matched-lane-check` target links the
existing split inverse, packed residual, scaled projection, BF16
attention probability and matched expert controls together. “Matched”
identifies the intended operator choices. GEMM reductions and other
arithmetic can still differ. Run under the same reservation as above.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./device.bin nano-matched-lane-check
python3 -B test/nano_nemo_compare.py device.bin allops >joint-vs-allops.json
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_mistral_first.py "$ROOT" "$SHORTCUT" "$MISTRAL_OPS" \
    allops/blocks.f32 device.bin
```

The native run passed cancellation, retry, context bound, reset and
exact prefill/decode checks. Workspace was 254934288 bytes and history
63410176 bytes. Trace SHA-256 was
`b2f18caf8e75b6dbacbc72b88fbf89fbfbf206a7ebcdede6baff71ccd74ada19`.
Both comparison commands failed their equality checks. Of 140 route
groups 91 differed in membership, with 236 substitutions and 731/1400
changed ordered slots. The first substitution at position 0, sublayer
16 replaced 215 with 161. Across 200 block outputs 1680354 entries
differed. KL below is native joint to mixed.

| Position | Native | Mixed | KL | Top ten overlap |
|---:|---:|---:|---:|---:|
|0|1468|1468|0.00020784|10|
|1|1010|1104|0.30198515|8|
|2|1032|1032|0.00950721|10|
|3|1010|1266|0.62554203|6|
|4|1097|1050|0.16942419|6|

Fifth logit absolute error peaked at 2.685145 with mean 0.361292.
Margins were 0.090417 and 0.119318 respectively.

| Rank | Native ID | Logit | Mixed ID | Logit |
|---:|---:|---:|---:|---:|
|1|1097|8.234157|1050|8.408955|
|2|1050|8.143740|3704|8.289637|
|3|35909|8.016895|1266|8.215446|
|4|2104|7.972053|1049|8.157270|
|5|3980|7.953362|1115|7.996480|
|6|21424|7.903693|1097|7.858232|
|7|1049|7.760561|2104|7.744487|
|8|1096|7.741595|1065|7.607365|
|9|1065|7.722718|1010|7.599911|
|10|1115|7.711182|1110|7.558115|

The observer at 8932137 reproduced the uninstrumented first block
exactly. All five normalized inputs matched native. Of 84480 Q/K/V
values 120 differed, including 23 at position zero. The first was Q
channel 468. Native gave 0.01904296875 and Torch 0.0189208984375.
Using separate checkpoint rows in Q, K, V order and sequential
FP32 accumulation reproduced all native projections. For disputed
rows the probe sums integer products in units of 2^-266 and rounds
once to BF16 with ties to even. The first dot was approximately
0.01898200815776363, nearest to the native value. Native was nearest
on 116 disputed rows, Torch on two and neither on two. This isolates
a reduction precision difference before expert selection. It does
not establish which accumulation the serving implementation uses.

Across five positions the first block had 86 convolution, 92 gated,
699 output projection, 238 normalized feed, 3932 activation and
5665 residual differences. These counts include propagated errors.

Two counterfactuals use the full mixed command above with fresh
output directories and one additional switch each. Neither consumes
the native trace. At 2b46294 `--intervene-query` recomputed only Q
channel 468 at position zero from the original row. Replacing
0.0189208984375 with 0.01904296875 left all 200 block outputs, 1400
route slots and 1310720 logits identical to allops. The earliest
visible difference alone is insufficient to explain the disagreement.

At 0187927 `--intervene-qkv` changed just the first packed Q/K/V
projection to sequential FP32, retaining the gate, beta and decay
outputs. The 120 changed values altered 99 route groups and 728 slots
relative to allops, starting with 30 replaced by 287 at (0, 9).
Greedy IDs became 1468, 1010, 1032, 1010, 1096. Fifth KL from allops
was 0.15730224 with eight shared top-ten IDs. The fifth top ten were
1096 (8.124645), 33852 (8.103645), 3704 (7.979458), 1049 (7.949906),
2104 (7.908319), 1097 (7.799963), 1266 (7.793288), 1115 (7.721754),
1065 (7.632348) and 1050 (7.618640).

Against native joint the first block now differed at 3, 0, 4, 2 and
713 coordinates by position. First difference (0, 6189), peak at
position zero 0.0078125. Across the decoder 90 groups, 172 substitutions
and 655 slots still differed. The first four predictions matched.
Fifth KL from joint fell to 0.08402388 with seven shared IDs, but
1096 won by 0.02099991 over 33852. The first projection is causally
relevant and insufficient to recover the joint prediction. This
comparison is separate from the ordered versus wide gate intervention
at sublayer 38. Neither comparison establishes official serving parity.

Both interventions passed causal prefix and exact repeat checks.
The final CPU controls at 2713fc9 passed nine binding and eleven trace
cases, including sentinel sibling outputs and a partial final row tile.
RTX teardown left no compute processes, 2/26 MiB used and services
unchanged. No thresholds, production paths or Inkling files changed.

### Residual discrepancies after first-layer QKV replay

Run `nano_mistral_first.py` with `--intervene-qkv` and the matching
counterfactual blocks file. At b01395d all 84480 projection values
matched native. The first convolution discrepancy was at position 3,
channel 6713. It cannot explain the earlier gate discrepancy at
position 1, channel 50. Across five positions, one convolution value,
14 gated outputs, 229 mixer updates, 79 feed inputs, 734 activations
and 722 stream entries differed. At position zero all observed values
through the activation agreed, including the projected mixer update.

At 3db842b replaying the dense down projection and Mistral writer
reproduced the saved mixed block. The equality gate still failed.
Of 673 differing dense outputs, three occurred at position zero,
before the final residual write. Integer sums below use the independently
decoded MXFP8 operands with a single final BF16 rounding. Both nearest
and sequential FP32 replay agreed with native on all three rows.

| Row | Dot (approximate) | Native | Torch |
|---:|---:|---:|---:|
|45|1.535149094998|1.53125|1.5390625|
|1901|-15.468771687476|-15.5|-15.4375|
|2002|25.062524666602|25.125|25.0|

The first differing stream index 6189 is channel 45 in stream 2.
This establishes a discrepancy upstream of the writer. It does
not isolate the writer on equal inputs or establish that those three
values alone determine the fifth token. The next comparison needs
identical dense updates and separate observation of the gate inputs
and recurrent readout at position one.

### First gate inputs and paired residual writes

At 9b82088 the QKV observer reconstructed the joint native readout
from the captured convolution and FP32 state, and the BF16 gate
projection from checkpoint rows and the captured input. Before
any substitution, sequential normalization with the device inverse
reproduced the native gated result exactly. The mixed reference
still reproduced its original saved first block. The equality
test against native failed, as recorded below.

| First GDP layer | Differences by position, 0 to 4 |
|---|---|
| Readout into the gate | 0, 0, 0, 0, 8 |
| Gate projection | 0, 2, 1, 2, 2 |
| Gated output with native readout only | 0, 2, 1, 2, 1 |
| Gated output with native projection only | 0, 0, 0, 0, 8 |
| Gated output with both native operands | 0, 0, 0, 0, 0 |

At position 1 channel 50 the readout agreed at 0.00061798095703125.
Only channel 50 differed within its 64-channel projection group,
7.867813110351562e-6 mixed versus 7.927417755126953e-6 native.
Replacing the projection alone changed the gated output from
5.774199962615967e-7 to the native 5.811452865600586e-7. The
first gate mismatch therefore originates before normalization.

Starting from the original repeated token embeddings and substituting
both native updates removed all 722 stream discrepancies. All 46080
outputs agreed. This tests the pair of Mistral writes together. The
intermediate native streams between writes are absent from this trace.

### Sequential projections without trace feedback

Use the full mixed decoder invocation with one additional switch
per capture and fresh output directories. Both switches keep NeMo
composition, Mistral FLA recurrence and gate, wide residual writes,
dense activation, router and sparse MQA. The host NumPy diagnostic
evaluates ordered FP32 dot products and four causal taps with a
single BF16 output rounding. This deliberately aligns reduction order.
Keep the unmodified mixed comparison as the independent control.

* `--serial-first` at d8f09a7 applies this to the first GDP input,
  output, convolution and both dense matrices. All 46080 first-block
  stream values now match native joint from checkpoint inputs alone.
  The next block already differs at position one. At position zero
  the first changed block is number two (zero based). The first expert
  substitution replaces 74 with 221 at (0, 14). There are 94 changed
  groups, 208 substitutions and 698 reordered or replaced slots.
  Greedy IDs 1468, 1010, 1032, 1266, 1266. Fifth margin 0.11076736,
  KL from native joint 0.13906896, five top-ten IDs shared. The
  fifth KL increased relative to changing only QKV. Prefix causality
  and exact repeat passed.
* `--serial-mixers` at e5c9791 extends the same rule across all
  GDP layers and scaled projections (including sparse projections).
  It leaves router and latent projections, unscaled index matrices,
  W4A8 expert products and vocabulary projection on Torch. The first
  three blocks agree at every position. First block discrepancies by
  position are at blocks 9, 5, 4, 3 and 4 (sublayers 16, 9, 7, 5 and 7).
  At position 3 the first routed block differs in 562 stream values
  before any expert membership change at that position. The first
  membership difference in token-major order is at (1, 21), replacing
  46 and 114 with 356 and 458. There are 68 changed groups, 112
  substitutions and 516 changed slots. Prefix and repeat checks passed.
  The equality gate failed. The fifth winner changed relative to
  native by a margin of 0.00653362 in the mixed control.

| Position | Native joint | Serial mixers | KL from native joint | Top-ten overlap |
|---:|---:|---:|---:|---:|
|0|1468|1468|0.00050385|10|
|1|1010|1010|0.05823898|8|
|2|1032|1032|0.00312509|9|
|3|1010|1010|0.10409089|8|
|4|1097|1050|0.07315508|7|

The fifth top ten were 1050 (8.257804), 1097 (8.251270),
1115 (8.109794), 3980 (7.871809), 1049 (7.843729), 2104 (7.777703),
1010 (7.738320), 1110 (7.719024), 3704 (7.604289) and 1065 (7.599589).

### Router capture and score margins

Append `--router-detail` to both the full mixed capture and
`nano_nemo_compare.py` commands. Save all outputs privately.
The 140 rows in `router.f32` follow the same order as `routes.i32`.
Each stores 512 logits, 512 biases and ten normalized weights.
A single stable binary64 sigmoid plus the supplied bias rescales
both sides for analysis. The signed margin is the lowest selected
score less the highest unselected score. This preserves actual IDs
through ties. Weights compare by expert ID on the intersection.
The full report retains both score vectors, ordered IDs and weights.

At 197703d the instrumented mixed capture passed causal prefix and
repeat checks and reproduced allops blocks, IDs and logits byte for
byte. At (0, 16) native joint selected 215 over 161, 0.101685986
versus 0.101595865. Mixed selected 161 over 215, 0.101452422 versus
0.101289889. Of the 91 changed groups, seven had native margins
below 0.0001 and three had mixed margins below 0.0001. None tied,
and 81 had both margins at least 0.0001. This descriptive cutoff
does not change any acceptance gate. Across 140 groups 1164 expert
choices were shared. Peak absolute router logit difference was
3.618977 and peak common-expert weight difference was 0.715263.
These measurements include propagated differences. They do not
measure isolated router kernel error.

At 90f2e80 add `--serial-route --router-detail` to `--serial-mixers`.
The router matrix accumulates sequentially into FP32 and the two
latent projections round the sequential result to BF16. The original
Mistral selection, Torch W4A8 expert products and selected-order BF16
sum remain in use. Exact prefix and repeat checks passed on blocks,
logits, IDs and router details. All five greedy IDs and the fifth
top-ten set matched native joint. Only three fifth ranks matched.
The strict differential still failed on 1242314 stream coordinates
and 319 slots. There were 42 substitutions across 38 groups in
this comparison, distinct from the original 42 ordered versus wide
membership groups. At (0, 50) native selected 130 and mixed selected
194. The first changed stream outputs for the five positions came at
sublayers 16, 16, 14, 16 and 18, respectively.

| Position | Greedy ID (both) | KL from native joint | Top-ten overlap |
|---:|---:|---:|---:|
|0|1468|0.00019415|10|
|1|1010|0.02555986|9|
|2|1032|0.00299598|9|
|3|1010|0.05008576|7|
|4|1097|0.01476393|10|

Fifth top ten 1097 (8.283110), 1050 (8.049327), 1096 (7.976546),
1065 (7.853711), 1049 (7.787757), 21424 (7.764861), 1115 (7.761747),
35909 (7.686770), 2104 (7.655523) and 3980 (7.624834). Margin
0.23378277 versus native 0.09041691. Maximum absolute logit
difference 0.98475540, mean 0.11291636. No change to native defaults.

### Dynamic MXFP8 at the minimum exponent

The generic dynamic converter preserves the previous zero-group
behavior for existing callers. Two private controls change only
the routed W1 and W2 activation conversions. Both use a scale of
2^-127 at E8M0 byte zero. The first uses exact exponent selection
by significand comparison. The second rounds the peak divided by
448 to FP32 and evaluates log2 in binary64, rounding to FP32 before
ceil. Neither changes the checkpoint's weight representation.

Use the CPU Torch environment with hash-checked Mistral source, the
joint native trace and a fresh private destination. Export records
contain 32 FP32 inputs, 32 restored values and one scale byte. The
existing comparison deliberately still exits with failure for the
original zero-group policy. Check the full operator inventory,
failure reason, file size and digest before replay. Do not ignore
other errors. The binary fixture is private and excluded from Git.

```sh
python3 -B test/nano_mistral_mx.py "$MX_SOURCE" "$ROOT" "$JOINT" \
    --bf16-sum --export-groups groups.bin
```

At c76442a on the joint trace, CPU Torch agreed on all 1400 expert
rows and 140 weighted sums. Seven operands differed against the
previous scale policy (peak 2.2569492e-36). First difference at
position 0, sublayer 7, slot 0, W2 input 1776. The unbounded
mathematical reference agreed on this sample. The 46917920-byte
file had SHA-256
`bc63cbed234b5fef5416a24f1764375b3a2dc495737d16b01406954d1a8bca52`.
It reflects reconstructed inputs, not an instrumented capture of
the CUDA activations inside the model.

Run each GPU command separately under the same reservation, UUID
and idle requirements. Use a fresh trace path per model run.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 .build/nano-cuda
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" .build/nano-cuda --groups groups.bin
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" .build/nano-cuda --log2-groups groups.bin
```

At a2a28e8 the exact exponent path reproduced all 5841920 values
bitwise. The strict replay **failed** on one of 182560 scale bytes.
Group 7313 has a peak of 0x1.c00004p-14. The real log2 of the ratio
is approximately -21.99999980345. The exact rule chooses byte 106.
Rounding the logarithm to -22 before ceil yields Torch byte 105.
The two reconstructions happen to coincide. Keep both checks.

At 8696a5a the rounded-log2 path passed bitwise on all 5841920
restored values and 182560 scale bytes. This includes W1 inputs and
each W2 activation from the 140 routed groups. The synthetic check
exercised both full-range policies at every finite E4M3 code with
the minimum scale, signed zeros, halfway cases, an empty group,
the next scale transition and the observed log2 boundary. The
previous dynamic group checks at widths 32 and 128 still passed.
The sample cannot establish universal equivalence to every Torch
logarithm implementation or to packed FlashInfer.

For the connected comparison use the private build targets below
on the same reserved RTX GPU. The two targets share the joint
operator choices. Full-range activation scaling applies to routed
experts only, leaving cache and dense conversion unchanged.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./exact.bin nano-e8m0-lane-check
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./rounded.bin nano-log2-lane-check
```

Both guarded SM120a captures (a2a28e8 exact and 8341c53 rounded,
CUDA 13.5) matched the joint trace byte for byte, SHA-256
`b2f18caf8e75b6dbacbc72b88fbf89fbfbf206a7ebcdede6baff71ccd74ada19`.
Both passed cancellation, retry, context bound, reset and exact
prefill/decode checks. History and workspace charges were unchanged.
This rules out these scale changes alone as the cause of the
joint fifth-token disagreement on these inputs. At 8696a5a flipping
the low bit of scale 7313 and restored value 5841888 in a separate
private copy caused the rounded replay to fail with exactly one
mismatch in each category. GPU memory returned to 2/26 MiB with
no compute processes. Inference remained inactive and metrics active.

The signed Linux source at 8341c53 passed host and installation
checks, Small admission, preflight, GCC and Clang protocols,
recovery and 66 HTTP cases. Twelve CPU binding and eleven trace
controls passed at 90f2e80. Architecture, Nano, generated files,
lint and source packaging passed in isolated builds after overlapping
local Make invocations raced on a temporary configuration file.
No speed measurement or default precision change follows. The
first remaining block discrepancy in layer order for the aligned
mixed reference is now sublayer 14 at position 2. Compare the
routed and shared updates separately on identical inputs there.

### Isolating the first shortcut discrepancy

Compare native joint with the serial-route mixed reference above.
The private five-row reference blocks have SHA-256
`2bdc1e90d4afa70a7d711f889199c4d149ef94d5cc65fb3f8ce192927e095b92`.
On the reserved SM120a device, run each check through the usual
guard. The strict external comparisons below all returned failure.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_mistral_shortcut.py "$ROOT" "$SHORTCUT" "$MISTRAL_OPS" \
    "$SERIAL_ROUTE/blocks.f32" "$JOINT" --layer 14
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_mistral_gdp.py "$ROOT" "$MISTRAL_OPS" "$JOINT" --split-rsqrt --decimal
```

At 201f5a5 all eight preceding block outputs agreed across all five
positions. The instrumented mixed block reproduced the saved output.
Mixer and feed inputs, shortcut, latent projections, aggregate, norm,
router logits, expert IDs and weights all agreed. Two shared hidden
activations differed by at most 4.66e-10 with identical shared outputs.
Seven GDP updates differed by up to 0.000244140625. The sole resulting
stream change at position 2, coordinate 2080 was 0.0029449462890625
mixed versus 0.0029754638671875 native. Replaying all eight choices of
native or mixed mixer, shared and routed writes removed that difference
exactly when substituting the native mixer.

With fixed native convolution and projections, the Mistral FLA
fallback on the native stored state read the same BF16 vector at
(2, 14). Advancing its own state changed channel 330 before gating
from -3.0517578125e-5 to -3.039836883544922e-5. Peak state error was
5.96046448e-8, mean 5.263e-10. The changed gated read reproduced the
seven projected differences at 896, 1353, 1459, 1909, 2080, 2489 and
3006. Update 2080 moved from -0.037109375 to -0.037353515625.

At 57f5216 replay from zero retains each disputed state row at 60
and 100 decimal digits, holding convolution, projected beta and decay
inputs fixed. Require both precisions to agree after direct BF16
nearest-even rounding. The read at (2, 14, 330) was about
-3.0457923048368862e-5, rounding to the fallback. This tests the local
recurrence in isolation. It does not adjudicate projection accuracy
or the entire sequence against the official serving stack.

### GDP reduction order on RTX

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./tree.bin nano-tree-gdp-lane-check
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_mistral_gdp.py "$ROOT" "$MISTRAL_OPS" ./tree.bin --split-rsqrt --tree --decimal
python3 -B test/nano_nemo_compare.py ./tree.bin "$SERIAL_ROUTE" --router-detail
```

The separate ac525ec image changes only the 128-wide FP32 GDP
contractions relative to the rounded-log2 image. It sums even and
odd pairs in groups of four then halves the 32 partials repeatedly.
This isolates one reduction choice seen in generated Triton code.
It leaves the query scaling point and separate multiply and add
unchanged. No external kernel was copied. The CUDA 13.5 trace had
SHA-256 `ddcfff5a706e890cbe06a7ba9b273273ed34f4a1478caaf1f979191908ffe3b4`.
Cancellation, retry, context bound, reset and exact prefill/decode
passed. NumPy reproduced all 31457280 tree state entries starting
from zero and reconstructed each gated vector from the saved states.

| Local differential on 160 steps | Joint | Tree |
|---|---:|---:|
| Peak absolute state error vs FLA | 1.90735e-6 | 9.53674e-7 |
| State entries over 2e-6 | 0 | 0 |
| Unequal gated values | 53 | 41 |
| Gate only / query only / replacing state after query | 4 / 41 / 41 | 4 / 20 / 34 |
| Disputed pre-gate reads | 48 | 33 |
| Decimal rounds to native / fallback / neither | 13 / 32 / 3 | 19 / 12 / 2 |

Intervention counts overlap. Each profile supplies its own inputs.
Tree removed the local projected differences at (2, 14). At (4, 0)
channel 1015 the decimal read 3.588198956009183e-5 rounded to FLA
3.5762786865234375e-5 versus tree 3.600120544433594e-5. Four stream
coordinates differed there, starting at 159. First differing sublayers
by position were 16, 16, 18, 18 and 0.

Against the same serial-route reference the full tree comparison
failed on 1313637 stream coordinates and 354 expert slots with 52
substitutions across 43 groups. Greedy IDs still agreed at all five
positions. Fifth KL rose to 0.02486764 with nine common top-ten IDs,
two equal ranks and margin 0.01954460. Maximum absolute logit error
was 1.156397 and mean 0.162892. Tree fifth logits in rank order were
1097 (8.103514), 1050 (8.083969), 3980 (8.049894), 35909 (7.994445),
1096 (7.903318), 1115 (7.805466), 21424 (7.756142), 1065 (7.749544),
1049 (7.656415) and 3322 (7.580147). Keep this diagnostic out of
ordinary decoding.

### Isolating recurrence in the mixed decoder

At e8ce212 add `--serial-recurrence` to the serial-route command above.
Keep the upstream beta, log decay, gate, attention and MoE. Substitute
only the FLA recurrence with sequential NumPy FP32 contractions, starting
from zero without native captures. Torch narrows the output to BF16.
The RTX run passed exact repeat and causal prefix tests on logits,
blocks, expert IDs and router details. Block SHA-256 was
`7d052fb9c508c6105d9cd145bd1b0dd8212c92b1293af8ab021ada0d96612fc8`.

All five greedy decisions agreed with joint but the strict comparison
failed. First differing sublayers were 16, 16, 18, 18 and 0, with
1312505 changed stream coordinates, 324 slots and 45 substitutions
across 38 groups. The first swap remained 130 versus 194 at (0, 50).
Fifth KL from joint was 0.02259759 with eight shared IDs, two equal
ranks, maximum absolute logit difference 1.023927 and mean 0.154587.
Margin 0.25545835. Fifth logits in order were 1097 (8.199834),
3980 (7.944376), 33852 (7.873717), 1050 (7.859151), 1065 (7.844851),
2104 (7.840840), 3322 (7.816864), 1096 (7.750382), 1049 (7.732675)
and 35909 (7.730144). Recurrence alignment alone is insufficient.

### Latent normalization before the first membership change

Using the original serial-route capture, repeat the shortcut command
with `--layer 16 --fixed-inputs` at 7af2bf3. The first two positions
agreed at all preceding blocks. The observed mixed block reproduced
all five original outputs exactly. Substituting native incoming streams
for all five preserved the common prefix. On these fixed inputs,
shortcut, latent projection, all 2560 router logits, 50 selected IDs,
50 weights and all 3840 aggregate coordinates agreed. Three normalized
coordinates differed, starting at (0, 16, 204), mixed 1.71875 versus
native 1.7265625. This preceded 678 up-projection differences. The
first mixer and shared update differences arose at position 3.
Of 2812 stream differences, 179 remained after substituting native
mixer and shared updates. Substituting all three removed every miss.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_latent_rms.py "$ROOT" "$JOINT"
```

At b57d117 the independent NumPy sequential RMS reproduced the
stored joint latent norm on all 140 rows. Apply the Torch FP32 RMS
binding to the same five-by-768 input per layer. Compute a separate
reference at 60 and 100 digits with epsilon 1e-5, unrounded sum of
squares at the selected precision and one nearest-even BF16 rounding.
Both decimal evaluations agreed on all 107520 entries.

Joint missed ten values and Torch one, at disjoint locations. The
first three misses at sublayer 16 were all native. Decimal chose
1.71875 for channel 204, -0.61328125 for 623 at position 0 and
-0.478515625 for 751 at position 1. Torch returned 1.1875 at
(2, 66, 257) versus 1.1953125 native and decimal. The existing
pairwise RMS simulation matched all decimal values on these inputs.
The differential failed as required.

At 9beabfe the separate build combines two existing implementations
without changing their kernels. The packed path still handles 3072
columns. The fallback handles 768 with a pairwise sum. Compare with
the joint image, retaining its original activation conversion.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./latent.bin nano-latent-lane-check
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_latent_rms.py "$ROOT" ./latent.bin --pairwise
python3 -B test/nano_nemo_compare.py ./latent.bin "$SERIAL_ROUTE" --router-detail
```

The guarded SM120a trace SHA-256 was
`27a8fa40575435205d497c3b24da6c3a2b316b507c533bd82097bbe0f8f43a81`.
The first change against joint was exactly norm channels 204 and
623 at (0, 16). On this new trajectory the local differential
**passed** for all 107520 values against pairwise replay, Torch and
both decimal precisions. The sums downstream of the intervention
may differ from those in the previous experiment. Cancellation,
retry, context bound, reset and exact prefill/decode passed.

The full serial-route comparison **failed** on 715086 stream values,
221 slots and 35 substitutions across 28 groups. The first changed
membership was (2, 43), native 273 versus mixed 271 with margins
0.0003259691 and 0.0002620771. The first input still had one stream
miss at sublayer 63 coordinate 2737 but all 262144 final logits
agreed. All five greedy IDs agreed.

| Position | First changed sublayer | Slots changed | KL from paired | Top ten overlap |
|---:|---:|---:|---:|---:|
|0|63|0|0|10|
|1|56|4|0.00252482|10|
|2|14|26|0.00260842|9|
|3|16|110|0.03406713|8|
|4|18|81|0.01571876|9|

Fifth margin 0.15215492, four matching ranks, maximum absolute logit
error 0.827524 and mean 0.157691. Fifth logits were 1097 (8.185560),
1050 (8.033405), 1096 (7.936610), 3980 (7.848429), 2104 (7.815556),
1115 (7.785045), 1065 (7.776066), 35909 (7.723958), 1682 (7.668733)
and 1049 (7.590337). Fewer routing differences do not establish
a better fifth distribution. The GDP discrepancy at (2, 14) remains.
No default changed.

GPU teardown showed 2/26 MiB, no compute processes, inference
inactive and metrics active. Linux host and both installation checks,
Small preflight and admission, GCC and Clang protocols, recovery and
66 HTTP tests passed at 9beabfe. At 04463d6 the 14 binding and 15
trace controls passed, including 195834 signed BF16 midpoint and
neighbor cases. No timing or deployment claim follows.

### Which GDP reduction moves the read?

At a56dba6 run the CPU diagnostic with the preceding paired RMS trace.

```sh
python3 -B test/nano_gdp_reductions.py "$ROOT" ./latent.bin
```

Starting at zero, cross sequential and tree FP32 sums independently
at four sites. Mask bits 0 through 3 select tree sums for key squared
length, state prediction, query squared length and query read.
Keep convolution and projected decay and beta fixed. Share a bank
only among queries that cannot affect its updates. The sequential
path reproduced every saved state for all 160 steps.

The differential failed on 90 disputed BF16 reads. At these coordinates
only, compare to the unrounded recurrence from zero at 60 and 100
decimal digits. The two precisions chose the same BF16 values.
Miss counts for masks 0 through 15 in order were
41, 35, 39, 32, 49, 39, 43, 32, 32, 28, 35, 27, 33, 24, 33 and 22.
The comparison cannot detect a common miss outside those 90 reads.

* At (2, 14, 330) exactly the eight odd masks agreed with decimal.
  Key normalization alone sufficed, independent of both query sums
  and the prediction reduction.
* At (4, 0, 1015) only masks 0, 4, 8 and 12 agreed. Changing either
  state-side reduction broke a previously correct read.
* The full-tree local result still has the connected regression
  reported above. Do not select a production order by fitting masks
  to the five-token trace.

At 2345f47 the separate key-only image uses the paired RMS objects
and switches just the key squared length to the tree. CUDA 13.5
compiled the ordinary, wide, carry, paired, full-tree and key-only
images for SM120a. The complete `cuobjdump -sass` output matched
ac525ec byte for byte for checked-ordered.o, rsqrt-gdp.o and tree-gdp.o.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 NANO_CHECKPOINT="$ROOT" \
    NANO_FIVE=1 NANO_PRIVATE_TRACE=./key.bin nano-key-lane-check
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" python3 -B \
    test/nano_mistral_gdp.py "$ROOT" "$MISTRAL_OPS" ./key.bin --split-rsqrt --key-tree --decimal
python3 -B test/nano_nemo_compare.py ./key.bin "$SERIAL_ROUTE" --router-detail
```

At b60a8f5 append `--keys 2 14 330` to the CPU diagnostic. Within
head 5 only five keys have different FP32 reciprocal lengths.
Replaying all 32 combinations changed the BF16 read as expected.
Changing only key 0 at position 1 moved the result to the decimal
choice. None of the four other single changes did. Crossing this key
flipped the read for 11 of the 16 settings of the other keys. The
corresponding counts for keys (0, 0), (0, 1), (2, 0), (2, 1) were
1, 1, 3 and 5. This is a sufficient intervention, not a unique cause.

The guarded SM120a trace had SHA-256
`0c6f7fdc84430cf8299445de9fdbb384cb3a20a2bdbf3e51329a13399ba2d302`.
Cancellation, retry, capacity, reset and exact prefill/decode passed.
Workspace and history remained 254934288 and 63410176 bytes.
Against serial-route, all logits and ordered routes agreed at positions
0 and 1, despite intermediate stream differences. The full comparison
failed on 757910 stream coordinates and 254 slots. There were 47
substitutions across 38 groups. The first swap remained 273 for 271
at (2, 43). Greedy IDs agreed on all five inputs.

| Position | First changed sublayer | Slots changed | KL from key-only | Top ten overlap |
|---:|---:|---:|---:|---:|
|0|63|0|0|10|
|1|56|0|0|10|
|2|38|26|0.00214856|9|
|3|16|114|0.02766941|7|
|4|0|114|0.03695229|8|

Fifth margin 0.17144966 versus reference 0.23378277. Only one
rank agreed. Peak absolute error 1.182752, mean 0.160572. Fifth
logits were 1097 (8.397862), 3322 (8.226413), 3980 (8.194665),
35909 (8.089005), 1065 (8.040824), 1050 (8.040750), 33852 (7.958885),
21424 (7.957814), 1115 (7.909656), 1096 (7.892055). Retain the
previous baseline and thresholds.

At 4fde2b8 NumPy exactly reproduced the 31457280 recorded FP32 state
entries of the key-only trace starting from zero. The guarded Mistral
fallback comparison failed on 45 gated values. Peak state error was
1.90734863e-6 with no entry above 2e-6. Of 50 disputed pre-gate reads
decimal favored native on 19, fallback on 26 and neither on five.
The projection intervention at (2, 14) showed zero differences.
Teardown left no compute processes, 2/26 MiB on the two devices,
inference inactive and metrics active. No Spark run or speed claim.

### Isolating state storage across tokens

At 394b52c use the binary64 carry capture above as fixed input.
Keep the independent affine recurrence, convolution and working row
in binary64. After each token's read, round only the recurrent row
to FP32 before advancing. Check projected inputs and convolution
against the capture before comparing gated values.

```sh
python3 -B test/nano_gdp_precision.py "$ROOT" "$CARRY" --storage \
    0 2 4 7 9 11 14 16 18 20 23 25 27 29 32 34 36 38 41 43 45 47 50 52 54 56 59 61 63 66 68 70
```

On core-1 all projection and convolution checks passed. The strict
storage differential failed on four of 245760 gated values.

| Position | Sublayer | Channel | FP32 storage | Binary64 carry |
|---:|---:|---:|---:|---:|
|2|38|1434|1.0244548320770264e-7|1.019798219203949e-7|
|4|7|952|0.00040435791015625|0.0004062652587890625|
|4|41|687|-0.006317138671875|-0.00634765625|
|4|43|992|0.00022411346435546875|0.000225067138671875|

The original independent binary64 replay had no gated misses. These
changes show that widening only local arithmetic cannot reproduce
that carry profile. They do not measure free propagation or justify
changing the official FP32 state contract.

## Conversation GDP differential on core-1

Use the [26-token capture](nano-port.md#teacher-forced-conversation-control)
from 70c3eb0. The ordered CUDA 13.5 SM120a trace has SHA-256
`c6c728a205f74bce54eacfe5e34f4e447964a3403a550361d415c2779eeed6c0`.
It passed assistant EOS cancellation before commit, retry, context bound,
reset and exact prefill/decode logits at four positions. Workspace was
254931088 bytes and history 63840256 bytes. This is a private validation
binary. No performance inference follows from instrumented execution.

Run with the pinned NeMo file and PyTorch 2.12.1 CPU. The first command
at 2329fe9 exits nonzero on this capture. The second at c0bf4bd requires
bitwise reproduction of the native and NeMo state trajectories before
printing counterfactual results.

```sh
python3 -B test/nano_nemo_gdp.py "$ROOT" "$GDP" device.bin --turns --restore
python3 -B test/nano_gdp_factors.py "$ROOT" "$GDP" device.bin 66
```

All 832 GDP steps passed NeMo's internal chunk comparisons. With fixed
native convolution and mixer inputs, 45 of 163577856 state entries
exceeded 2e-6 (peak 3.4570694e-6, mean absolute error 1.50204e-9).
All were in sublayer 66. Gated BF16 samples differed at 318 of 1277952
locations (peak 0.015625), first at position 0, sublayer 4.

The additional `restored` rows give position, sublayer, state max and
mean absolute error, failing state count, changed gated count, gated
max absolute error, flat index of the original peak state difference,
restored error there, and overlaps with original state and gated failures.
With the preceding native state supplied in contiguous value-major
storage, 245 gated samples differed, 176 in common with the uninterrupted
comparison. At the first state breach (5, 66), index 38978 changed from
an error of 2.1457672e-6 to 7.1525574e-7. One state breach remained,
at (24, 66), index 38976, error 2.861023e-6.

### Fixed-input rounding controls

The second command holds sublayer 66 inputs fixed. Mask bits 1, 2, 4
and 8 switch respectively to NeMo key normalization, prediction dot
reduction, decay and beta. Preserve the internal key-major stride for
the Torch reduction even with the preceding native state supplied.
The physical stride affects summation order. Verify this restored
endpoint separately against NeMo. Each printed triple gives count
above 2e-6, max and mean absolute error. Compare the trajectory to
native, each individual step from native history to native, then the
trajectory to a separate binary64 rank-one calculation on the same
inputs. The latter is a diagnostic, independent of the full affine
acceptance test.

| Mask | Trajectory vs native | Single step vs native | Trajectory vs binary64 |
|---:|---:|---:|---:|
|0|0|0|46|
|1|12|0|8|
|2|23|1|5|
|3|31|1|11|
|8|0|0|48|
|9|14|0|8|
|10|24|1|13|
|11|45|1|13|

Setting bit 4 leaves these counts unchanged for every row. Only masks
using the Torch prediction reduction produce the single-step breach.
Key normalization alone also changes accumulated state beyond the
limit. Neither endpoint meets the binary64 bound for all entries.
These comparisons identify rounding sensitivity at fixed inputs.
They cannot assign later routing or greedy changes to this layer.
Keep ordinary arithmetic, the FP32 state contract and all gates unchanged.

### Conversation logits and selection

With the same 26 inputs, run the mixed serial mixer and router
configuration with `--turns` on both scripts as described in the
[conversation runbook](nano-port.md#teacher-forced-conversation-control).
Use the 70c3eb0 ordinary, wide, carry and matched private lane binaries
under separate reservations with distinct trace paths. All four passed
cancellation, retry, reset, capacity and prefill/decode comparisons.
The carry image rejected nonfinite carry before commit. All runs left
the RTX devices free of compute processes at 2/26 MiB. Inference remained
inactive and metrics active.

The mixed reference (PyTorch 2.14.0+cu130, Triton 3.8.0) repeated every
bit of logits, streams, routing and router details. Changing only the
last token changed all four outputs there and no earlier position.
Reference logits SHA-256
`44706462edda4333761d596d4a1b5b5f181737b71c197958057fc595c4f33fba`.
This uses selected Mistral operators and NeMo methods, including the
earlier projection controls. It is not a full official serving capture.

All four strict comparisons **failed**. Each row covers 1040 blocks,
728 groups, 7280 expert slots, and 26 vocabulary vectors. KL goes from
the native image to the mixed reference. Top ten is summed set overlap
out of 260. Predictions below use zero-based positions.

| Image | First differing sublayer at position 0 | Changed slots | Groups with membership changes | Substitutions | Top ten | Mean KL | Max KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordered | 0 | 1709 | 222 | 261 | 231 | .0383280 | .5640432 |
| Wide | 0 | 1694 | 211 | 243 | 229 | .0362150 | .6130160 |
| Carry | 0 | 1716 | 223 | 257 | 231 | .0430850 | .7780202 |
| Matched | 16 | 1521 | 199 | 223 | 227 | .0386497 | .5361071 |

Ordered chose 25415 versus 1073 at position 3 (margins .226520 and
.165124) and 3745 versus 17483 at position 17 (.472687 and .308177).
The other three images agreed with the reference at position 3, but
chose 2731 versus 4803 at position 5 and retained the disagreement at
17. All four agreed with the reference on 24 of 26 greedy IDs. In
particular, the five-position matched result did not generalize to
this conversation. No precision change is justified by these counts.

### CPU versus RTX on the conversation

The Linux scalar capture had SHA-256
`d71d0ec68b384a9687ce6ef956799373ed4352799da69c5a75f9c0fb4376165e`.
The strict comparison **failed** on 262102 of 239208476 checks.
All selected experts, sparse indices, greedy IDs and ordered top tens
agreed. State and routing weight max errors were 2.38419e-7 and
5.96046e-8. At (5, 66), channel 1222 changed five update values,
two stream values there and at 68 and one at 70. This changed 262088
logits at position 5 (max .00437164, mean .000527497, KL from CPU
2.830175e-7). Other logits were identical.

At 4c6f517 run `python3 -B test/nano_gdp_math.py "$ROOT" cpu.bin device.bin`
on Linux. The eight combinations use bit values 1, 2 and 4 for
rounded binary64 instead of Linux float math on decay, beta and the
output gate. The diagnostic requires equal input and convolution, and
exact reproduction of both endpoint states and gated values on all
26 steps of each affected layer. Changing decay alone reproduced all
four observed gate differences regardless of the other bits.

| Position | Sublayer | Channel | CPU | Ordered RTX |
|---:|---:|---:|---:|---:|
|5|66|1222|.0115966796875|.01165771484375|
|11|11|152|1.1384487152e-5|1.1444091797e-5|
|25|25|1472|7.8082084656e-6|7.7486038208e-6|
|25|66|1270|.0019989013671875|.001983642578125|

### Decay-only CPU intervention

At 71e2c80 the additional CPU target changes only GDP decay. It uses
binary64 exp and log1p and rounds each to FP32 before continuing.
Convolution, sigmoid, reduction order, recurrent storage and BF16
boundaries stay fixed. On core-1 the normal CPU capture executable
remained byte-identical to 70c3eb0. Neither image changes GPU code.

```sh
make .build/nano-decay-capture
.build/nano-decay-capture "$ROOT" --turns >decay.bin
python3 -B test/nano_compare_device.py "$ROOT/params.json" decay.bin device.bin --turns >decay.log
python3 -B test/nano_trace_summary.py decay.log --turns
```

With the same nine pinned files the new CPU trace had SHA-256
`7a480cf69a09a6c1ba99eaba25cefbdb621175a602a27c07d41b6373a6c60f83`.
All 239208476 checks passed against the original ordered GPU trace.
State max absolute error fell to 1.19209e-7 and mean to 8.78080e-13.
Weight max error stayed at 5.96046e-8. All other fields matched
exactly, including all 26 vocabulary vectors and top tens with KL zero.
Repeating with `--five` instead of `--turns` and the original five-token
GPU capture passed 46001210 checks. This isolates a sufficient change
for cross-backend agreement on these inputs. It does not resolve the
independent precision failures. The new image remains opt-in.

### Optional official conversation capture

Use the [same external prerequisites](#capturing-the-official-path)
and a new private output directory. At 90cc18d the additional option
keeps the original five-token mode and forces the complete normalized
conversation including internal EOS. The block pass must preserve
all sampled IDs and logits.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_official_capture.py "$ROOT" "$OUTPUT" --turns --blocks
python3 -B test/nano_logits.py --turns --raw-reference --blocks "$OUTPUT/blocks.f32" \
    "$OUTPUT/logits.f32" device.bin
```

Four mock worker tests passed locally and on Linux. On core-1 the
reader accepted the decay comparison and rejected the mixed capture
after reading 1040 blocks and 26 vocabulary rows, first greedy change
at position 3. The actual official worker remains unverified.

### Independent ordered and higher precision replays

On the ordinary 70c3eb0 conversation capture the free-running NumPy
ordered device arithmetic replay reproduced all 239208476 checks
exactly. All greedy predictions and ordered top tens agreed, KL zero.
This establishes reproduction of that arithmetic profile only.

The separate higher precision replay failed **729** checks. First
difference at position 0, sublayer 4, gated output. The breakdown is
226 gated, 81 activation, 8 feed, 123 residual stream, 119 attention
output, 74 index query, 82 state and 16 router weight misses.
Maximum state error was 5.428168e-6 (limit 2e-6). Maximum weight error
was 2.868504e-7 (limit 2e-7). All selected indices and IDs passed.
This replay injects captured intermediates after comparisons. Exact
final logits there do not imply end-to-end high precision agreement.

## Selected weight normalization on the conversation

The 70c3eb0 carry image **failed** nine of 239208476 independent local
higher precision checks on the conversation. All nine were weights
(max error 4.4029423e-7). Its five-position result alone missed this.
At 1b1c6e2 a separate CUDA 13.5 SM120a image retains the carry control
and computes only the ten selected unbiased sigmoids, denominator
and weight normalization in binary64 before rounding each weight
to FP32. Ranking, bias, ties, admission and the supplied FP32 gain
are unchanged. This control does not alter the ordinary build.
The ordinary checked expert object's SASS matched 70c3eb0 exactly.
In the full ordinary executable the disassembly differed only in
compiler-generated anonymous namespace hashes on function names.

Run each GPU command below with its own idle guard and reservation
as above. Use fresh private outputs. Supply the original carry trace
as `carry.bin`. The last command requires 65f81e4 or later.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 \
    .build/nano-weight-route-cuda .build/nano-weight-lane
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-weight-route-cuda "$ROOT"
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-weight-lane "$ROOT" weight.bin --turns
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test/nano_connected.py \
    unused "$ROOT" --trace weight.bin --turns >weight-oracle.log
python3 -B test/nano_trace_summary.py weight-oracle.log --turns
python3 -B test/nano_route_rounding.py carry.bin weight.bin
```

The operator test matched all 512 logits and ten IDs, with max weight
error 2.9802322e-8 against CPU. All 7680 individual and 768 aggregate
BF16 values matched. The conversation passed cancellation, retry, reset,
capacity, nonfinite carry rejection and prefill/decode. The new image
**passed** all 239208476 local higher precision checks. State max
absolute error 4.7641133e-7, mean 1.5282625e-10. Weight max error
1.0357845e-7, mean 9.7939963e-9. SHA-256 digests of the two traces follow.

| Capture | SHA-256 |
|---|---|
| Carry | `4be404d574fb63651493262b98e755012e368ee63f06910f47a066647b7623e5` |
| Weight | `4c72aeb959e03b5127a01e3d5946ed5766bc64a4b4617e6b4ca96b818899b711` |

On each trajectory separately, reconstruct every weight and sum exactly
before changing normalization with fixed logits, IDs and individual rows.
For disputed sums recompute the ideal weighted sum at 80 and 140 decimal
digits and require the same nearest BF16. On carry inputs 8 values favored
the original and 20 the new method. On weight inputs the counts were
11 and 18. The first disagreement at position 0, sublayer 7, sum channel
214 favored the new method. The changed sum propagated. Compared with
carry, 1341 expert slots, 540 sparse slots and one greedy decision
changed (position 3, 1073 to 25415, KL from carry .770381).

Against the mixed reference, 197 groups had membership changes, 218
substitutions, 1633 slot differences and 231/260 top-ten overlap.
Mean KL from this image was .026276 and peak .283379. Greedy agreement
fell to 23/26 (positions 3, 5 and 17 differed). Passing the local
bound does not establish profile parity, and this image retains the
extra binary64 history. Keep it out of ordinary inference.

### Separating products from additions

At ffc752c repeat the previous comparison with an additional CPU flag.

```sh
python3 -B test/nano_route_rounding.py carry.bin weight.bin --stages
```

On core-1 both SHA-256 digests matched the conversation captures above.
Hold the expert order, logits and BF16 expert outputs fixed within each
capture. Compare the original and revised FP32 weights against the same
80- and 140-digit normalization and dot product reference above. For
each disputed channel independently round three sums to BF16. Compute
finite FP32 products and sums with 400 decimal digits, then explicitly
round at the indicated boundaries, including ties. Require the serial
result to reproduce the FP32 replay for both methods. In the output
each pair of bits marks agreement with the reference, original first.

| Reduction | Both correct | Original only | Revised only | Neither |
|---|---:|---:|---:|---:|
| Exact products and addition using stored weights | 33 | 5 | 16 | 3 |
| FP32 products with exact addition | 18 | 13 | 21 | 5 |
| FP32 products and serial FP32 addition | 0 | 19 | 38 | 0 |

These are 28 and 29 observations selected because the final BF16 sums
disagreed. They can overlap across captures. They do not estimate the
error rate on all channels. In 17 observations both methods were correct
at both earlier stages. This includes the first difference on each
trajectory at position 0, sublayer 7, channel 214 (`11 11 01`).
Serial addition moves the original method off the ideal result there.
In 12 of the 19 apparent wins for the original method both weight sets
would have rounded correctly with exact arithmetic after normalization.
Changing weights alone cannot guarantee an improved sum.

All 24 trace controls passed on Linux and macOS, including a product
lost before cancellation and an addition lost just above a BF16
midpoint. No inference arithmetic or tolerance changed.

### Propagating one expert sum

At 84820af and 4e057a2 the CPU intervention locates the first disputed
sum on the carry trajectory. Require the exact-product and rounded-product
results with exact addition to agree with the decimal reference for both
sets of weights. Require only the revised weights to agree after serial
addition. Keep the **original** weights, replacing just this one sum with
the rounded-product result using exact addition. The rest of the CPU
decoder runs from its own outputs. The comparison against the unchanged
carry capture must still report discrepancies.

For the native counterfactual, build the private image at 4e057a2.
This adds a test observer to the carry lane. At position 0, sublayer 7,
require the original value −156/16384 at channel 214 and substitute
−155/16384. Recompute the RMS, up-projection and residual write with
the existing checked operators on the session stream, preserving the
mixed rows and shared branch. Require exactly one replacement on each
pass, including after reset. The fixture shares BOS with the longer
conversation. No trained parameters, kernel code or serving behavior
change. The intervention cannot be used as an inference profile.

Run with private output paths under the exclusive idle GPU reservation
and UUID guard. Repeat in a fresh directory with `--turns` in place of
`--five` on the native commands and append `--turns` to the paired report.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 \
    .build/nano-carry-lane .build/nano-sum-intervention
export INKLEBERRY_TEST_TIMEOUT_SECONDS=1800
for image in carry-lane sum-intervention; do
    python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
        ".build/nano-$image" "$ROOT" "$image.bin" --five || exit 1
done
OPENBLAS_NUM_THREADS=1 python3 -B test/nano_profile_delta.py \
    carry-lane.bin sum-intervention.bin --root "$ROOT" >paired.json
```

On core-1 SM120a, CUDA 13.5, the control captures matched the earlier
carry traces byte for byte. Both images passed cancellation, retry,
capacity, reset and readout checks. Both reservations ended with no
compute processes and unchanged service state. SHA-256 of the intervened
captures follows.

| Input | SHA-256 |
|---|---|
| Five | `5ab3d31d45674c2efcbf007cf5ae123d08dc143936e26e2564d392c5fc3b3e4d` |
| Conversation | `08d98fd3647ea78406ff91cbe5b1ff9ee981c77c0a7cbd0dc7f4100cad8c957f` |

Both traces first differ by exactly one BF16 step at the selected sum.
One normalized value, 82 up-projection entries and 31 residual entries
change in that block. Expert order first changes at sublayer 14.
Membership first changes at sublayer 30, still at BOS. Expert 177 replaces
65. The cutoff gaps before and after are .00021608174 and .00006835163.
The paired report recomputed gate projections, rankings and weights for
each route. All changed sets had positive margins on both sides.

| Teacher-forced input | Changed expert slots | Changed sets | Substitutions | Sparse slots changed | Greedy matches | Top-ten overlap | Mean KL | Peak KL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Five | 344 | 36 | 43 | 4 | 4/5 | 47/50 | .017465 | .043046 |
| Conversation | 1319 | 175 | 194 | 495 | 26/26 | 239/260 | .030648 | .503746 |

KL is from the unmodified carry image to the intervention. All attention
prefixes are short enough to include every position. Sparse slot changes
describe order only. On the conversation the peak KL occurs at position
3 but the winner stays 1073. On the five-token fixture the last winner
changes from 33852 to 3704. The margin falls from .169558 to .076978 and
KL is .00982648. The ten IDs agree as a set.

| Rank | Carry ID | Logit | Changed ID | Logit |
|---:|---:|---:|---:|---:|
| 1 | 33852 | 8.126234 | 3704 | 8.036261 |
| 2 | 3704 | 7.956676 | 2104 | 7.959283 |
| 3 | 1049 | 7.887869 | 1096 | 7.952807 |
| 4 | 3980 | 7.878167 | 3980 | 7.929393 |
| 5 | 2104 | 7.862627 | 33852 | 7.899467 |
| 6 | 1097 | 7.828109 | 1049 | 7.852137 |
| 7 | 1096 | 7.749255 | 1097 | 7.846556 |
| 8 | 1110 | 7.723443 | 1050 | 7.591551 |
| 9 | 1050 | 7.603014 | 1110 | 7.545518 |
| 10 | 1266 | 7.525293 | 1266 | 7.530734 |

This is a sufficient perturbation to change the decision on the carry
trajectory. It does not explain the entire ordered versus wide difference
or establish which ID the official packed worker produces.

### Independent sum replay and fixed routes

Use the CPU driver on the original carry trace. To replay the
conversation omit `--five` from the first two commands and replace it
with `--turns` on the summary. Use distinct private output files.
The driver keeps the existing exact comparator active. A changed
trajectory fails comparison by design. Check complete extents and
the miss breakdown in each log before comparing the two independent
outputs with the corresponding GPU captures.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B test/nano_sum_intervention.py "$ROOT" carry-lane.bin original.bin --five >original.log
python3 -B test/nano_sum_intervention.py "$ROOT" carry-lane.bin changed.bin --five --intervene >changed.log
python3 -B test/nano_trace_summary.py changed.log --five
python3 -B test/nano_compare_device.py "$ROOT/params.json" changed.bin sum-intervention.bin --five
```

On core-1 the unmodified five-token replay reproduced the two known
state misses. The intervention changed 38659006 comparisons against
the unmodified capture. The CPU and GPU intervention traces matched
byte for byte, including all 1310720 logits. All 46001210 comparisons
between those two passed.

On the 26-position conversation the strict free-running CPU replays
against their respective GPU trajectories differed only in exported
FP32 GDP state. The original had 27 exact misses, first at position 1,
sublayer 43, index 71195, maximum error 4.656613e-10. The intervened
trajectory had 24, first at position 6, sublayer 34, index 7865,
maximum 1.862645e-9. Both passed all 239208476 checks under the
existing device comparison limits (2e-6 for state). Every logit, route,
weight and sparse choice matched exactly, with zero CPU to GPU KL.
Comparing the intervened CPU replay to the **unchanged** GPU baseline
instead failed 200168078 checks. These are distinct from the earlier
carry and weight observations.

At ed7a1e9 keep the same one-value change and force all 140 groups
to use the original carry membership. Recompute the weights on the new
trajectory. Either rerank the original IDs using current biased FP32
scores with lower ID breaking ties, or also hold the selection order.
No reference weights or expert outputs feed the decoder.

```sh
for mode in membership order; do
    python3 -B test/nano_sum_intervention.py "$ROOT" carry-lane.bin "$mode.bin" \
        --five --intervene --fix "$mode" >"$mode.log"
    python3 -B test/nano_profile_delta.py carry-lane.bin "$mode.bin" >"$mode.json"
done
python3 -B test/nano_route_rounding.py membership.bin order.bin --orders --sum-base carry-lane.bin
```

| CPU intervention | Substitutions | Changed slots | Fifth ID | Margin | KL from carry |
|---|---:|---:|---:|---:|---:|
| Unrestricted | 43 | 344 | 3704 | .076978 | .00982648 |
| Fixed membership | 0 | 263 | 33852 | .066132 | .00528426 |
| Fixed membership and order | 0 | 0 | 3704 | .055448 | .00461844 |

Thus changing expert membership is unnecessary for this particular
flip. The two fixed-set controls first differ in order at position 0,
sublayer 14. Through the first residual difference, align individual
outputs by expert ID and require identical gates, selected sets and
expert values. Cross normalization order and addition order separately.
The original checker rejected the deliberate change at channel 214.
At 50e6925 the explicit `--sum-base` mode derives and requires that
change, verifies the original sum independently and rejects a missing
or additional change there. Both crossed endpoints must reproduce.

* At position 1, sublayer 25, channel 492, changing normalization order
  alone moves the sum from 1.30534172e-5 to 1.31130219e-5. The residual
  stays identical.
* At position 3, sublayer 48, channel 747, changing addition order alone
  moves the sum from .00233459473 to .00234985352. One normalized entry,
  19 up-projection entries and four residual values differ, starting at
  residual index 1268. Both normalization orders give the same result
  for each addition order. End the fixed-input comparison here.

### Five-position weight control

Repeat the weight lane and connected replay with `--five` and fresh
paths. On core-1 all 46001210 higher precision checks passed. The
trace digest is
`ea07ad02f4d702dc91f4682543d19e4ee84c06902d25a38e4916e90bc545b0f4`.
The five greedy IDs were 1468, 1010, 1032, 1010, 1096. The fifth
margin was .22414017. The top ten were 1096 (8.114613), 2104
(7.890472), 3704 (7.876396), 1049 (7.770541), 1097 (7.746193),
3980 (7.633508), 33852 (7.612893), 1110 (7.548828), 1050
(7.521179), 1065 (7.491789). Fifth KL from ordered was .02770926
and from wide .02138063. Each shared nine of the top ten. KL from
the weight control to the serial-route mixed reference was .07297406.
The fifth decision disagreed with all three. No official result is
inferred from this comparison.

## Logical expert capture and selector replay

At 152b633 add `--router-detail` to the [official block capture](#optional-official-conversation-capture).
Omit `--turns` from **both** commands for five positions. Supply the original
ordered trace of the same inputs and a fresh private output directory.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_official_capture.py "$ROOT" "$OUTPUT" --blocks --router-detail --turns
python3 -B test/nano_nemo_compare.py "$ORDERED" "$OUTPUT" --router-detail --turns >private-report.json
```

The optional worker observes the FP32 gate output and scoring bias at
each of 28 routed blocks per position. In the pinned Mistral fork,
`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:681–695`
invokes the modular selector. Its `router/base_router.py:279–291`
callback exposes logical IDs before physical remapping. The capture
refuses occupied callbacks, missing observations (including monolithic
paths that bypass selection), reordered layers and malformed records.
The instrumented pass must preserve the baseline sampled IDs and logits.

The callback exposes IDs only. After removing the hooks, replay
`sigmoid_bias_topk` from the pinned NVIDIA `moe.py:105–151` one row at a
time using score-space bias, ten experts and scale 3.16. Require identical
ordered IDs before writing any replayed weights. The manifest identifies
the observed logical IDs in `routes.i32`, replayed weights in `router.f32`,
block indices and both digests. The existing [margin reader](#router-capture-and-score-margins)
uses the same binary layout. It reports exact differences and exits
nonzero on disagreement. Weight comparisons describe selector replay.
They cannot prove which weight values a fused expert kernel consumed.

On core-1, use saved mixed Mistral and NeMo captures containing the
original selector outputs. Keep the existing guard and exclusive
reservation. The source directory supplies the same hash-checked
Mistral operators as the earlier fixed-input comparison.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_mistral_ops.py "$ROOT" "$MISTRAL" \
    --router-replay "$MIXED_FIVE" --router-replay "$MIXED_TURNS"
```

SM120a with Torch 2.14.0+cu130 and Triton 3.8.0 reproduced the complete
ID and detail files byte for byte across 140 and 728 groups respectively
(8680 IDs and weights). The command still **failed** on the same seven
activation codes. Both GPUs were clear at teardown, with inference
inactive and metrics active. Six hook controls and 17 NeMo controls
passed on macOS and Linux CPU. The full packed worker, including its
callback path, remains unverified on supported hardware.

### Conversation activation intervention

At 7921ef9 run the CPU comparison with the previously saved curve
(`ab6a041a85588695311951c5bc61087f54904551dfba721c2de1a2b69a1d7cb8`)
and the 70c3eb0 ordinary 26-position trace
(`c6c728a205f74bce54eacfe5e34f4e447964a3403a550361d415c2779eeed6c0`).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test/nano_activation_effect.py \
    "$ROOT" "$ORDERED_TURNS" curve.bin --turns
```

For the seven differing BF16 codes, evaluate the real clamped square
with decimal exponentiation at 80 and 140 digits and round once to
nearest-even BF16. Both precisions agreed. The six small codes 13576,
13592, 13608, 14728, 14744 and 14760 favored the Mistral curve. At
16561 (5.53125) the single rounding gave 28.375 like the ordinary
profile, versus 28.25 from Mistral. This diagnostic omits intermediate
FP32 rounding and does not define a new arithmetic contract.

On Linux core-1 the checkpoint-backed W1 reconstruction and original
activation matched every captured dense and shared activation. Replacing
only the activation curve **failed** exact agreement at 443 of 4259840
values across 143 feeds. Only one converted value changed, from input
code 14728 at position 4, sublayer 5. The original W2 reconstruction
matched the capture there, and the changed input produced identical
BF16 W2 outputs. The other feeds had identical converted operands.
Thus this intervention leaves all dense and shared updates unchanged
on these inputs. It cannot explain the conversation's greedy splits.
The routed expert path and other trajectories require separate evidence.

## Free-running carry and weight replay

At 60c3ab6 the NumPy reference can propagate the private
[carry and weight profile](nano-port.md#private-carry-and-weight-sessions)
from embeddings through logits. Keep the same five and 26 input IDs
and trace digests as the earlier [local checks](#selected-weight-normalization-on-the-conversation).
Keep ranks in FP32, including score bias and lower-ID tie breaks.
Only selected unbiased probabilities and their normalization use
binary64 before rounding to FP32. The diagnostic uses the supplied FP32
gain. A negative control keeps expert 9 in a ten-way selection even
when a wider ranking would replace it with expert 10.

Use the authenticated checkpoint on Linux with one BLAS thread. Run
each command separately so a failed exact check leaves its summary
and the other diagnostics available. The GDP scans require 4c19970 or
later. Keep private captures and reports outside the repository.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B test/nano_connected.py unused "$ROOT" --trace "$WEIGHT_FIVE" \
    --five --weight-diagnostic --free-running >five.log
python3 -B test/nano_trace_summary.py five.log --five
python3 -B test/nano_connected.py unused "$ROOT" --trace "$WEIGHT_TURNS" \
    --turns --weight-diagnostic --free-running >turns.log
python3 -B test/nano_trace_summary.py turns.log --turns
python3 -B test/nano_state_rounding.py "$ROOT" "$WEIGHT_TURNS" --turns --scan-carry
python3 -B test/nano_state_rounding.py "$ROOT" "$WEIGHT_TURNS" --turns --serial-carry
```

On core-1 all 46001210 five-position comparisons passed exactly.
The fifth prediction was 1096. The 26-position exact replay **failed**
22 of 239208476 checks, all FP32 observations of binary64 GDP state.
Among 163577856 state entries, maximum absolute error was 4.656613e-10,
mean absolute error 5.550654e-18 and maximum relative error 1.168771e-7.
These differences pass the separate 2e-6 absolute bound. All 7280 expert
IDs, 7280 weights, 2808 ordered sparse IDs, 6815744 logits and 260
top-ten ranks were exact. Greedy agreement was 26/26 and KL zero at
each position. This is reproduction of the private profile. Agreement
with the mixed reference remains 23/26.

At 3137c6a the independent scan found the same 22 entries, including
two at position 13, sublayer 4. Its binary64 recurrence multiplies by
the full affine update matrix. For each disputed coordinate the scan
recomputed the affected row from zero at 60 and 100 decimal digits
using the captured convolution and independently projected gates.
Both decimal precisions chose the same FP32 values. They agreed with
the GPU at 20 disputed entries and the affine calculation at two.

| Position | Sublayer | Flat index where GPU differed from decimal | Distance to FP32 midpoint in ULP |
|---:|---:|---:|---:|
| 5 | 43 | 16393 | 8.324754e-8 |
| 22 | 27 | 85905 | 6.186711e-7 |

### Isolating update order and device factors

The 4c19970 CPU scan uses the serial innovation form with binary64
history, host math functions and an ordered sum over each key. It
keeps the trace input and convolution fixed. It reproduced the GPU
at both entries where decimal rounding favored the affine calculation.
It **failed** at two other coordinates. Decimal rounding favored the
GPU in both cases. This separates these observations from the two
decimal disagreements above.

At 589b6f3 the optional test helper receives six FP32 operands per head
(decay projection, bias, scale parameter and three beta projections)
over a pipe. It invokes only the existing CUDA gate and decay functions
and returns four binary64 factors. No state values enter the helper.
Run on a reserved idle RTX GPU with the approved UUID. The Python
driver launches the helper through the repository guard.

```sh
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 .build/nano-carry-factors
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B test/nano_state_rounding.py \
    "$ROOT" "$WEIGHT_TURNS" --turns --serial-carry \
    --device-factors "$CUDA_RUNTIME_PATH" .build/nano-carry-factors
```

On core-1 with CUDA 13.5 SM120a, FMA contraction and flush-to-zero
disabled, each row below checked all 163577856 FP32 observations.
Coordinates are zero-based position, sublayer and flat state index.

| Mode | Decay | Beta | Exact misses | Coordinates |
|---:|---|---|---:|---|
| 0 | Host | Host | 2 | (7, 52, 85817), (20, 63, 135332) |
| 1 | Device | Host | 1 | (20, 63, 135332) |
| 2 | Host | Device | 1 | (7, 52, 85817) |
| 3 | Device | Device | 0 | None |

The combined command intentionally returns failure if **any** mode
fails. Mode 3 shows that the serial CPU state update reproduces the
trace when given the same factors. Its factor inputs are shared with
the implementation. It cannot replace either independent check.
All 23 CPU trace controls passed on Linux and macOS. GPU teardown
left no compute processes and service state unchanged. No arithmetic
profile was promoted.

## Literal completion differential

Use the original five-position diagnostic and the conversation as
separate controls. Here the teacher-forced input is `The capital of France is`
without BOS, chat framing or generated tokens. Mistral Common 2.0.0rc1
and the native tokenizer both returned 2599, 9056, 1398, 10188, 1460.
The capture at 93024cf and reference at b286794 use `--literal`.
The original projection and expert-sum interventions reject this
fixture. The report readers use `--five` for the file extent only.
Keep each input's traces in a separate private directory.

On core-1 with the same pinned checkpoint, CUDA 13.5 and SM120a, run
each device command under a fresh reservation and guard as above.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
make CUDA_ARCH=120a CUDA_ROOT=/usr/local/cuda-13.5 \
    .build/nano-capture .build/nano-decay-capture \
    .build/nano-device-lane .build/nano-weight-lane
.build/nano-capture "$ROOT" --literal >cpu.bin
.build/nano-decay-capture "$ROOT" --literal >decay.bin
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-device-lane "$ROOT" device.bin --literal
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    .build/nano-weight-lane "$ROOT" weight.bin --literal
python3 -B test/nano_compare_device.py "$ROOT/params.json" cpu.bin device.bin --five
python3 -B test/nano_compare_device.py "$ROOT/params.json" decay.bin device.bin --five
```

Both RTX images reproduced every final logit after reset and prefill,
passed cancellation, retry and context checks, and released the GPU.
Carry-weight also rejected a nonfinite state before commit. No service
changes or remaining compute processes were observed.

Ordered CPU versus ordered RTX **failed** 15 of 46,001,210 comparisons.
The first difference was gated entry 1403 at position 2, sublayer 70.
Twelve update entries and stream entry 5980 differed there. The other
gated difference was entry 469 at position 4, sublayer 34. All 1,310,720
logits matched exactly. Repeating with just the [CPU decay change](#decay-only-cpu-intervention)
cleared all 15 misses. This isolates a sufficient change for this
comparison, without selecting a production arithmetic policy.

### Mixed reference

Repeat the [mixed reference procedure](nano-port.md#teacher-forced-conversation-control)
with `--literal` in place of `--turns` for generation and omit
`--turns` for the five-row comparison. Run the comparisons separately
and retain the nonzero exits. Each JSON report contains all 140 groups,
512 scores per side, observed IDs, reconstructed margins and block errors.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_nemo_text.py "$ROOT" "$SHORTCUT" mixed --literal \
    --device --scaled --causal --fixed --fp32-conv --rounded-read \
    --mistral "$MISTRAL_OPS" --w4a8 --fla --sparse --wide \
    --serial-mixers --serial-route --router-detail
python3 -B test/nano_nemo_compare.py device.bin mixed --router-detail >device.json
python3 -B test/nano_nemo_compare.py weight.bin mixed --router-detail >weight.json
```

The PyTorch 2.14.0+cu130 and Triton 3.8.0 reference repeated logits,
residual streams, router details and IDs exactly. Changing just the
last token affected all four outputs only at that position. Reference
logits SHA-256 `f8a1e3f251faa14c70c704de5a2c8932573945138a293f18b5d51ec36407d9aa`.
CPU, both RTX profiles and this reference chose 2142, 1398, 1327, 1460
and 13125. The final ID decodes to ` Paris`. **All three strict comparisons
failed** against the mixed reference. KL runs from native to mixed.
Changed groups count membership differences and slots count order too.

| Native | Changed blocks / 200 | Changed slots / 1400 | Changed groups / 140 | Substitutions | Top ten overlap / 50 | Mean KL | Final KL | Final margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordered CPU | 199 | 375 | 44 | 45 | 49 | .005074 | .002130 | 2.643548 |
| Ordered RTX | 199 | 375 | 44 | 45 | 49 | .005074 | .002130 | 2.643548 |
| Carry-weight RTX | 197 | 400 | 48 | 51 | 47 | .004449 | .001116 | 2.761741 |

The mixed final margin was 2.728112. All final top-ten sets matched.
Six ordered ranks and seven carry-weight ranks matched. In descending
mixed rank order, the final logits were

| ID | Mixed | Ordered RTX | Carry-weight RTX |
|---:|---:|---:|---:|
| 13125 | 17.39037 | 17.31017 | 17.36904 |
| 2142 | 14.66225 | 14.66662 | 14.60730 |
| 1327 | 13.10756 | 13.15422 | 13.10506 |
| 1263 | 12.90954 | 13.03587 | 12.90970 |
| 13177 | 12.80417 | 12.67168 | 12.86413 |
| 92765 | 12.75464 | 12.76807 | 12.78247 |
| 18360 | 12.44474 | 12.48972 | 12.44091 |
| 9178 | 12.34451 | 12.45500 | 12.41595 |
| 1745 | 12.33728 | 12.48039 | 12.53184 |
| 77842 | 12.31185 | 12.35585 | 12.31662 |

At position zero ordered first differed at sublayer 2 in a single
stream entry (7861, absolute error 0.00006103515625). Carry-weight first
differed at sublayer 5 in 2766 entries. Both preceded the first changed
membership at sublayer 9. For experts 116 and 343 the binary64 diagnostic
scores including bias were .06435187 and .06369594 in both native RTX
images, versus .06392294 and .06445078 in mixed. Native selected 116 and
mixed selected 343. Expert 105 was the strongest excluded expert in
both, giving selection margins .00008512 and .00047218 respectively.
The changed memberships cannot explain the earlier stream differences.
Agreement on this prompt leaves the [original precision investigation](#independent-ordered-and-higher-precision-replays)
and full official packed parity open.

### Independent arithmetic and state checks

Run the following separately on Linux with one BLAS thread. Keep the
comparison output even on failure. Use `test/nano_trace_summary.py LOG --five`
on each connected log to check completeness.

```sh
python3 -B test/nano_connected.py unused "$ROOT" --trace cpu.bin --literal \
    --scalar-diagnostic --free-running >cpu-replay.log
python3 -B test/nano_connected.py unused "$ROOT" --trace device.bin --literal \
    --device-diagnostic --free-running >device-repro.log
python3 -B test/nano_connected.py unused "$ROOT" --trace weight.bin --literal \
    --weight-diagnostic --free-running >weight-repro.log
python3 -B test/nano_connected.py unused "$ROOT" --trace device.bin --literal >device-bound.log
python3 -B test/nano_connected.py unused "$ROOT" --trace weight.bin --literal >weight-bound.log
python3 -B test/nano_state_rounding.py "$ROOT" weight.bin --scan-carry
python3 -B test/nano_state_rounding.py "$ROOT" weight.bin --serial-carry
```

All five connected runs covered 46,001,210 comparisons each. The CPU
and ordered device profiles reproduced their respective arithmetic
exactly. Carry-weight free-running replay **failed** on two observed
FP32 GDP states, maximum absolute error 9.094947e-13. All free-running
replays reproduced their native logits exactly with KL zero.

The separate higher-precision checks substitute observed intermediates
after comparison. Ordered **failed** 101 entries (42 gated, 17 activation,
13 attention, 5 feed, 24 streams), first at position 0, sublayer 0,
gated entry 382. Carry-weight passed all local checks with maximum
state error 3.291946e-7 and weight error 9.091767e-8.

The serial innovation update matched all 31,457,280 carry-weight state
observations. The affine scan **failed** the two entries above. At 60
and 100 decimal digits the same row recomputed from zero agreed with
the device at (position 1, sublayer 56, flat index 112761) and the
affine result at (3, 18, 128011). These entries were respectively
3.244049e-4 and 6.348733e-7 ULP from a rounding midpoint. Neither
calculation is a universally exact oracle. No gate changed.

### Optional official literal capture

Use the [official environment and guard](#capturing-the-official-path)
and a new private output directory. The input starts at 2599 with no
BOS. The hook forces the following four IDs and preserves all five
original logit vectors. Compare each native trace separately using the
five-row default. The hook tests use CPU tensors only. Official packed
execution on this fixture remains unverified.

```sh
python3 -B tools/run_cuda_smoke.py "$CUDA_RUNTIME_PATH" \
    python3 -B test/nano_official_capture.py "$ROOT" "$OUTPUT" \
    --literal --blocks --router-detail
python3 -B test/nano_nemo_compare.py device.bin "$OUTPUT" --router-detail
python3 -B test/nano_nemo_compare.py weight.bin "$OUTPUT" --router-detail
```

### Isolating the first literal residual mismatch

At 7e72fe1 use `python3 -B test/nano_literal_writer.py "$ROOT"
device.bin weight.bin mixed/blocks.f32` on CPU. The reader verifies
the first attention input at every position and requires identical
incoming residuals, attention updates, feed inputs and feed updates
between native profiles at position zero, sublayer 2. Cross the ordered
and wider writer coefficients independently at the attention and
feed writes. The observed outputs reproduce both captured native rows.

Only switching the feed writer changes stream 2, channel 1717 (flat
7861). Ordered gives −0.0081787109375, wide gives −0.00811767578125.
Recomputing the unrounded sigmoid coefficients and sum with the fixed
operands at 60 and 100 decimal digits selects the latter BF16 value.
Both attention choices followed by the wide feed write match the mixed
block exactly. The mixed internal operands were not captured here.
This locates a sufficient native change, without establishing how the
mixed kernel rounded internally. All 31 offline trace controls passed
on Linux and macOS.

## Expanded paired measurements · feed census and task panel

Run the independent CPU census against matching teacher-forced traces
from the serial and 40-write profiles in this order.

```sh
python3 -B test/nano_mx_accuracy.py --all-feeds "$ROOT" \
    "$ORDERED/five.bin" "$VECTOR/five.bin" \
    "$ORDERED/literal.bin" "$VECTOR/literal.bin" \
    "$ORDERED/turns.bin" "$VECTOR/turns.bin"
```

Check every embedding-derived layer-zero input before comparing dots.
For all 32 feed W2 matrices, evaluate both reductions on each source's
decoded activation. Check the source profile against its recorded
projection even when a previous input is repeated. Expect 2,304 records
after inventory (36 positions × 2 sources × 32 matrices). The 7,077,888
row observations include shared prefixes. For a distinct-input report
use only records with null `duplicate_of`, count rows, sum misses,
weight mean errors by rows and retain the largest maximum. Also report
by layer and source. This covers one projection family on existing traces.
It does not establish accuracy on unseen inputs or other operators.

### Checkpoint arithmetic results

Signed bbfc40a on core-1 with CUDA hidden, one BLAS thread and four
CPU workers completed all 2,304 checks. Inputs were the ordered
`m5-full` and vector `23eba10` join traces on checkpoint
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`. The private inventory
and JSONL have SHA-256
`d465d4d7a0d27dfa97f6b80fcc45867b878656661dc8cf86365229e683e96635`.
Each observed native projection agreed with its own simulated
reduction. Deduplication removed 85 repeated activation vectors on
the same matrix. Rows from the same trace are correlated.

| Inputs | Rows | Mean absolute error, ordered / vector | Max absolute error, ordered / vector | BF16 misses, ordered / vector |
| --- | ---: | --- | --- | --- |
| Distinct per matrix | 6,816,768 | 7.29224e-7 / 2.24861e-7 | .00493148 / .000439614 | 868 / 527 |
| Ordered, repeats included | 3,538,944 | 7.74991e-7 / 2.35458e-7 | .00493148 / .000439614 | 454 / 285 |
| Vector, repeats included | 3,538,944 | 7.79732e-7 / 2.35488e-7 | .00370898 / .000316337 | 452 / 256 |

Accumulation errors precede BF16 conversion. Vector had lower mean
error on each of the 32 matrices. Across distinct inputs, 983 rounded
outputs differed. Both profiles missed the exact BF16 target on 228
rows. Eleven exact sums were ties. Of 209 sums within one FP32 ULP
of a BF16 boundary, 89 had differing stores. Maximum absolute stored
errors were .5 and .25 respectively. Arithmetic alone cannot select
the correct fifth token or establish the quality of changed routes.

### Task protocol

The `nano-full-tasks-chat` and 40-write `tasks-chat` test targets use the
same low-effort typed requests with 128 output tokens and independent
request state. Under the normal exclusive reservation and UUID guard,
run the following for each binary, storing records privately.

```sh
python3 -B test/nano_tasks.py --run "$CUDA_RUNTIME" "$CHAT_BINARY" "$ROOT" > "$RECORDS"
python3 -B test/nano_tasks.py --compare "$ORDERED_RECORDS" "$VECTOR_RECORDS"
```

The pinned panel reuses a prepared session across 504 independent
requests, avoiding repeated checkpoint loads. The initial 637c535
driver split the same inputs into 12 groups of 42. Local native prompt
encoding produced 23,933 IDs in total, at most 76 per request. Only
the test driver increases the aggregate ID buffer. Session capacity
still follows the longest prompt plus 128. Use the existing guarded
long-run timeout for the ordered control. Count
capped or empty answers as misses. Reject malformed or missing records
and provider failures. Compare paired outcomes against the same fixed
answers, including exact JSON bytes. Each family has 72 synthetic
questions generated from a few templates. Code output prediction,
month names, short retrieval and tool serialization cannot establish
open-ended coding, multilingual fluency, long-context performance or
tool use. No panel result replaces independent logits or changes a gate.

### Three connected reference comparisons

At 637c535, replay the six pairings with
`test/nano_nemo_compare.py NATIVE MIXED --router-detail`, adding
`--turns` only for the conversation. Use the same ordered traces as
the census and the joined QKV vector traces. Verify the three mixed
logit hashes recorded above (c0109544, f8a1e3f2 and 44706462) before
comparison. These are previously captured independent operator
compositions, with the respective precision controls documented for
each fixture. All six strict comparisons failed. The table counts
teacher-forced positions, common top-ten entries and routed blocks
with changed expert sets. KL runs from native to mixed.

| Fixture | Profile | Greedy | Top ten | Changed sets | Mean KL | Max KL |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Five IDs | Ordered | 2/5 | 41/50 | 88/140 | .210773 | .444655 |
| Five IDs | Vector | 2/5 | 39/50 | 96/140 | .355427 | 1.173575 |
| Literal | Ordered | 5/5 | 49/50 | 44/140 | .005074 | .013265 |
| Literal | Vector | 5/5 | 48/50 | 50/140 | .004463 | .008296 |
| Conversation | Ordered | 24/26 | 231/260 | 222/728 | .038328 | .564043 |
| Conversation | Vector | 22/26 | 236/260 | 222/728 | .044563 | .774034 |

Across these fixed positions, ordered matched 31/36 and vector 29/36.
Vector was closer by KL at 17/36 positions. The largest vector KL
occurred at zero-based diagnostic position 1, where both native
profiles chose 1010 and mixed chose 1104 with margin .02402.
The native profiles disagreed at diagnostic position 4 and conversation
positions 5 and 12. On the latter two, mixed agreed with ordered
(4803 and 1913) while vector chose 2731 and 1046. Mixed margins were
.01303 and .25190. Vector had lower KL at both of those positions.
Keep discrete and distributional results separate. High local arithmetic
accuracy does not resolve any failed connected comparison. Three short
inputs cannot establish model-level acceptance.

### Paired synthetic panel · 83ca170

Guarded SM120a, one prepared session per profile. Use the ordered
`nano-full-tasks-chat` and 40-write vector `tasks-chat` targets above.
Both completed all 504 requests. The offline paired replay reproduced
the report byte for byte. Panel SHA-256
`7ae02ce10fda2ed8c413ea818859ac3a3d9f0bc1b01f015814d6ddbdcfa25be5`.
Ordered record SHA-256
`f633fbd420513ad601c22bb5ebd644e99ba9fae66ff4e1ec77b7db38de49e8b5`.
Vector record SHA-256
`ecbbb5a48a04cae18f4f33cf3dbc48746f3c3570916f72cc2dce2a862939d16a`.

| Exact answers | Vector pass | Vector miss |
| --- | ---: | ---: |
| Ordered pass | 496 | 4 |
| Ordered miss | 3 | 1 |

Ordered 500/504, vector 499/504. All 432 cases outside month names
matched their references on both profiles. The seven discordant records
were all unique failures. Preserve case and count incompletes as misses.

| Failed profile | Capitalization only | Incomplete |
| --- | --- | --- |
| Both | 00 Enero | None |
| Ordered only | 45 Agosto | 57 ottobre, 63 novembre |
| Vector only | 04 Styczeń | 28 maj, 41 július, 64 listopad |

IDs have the `multilingual-` prefix. Capitalized answers named the
expected month. Incomplete entries name the **expected** answer.
The harness stores a sentinel for output limit or empty EOS, so it
cannot establish the meaning of any partial generation. Neither profile
produced a completed wrong month. Seven discordant template cases
do not establish superiority or noninferiority. The connected comparison
still fails. This measures the selected profiles, not an independent
full official capture or a fresh panel run of the indexed build.

## B1 operator gate

Use the separate opt-in profile `nano-device-tree-rms-trial-v1` and
the Track A fixed replay and weight image. Keep the ordered vector
control frozen at `d54cbf3`. The first experiment changes only FP32
reduction order. Preserve BF16 boundaries, the prepared mixture,
centered LayerNorm, epsilon and reciprocal square-root expression.

Before any connected run, compare the actual tree operators to serial
left-to-right FP32 and an independent FP64 calculation on identical
inputs. For each shape separately require no increase in mean or maximum
absolute sum error (including LayerNorm mean numerator and centered
sum of squares separately), and no increase in the number of outputs
missing the correctly rounded BF16 reference. Count per-row wins and
losses rather than presuming any summation order always wins.
Require exact zero and constant behavior, propagation of nonfinite and
overflow faults, and agreement for both outputs of the paired kernel.
Use 512 deterministic finite rows per shape plus separate edge cases.
A failed operator gate stops B1 before connected quality and timing.
The independent model acceptance and prior regression gates stay fixed.

### B1 SM120a qualification

Signed 69fb576, CUDA 13.5, RTX PRO 6000 Blackwell Max-Q. The isolated
`nano-rms-tree` fixture passed all five shapes, both paired outputs
and zero, constant, NaN, infinity and overflow controls. Each cell below
shows serial FP32 / B1 against FP64. Errors are absolute before division
by the row width. BF16 misses count final normalized elements per shape.

| Shape and reduction | Mean error | Maximum error | BF16 misses |
| --- | ---: | ---: | ---: |
| RMS 768 squares | 0.0721373 / 0.00329087 | 0.198708 / 0.0110982 | 30 / 7 |
| RMS 3072 squares | 1.17354 / 0.0122526 | 2.11932 / 0.0453817 | 367 / 10 |
| LayerNorm 128 sum | 1.94055e-5 / 6.97706e-6 | 1.64881e-4 / 4.05516e-5 | — |
| LayerNorm 128 centered squares | 0.00246785 / 0.000691970 | 0.0106725 / 0.00299936 | 8 / 6 |
| LayerNorm 3072 sum | 0.000463556 / 5.74957e-5 | 0.00554806 / 0.000242252 | — |
| LayerNorm 3072 centered squares | 1.03245 / 0.0125627 | 3.31714 / 0.0422526 | 793 / 127 |
| Mixed RMS 3072 squares | 0.247650 / 0.00560054 | 0.525503 / 0.0193718 | 308 / 0 |

B1 reduced the aggregate BF16 miss count from 1506 to 150. It still
increased individual errors, including 89 of 512 LayerNorm 128 sums.
The fixture measures operator arithmetic only.

The connected `five` trace (SHA-256
`4e787649d6d8351449743b7f8afdd4a5aa705c68d32e85eaf0191b3b8cc47924`)
used forced inputs 1, 42, 17, 42, 2047. Eager and graph picks agreed
within B1. The lane's cancellation and invalid-status checks passed.

| Profile | Greedy IDs |
| --- | --- |
| Frozen Track A | 1468, 1010, 1032, 1010, 1682 |
| Ordered | 1468, 1010, 1032, 1010, 3980 |
| Independent mixed | 1468, 1104, 1032, 1266, 1050 |
| B1 | 1035, 2142, 1032, 1010, 1050 |

| Five-position comparison | Greedy | Top ten | Mean KL | Maximum KL |
| --- | ---: | ---: | ---: | ---: |
| B1 → Track A | 2/5 | 35/50 | 0.320186 | 1.098138 |
| B1 → ordered | 2/5 | 39/50 | 0.181205 | 0.529315 |
| B1 → mixed | 2/5 | 40/50 | 0.197260 | 0.449960 |
| Track A → mixed | 2/5 | 39/50 | 0.355427 | 1.173575 |
| Ordered → mixed | 2/5 | 41/50 | 0.210773 | 0.444655 |

B1 gained the fifth mixed prediction and lost the first. Its first
two predictions conflict with the fixed prefix expectations in
`test/nano_callback.h` and `test/nano_request_trial.h`. The lane result
alone does not establish a callback or state-management defect.
Retain Track A and leave the existing expectations unchanged.

### B1 prefix diagnosis after RTX interruption

The host reboot interrupted `literal` before any trace bytes were saved.
The completed `five` trace retained its digest. CPU replay using
`nano_compare_device.fields` and `nano_logits.describe` found the first
observed difference at position 0, layer 0, in three of 3072 input
elements. The first was column 613 (Track A −1.2890625, B1 −1.28125).
The first expert membership change at that position was at layer 14.
These observations do not isolate the causal contribution of one element.

| Forced position (zero-based) | Changed expert sets vs A | First changed layer | A → mixed KL | B1 → mixed KL |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5 | 14 | 0.000243 | 0.000542 |
| 1 | 25 | 7 | 1.173575 | 0.449960 |
| 2 | 19 | 12 | 0.040692 | 0.026331 |
| 3 | 27 | 7 | 0.298695 | 0.338942 |
| 4 | 25 | 12 | 0.263931 | 0.170523 |

At position 0 the mixed reference favored 1468 over 1035 by 0.071530.
Track A favored 1468 by 0.059154 and B1 favored 1035 by 0.006144.
At position 1 B1 favored 2142 over 1010 by 0.993804. The second
prefix conflict therefore cannot be dismissed as another close top-two
decision. The first two raw prefixes already conflict with the fixed
request controls. No executor failure was observed directly.

Both task consumers compiled at 68c7e91 on Linux SM120a. At this point
the remaining checks were pending. The subsequent connected run below
uses the scoped lifecycle fixture.

### B1 first-row rounding and lifecycle controls

CPU replay verified all 60861 tensor locations on pinned revision
`001e8a39c5a0559a4da5683056bcc5547f0a2a18`. For token 1, use
`nano_connected.reader`, tile the embedding into three streams and
apply `mix` with the layer 0 attention reader logits. On this fixed
mixed row, serial `norm` and an independent NumPy reconstruction of
the B1 thread, warp and block sums reproduced every captured element
of their respective first inputs. For B1 each of 256 threads sums
three four-element groups spaced 1024 columns apart in FP32. Reduce
within warps at strides 16 through 1, then combine the eight partials
at strides 4, 2 and 1.

For the reference, use FP64 `math.fsum` of the mixed squares, divide
by 3072 and add the FP32 epsilon promoted to FP64. Divide the product
of mixed input and attention gain by the square root, then round
directly to nearest-even BF16 at the local spacing. Track A missed
three values and B1 missed zero.

| Column | FP64 | Track A | B1 and nearest BF16 |
| ---: | ---: | ---: | ---: |
| 613 | −1.2851548292962969 | −1.2890625 | −1.28125 |
| 1533 | −0.1606443536620371 | −0.1611328125 | −0.16015625 |
| 2179 | −0.6425774146481484 | −0.64453125 | −0.640625 |

This isolates the accuracy of the first normalization. Attributing the
final prediction flip to those three differences would require a
controlled substitution through the remaining decoder.

The completed five-position lane agreed across full-row and graph
picks, including reset and retry. Signed f3d1e29 pins 1035, 2142 and
1050 at lengths 1, 2 and 5 for B1 request and chat tests. Track A
keeps 1468, 1010 and 1682. These are lifecycle controls only. Task
scoring and independent model acceptance remain unchanged.

On Linux CUDA 13.5 SM120a, f3d1e29 built both task consumers and
executors plus B1 lane, chat and benchmark. Recompiling the Track A
chat and executor translation units with identical flags before and
after the fixture change produced byte-identical host objects. The
separately built complete chat binaries differed, including generated
CUDA internal symbol names. The frozen control remains d54cbf3.

### B1 connected qualification on RTX PRO 6000 Blackwell Max-Q

Signed f3d1e29, driver 620.70.10, CUDA 13.5 SM120a, single reserved device, ordinary
greedy decoding without speculation. Repeated `five` after reboot
matched all 184004640 bytes. The three teacher-forced runs passed
full-row versus graph greedy selection at 36/36 positions, cancellation,
reset, retry, fault rejection and prefill/decode checks. The B1 executor
passed callback stop, cancellation, repeat and release retry.

Use `test/nano_logits.py` on the same 5 + 5 + 26 forced positions,
weight each position once and compute KL from the left distribution
to the right in nats. The frozen vector control is d54cbf3.

| Comparison | Greedy / 36 | Top ten / 360 | Mean KL | Maximum KL |
| --- | ---: | ---: | ---: | ---: |
| B1 → Track A | 30 | 323 | 0.063588 | 1.098138 |
| B1 → ordered | 30 | 327 | 0.047896 | 0.529315 |
| B1 → mixed | 30 | 323 | 0.054822 | 0.690494 |
| Track A → mixed | 29 | 323 | 0.082169 | 1.173575 |
| Ordered → mixed | 31 | 321 | 0.057660 | 0.564043 |

B1 versus mixed matched 2/5, 5/5 and 23/26 respectively. Its mean
KL on `literal` rose from Track A's 0.004463 to 0.007379 despite
identical greedy picks. Ordered retained the best mixed greedy
agreement and lowest maximum KL. Independent acceptance remains open.

Private B1 trace digests (SHA-256):

* five `4e787649d6d8351449743b7f8afdd4a5aa705c68d32e85eaf0191b3b8cc47924`
* literal `45e89d5d056740840b827321ce2da725112fc65df8a4a68ea07b2f9691a56ea4`
* turns `6095f73150ab7bfbce73a3bec3b57ba016025dd459d100d386695d74fa1b40e4`

#### Paired synthetic requests

Ran `test/nano_tasks.py --run` twice on the fixed 504 requests.
Fresh Track A reproduced the earlier vector records byte for byte.
Compared both with the archived ordered records via `--compare`.
All misses were multilingual. The other six families scored 72/72
each on all profiles.

| Profile | Exact | Incomplete | Multilingual misses |
| --- | ---: | ---: | --- |
| Track A | 499 | 3 | 00, 04, 28, 41, 64 |
| B1 | 499 | 4 | 00, 17, 28, 52, 64 |
| Ordered | 500 | 2 | 00, 45, 57, 63 |

Track A and B1 both passed 497. B1 recovered 04 and 41 but returned
incomplete responses on 17 and 52 where Track A passed. B1 and ordered
both passed 496. The tied total with Track A does not establish
request-level equivalence or general quality. No scoring rules changed.

* Track A records `ecbbb5a48a04cae18f4f33cf3dbc48746f3c3570916f72cc2dce2a862939d16a`
* B1 records `1f482b7dc5236a49b4de4ba25213dd4c831c365fddc417d8e1d0e76ed5209833`
* Ordered records `f633fbd420513ad601c22bb5ebd644e99ba9fae66ff4e1ec77b7db38de49e8b5`

#### Ordinary field timing and graph attribution

The same 35-token field prompt produced the same 31 output IDs
through EOS in both profiles (SHA-256
`9c17094e53fd3f0bca419b8b3d562c16dbc39eb2abe9c48dabc9330104adde6c`).
Unprofiled medians exclude the first of seven requests per process.
The Track A executable was the frozen d54cbf3 benchmark. Both profiles
planned 55639130756 device bytes for this workload.

| Run | Load s | Prepare s | TTFT ms | Total ms | Decode tok/s | Warm SD tok/s | Inter-token p50 / p95 / p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Track A before | 154.72 | 3.08 | 193.47 | 381.71 | 159.382 | 0.074 | 6.273 / 6.296 / 6.311 |
| B1 | 151.88 | 3.05 | 186.75 | 367.21 | 166.225 | 0.035 | 6.015 / 6.030 / 6.041 |
| Track A after | 151.76 | 3.10 | 193.52 | 381.87 | 159.287 | 0.089 | 6.282 / 6.303 / 6.311 |

The existing timing gate passed against both controls (+4.29% and
+4.36%). The separate `tree-status-pick` run matched the frozen traffic
contract. Each of 30 decode steps used one four-byte D2H copy and
one host synchronization, with zero H2D and D2D. Through first token
the respective totals were 140 bytes, 35 copies and 35 syncs.

`test/nano_timeline.py --graph --fixed` checked 210 launches across
both parity stream pairs and 5880 logical fork/join windows. No graph
parameter updates. The 180 warm steps averaged 6.078 ms, median
6.069 ms. The archived Track A profile averaged 6.315 ms. This separate
profile comparison is descriptive and includes tracing overhead.

| Mean per token, µs | Frozen A | B1 |
| --- | ---: | ---: |
| Main only | 4179.20 | 3949.85 |
| Route only | 166.96 | 53.29 |
| Both streams | 1840.52 | 1947.21 |
| Inter-launch idle | 22.68 | 26.92 |
| Intra-graph idle | 105.61 | 100.88 |

Exposed time across the four normalization kernels fell from 327.19
to 226.28 µs. The schedule also shifted. For example, the QKV triplet
ran mostly concurrently in B1. Concurrent times below count each
participating operation, so adding them double-counts overlap.

| Operation (grid where relevant) | A alone µs | A concurrent µs | B1 alone µs | B1 concurrent µs |
| --- | ---: | ---: | ---: | ---: |
| `main/ifn_band_gemv/4632` | 1545.49 | 291.17 | 1545.58 | 291.2 |
| `main/ifn_band_gemv/2048` | 817.28 | 0.0 | 819.41 | 0.0 |
| `main/ifn_mxfp8_write/384` | 530.44 | 0.0 | 532.75 | 0.0 |
| `main/ifn_head_softmax` | 181.31 | 0.0 | 186.79 | 0.0 |
| `main/ifn_gdp_update` | 171.49 | 329.29 | 174.22 | 333.99 |
| `main/ifn_mix_rms_pair` | 163.23 | 0.0 | 121.82 | 0.0 |
| `main/ifn_mxfp8_project_rows/1536` | 111.14 | 0.0 | 111.35 | 0.0 |
| `main/ifn_mix_rms` | 142.36 | 174.95 | 98.53 | 190.76 |
| `main/ifn_mxfp8_project_rows/512` | 125.5 | 202.56 | 96.56 | 227.12 |
| `main/ifn_band_gemv/768` | 79.75 | 241.27 | 80.06 | 244.3 |
| `main/ifn_dynamic_fp8` | 75.03 | 86.89 | 60.1 | 129.92 |
| `main/ifn_select_fixed` | 35.51 | 0.0 | 37.42 | 0.0 |
| `main/ifn_gdp_convolve` | 23.69 | 46.37 | 24.03 | 47.16 |
| `main/ifn_index_fixed` | 14.67 | 0.0 | 14.86 | 0.0 |
| `route/ifn_mx4_vector_rows/48` | 101.92 | 293.64 | 13.91 | 389.16 |
| `main/ifn_sparse_groups` | 18.45 | 0.0 | 13.53 | 16.53 |
| `route/ifn_spark_bf16_gemv/768` | 35.72 | 117.91 | 10.23 | 110.72 |
| `route/ifn_mx4_vector_rows/64` | 4.8 | 455.99 | 9.88 | 458.78 |
| `route/ifn_parallel_topk` | 8.68 | 247.98 | 9.02 | 242.7 |
| `main/ifn_sparse_status` | 8.67 | 0.0 | 8.93 | 0.0 |
| `main/ifn_normalize_row` | 10.75 | 290.41 | 4.86 | 147.32 |
| `main/ifn_mxfp8_triplet/576` | 95.34 | 0.0 | 4.45 | 101.62 |
| `route/ifn_capped_square` | 2.9 | 32.12 | 4.07 | 29.88 |
| `main/fill` | 3.38 | 0.0 | 3.44 | 0.0 |
| `main/ifn_argmax_parts` | 2.85 | 0.0 | 2.99 | 0.0 |
| `route/ifn_ordered_weighted_sum` | 2.08 | 96.7 | 2.68 | 112.84 |
| `route/ifn_spark_bf16_gemv/192` | 0.0 | 148.26 | 2.44 | 153.0 |
| `main/ifn_spark_bf16_gemv/128` | 1.45 | 97.58 | 2.14 | 45.51 |
| `main/ifn_mxfp8_project_rows/64` | 16.06 | 48.11 | 1.95 | 105.52 |
| `main/ifn_argmax_finish` | 1.47 | 0.0 | 1.56 | 0.0 |
| `main/ifn_table_broadcast` | 1.11 | 0.0 | 1.17 | 0.0 |
| `route/ifn_rms_row` | 10.85 | 157.33 | 1.07 | 150.52 |
| `main/ifn_step_inputs` | 0.53 | 0.0 | 0.54 | 0.0 |
| `main/ifn_spark_bf16_gemv/4` | 1.87 | 31.94 | 0.41 | 66.29 |
| `main/d2h/4` | 0.4 | 0.0 | 0.4 | 0.0 |
| `route/ifn_spark_bf16_gemv/128` | 0.0 | 290.59 | 0.0 | 299.6 |

#### Retrieval and disposition

`test/nano_quality.py --recall-run` verified both prompt digests and
exact typed answers through EOS at 4096 and 8064 input tokens. B1
generated 18 tokens for each. Frozen A generated 17 and 18 respectively.
After the final run the two devices returned to 2 and 26 MiB used,
without compute processes, and all three reservation locks released.

Keep B1 as an opt-in experimental profile. The speed and lifecycle
checks passed on this card, with two newly incomplete requests and
two recovered answers relative to A. Neither the aggregate task score
nor the identical field digest qualifies B1 for production. Track A
remains frozen. No B2 or B3 changes are included.

### B3a isolated attention gate

Start from B1 at ab4ebd9. At fixed schedule the exposed 186.79 µs
per token for eight attention calls bounds the gain from removing
that kernel alone. Keep the existing ranked IDs, FP32 scratch,
ordered exponential, FP32 division and surrounding rounding. Test
the warp dot, block max and denominator and eight partial value sums
together, separate from any index bypass or selection changes.

Use `.build/nano-sparse-tree` with the UUID guard. Compare one zero
case and ten deterministic causal windows against independent FP64
softmax with normalized probability weights. At each length require
output mean and maximum absolute errors no higher than B1 and retain
the 5e-5 absolute bound. Require identical dynamic and fixed-control
outputs and invalid flags on nonfinite query and value inputs. At
35, 66, 4096 and 8064 visible positions require lower CUDA event
medians than both adjacent B1 controls (32 warmup calls, nine samples
of 32 calls). No indexer or full-model speed claim follows from this
operator test. Stop before connection on any failed gate.

#### B3a isolated result

Signed 207a005 passed on SM120a RTX PRO 6000 Blackwell Max-Q with
CUDA 13.5. Times in µs per 16-head call exclude selection. The last
two columns compare maximum absolute output error against FP64.

| Visible | B1 before | Tree | B1 after | B1 max | Tree max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 35 | 13.136 | 7.694 | 13.078 | 9.748e-8 | 4.857e-8 |
| 66 | 16.529 | 11.830 | 16.532 | 8.469e-8 | 3.811e-8 |
| 4096 | 342.161 | 303.282 | 342.098 | 1.468e-7 | 1.666e-8 |
| 8064 | 344.052 | 303.314 | 344.148 | 1.269e-7 | 2.128e-8 |

Mean and maximum error improved at all ten nonzero fixtures. Zero,
fault and fixed versus dynamic controls passed. Connect only this
change as `nano-device-tree-attention-trial-v1` on B1. Keep ordered
index scoring and ranked selection for both replay and eager execution.
Use the same 36-position, paired panel, retrieval, lifecycle, graph
and bracketed timing gates. Independent model acceptance remains open.

#### B3a connected stop

Signed c3362cd, CUDA 13.5 on RTX PRO 6000 Blackwell Max-Q. All 36
graph decisions matched the B3a full-row greedy picks. Lane checks
passed for prefill versus decode, context limit, cancellation, reset,
fault rejection and retry. Compare distributions left to right with
`test/nano_logits.py`, equally weighting positions.

| Comparison | Greedy / 36 | Top ten / 360 | Mean KL | Maximum KL |
| --- | ---: | ---: | ---: | ---: |
| B3a → B1 | 35 | 340 | 0.004276 | 0.022464 |
| B3a → Track A | 30 | 323 | 0.061554 | 1.019434 |
| B3a → ordered | 30 | 325 | 0.048745 | 0.502446 |
| B3a → mixed | 29 | 320 | 0.053908 | 0.690494 |
| B1 → mixed | 30 | 323 | 0.054822 | 0.690494 |

B3a lost one greedy match and three top-ten slots against mixed.
The only changed greedy decision versus B1 was `five[4]`. B1 chose
1050 over 1096 by 0.008259. B3a chose 1096 over 1050 by 0.030786.

On `five[1]`, the first changed BF16 attention output (layer 5,
channel 1250) did not change the projected update. The first changed
update was at layer 30, with identical ranked IDs, query and selected
keys and values. Channel 839 rounded to -0.006103515625 in B1 and
-0.006134033203125 in B3a. FP64 softmax gave -0.006118779445598,
favoring B3a locally. The projection differed in 39 components, the
residual in six, and the first changed expert list followed at layer 34.
This sequence does not establish a unique cause of the fifth pick.

Across the three captures, restrict comparison to heads grouped by
layer and position with identical query, selected IDs, keys and values
for all heads. Compute FP64 normalized probabilities and weighted values
from those captured inputs, then round directly to the nearest BF16
spacing with ties to even. Of 585728 channels, 64 differed between
profiles. B1 missed 52 reference rounds and B3a missed 48. This
conditional arithmetic check cannot override the model-level regression.

Retain B1. Stop before B3a executor, panel, retrieval, model speed,
traffic and timeline measurements. Leave B1 prefix expectations
unchanged. No bypass or radix selection enabled.

Private B3a trace digests (SHA-256):

* five `b6f1ff88decc59d539479114857f9e70961efd6befdc2b822b730a025a7d76f2`
* literal `25f47104fd8b460f4cca6a7c94a1eb952140258fbacbade3b0025fdc71d13d65`
* turns `84cef6fbd02b26cfb2fcb518124fa5c513adfa83fe44d72eb5993751fa903f37`

#### Track B experimental continuation criteria after B3a

The initial stop above remains part of the record. The following
criteria were chosen after inspecting the 36-position results, before
the B3a task and timing runs. They guide experimental retention only.
They provide no statistical guarantee or change to independent
production acceptance.

* Require no worse isolated FP64 mean or maximum error versus the
  control and no more aggregate BF16 rounding misses on matched
  inputs. Keep fault tests and individual absolute bounds.
* On the same 36 mixed-reference positions require mean forward KL
  at most 0.058 nats and maximum no higher than B1 (0.6904941568371222).
  Require at least 29 greedy matches, with 29–31 the observed control
  range. Report top-ten overlap and every lost decision. Keep all ties.
* Use the unchanged 504-request panel and byte scoring. Require
  at least 499 and no family below B1 (67 multilingual, 72 in each
  other family). Require both exact typed retrieval runs through EOS.
* Keep all lifecycle, fault, traffic, graph and matched speed gates.
  A faster isolated operator alone cannot qualify a decoder.

B3a passes the arithmetic and distribution screens above. B2 remains
outside both KL limits. Pin 1096 only in the B3a lifecycle fixture
from the full-logit and graph agreement at c3362cd. Its mismatch
against mixed still counts. Repeat the five-position trace and
require a byte match before running the new prefix consumer.

#### B3a retained experimental result

On the same RTX PRO 6000 Blackwell Max-Q, driver 620.70.10, NVCC
13.5 SM120a, signed c2cd4e0 reproduced the c3362cd five-position
trace byte for byte. The only test fixture delta was the B3a prefix.
Executor cancellation, callback stop, repeat and release retry passed.

Use the frozen panel manifest and compare records with f3d1e29.
B3a scored 501/504 with 69/72 multilingual and 72/72 on every other
family. B1 scored 499, ordered 500. Both B1 and B3a missed multilingual
00 and 28. B3a recovered 17, 52 and 64 and newly missed 24. Cases
24 and 28 were incomplete. Records SHA-256
`31c4a9b8b6e3026422383d96bcc1ae3a547388167b98ad7dfe423b10a526fb98`.
Both 4096 and 8064 typed retrieval prompts passed exactly through EOS,
18 generated tokens each.

Ordinary non-speculative field request, 35 input tokens and 31 outputs,
one cold request followed by six warm samples per process. Report
unprofiled warm medians.

| Build | Decode tok/s | TTFT ms | Total ms |
| --- | ---: | ---: | ---: |
| B1 before | 166.208 | 186.745 | 367.254 |
| B3a | 168.510 | 183.606 | 361.697 |
| B1 after | 166.133 | 186.854 | 367.452 |

All output digests matched. B3a inter-token p50/p95/p99 were
5.934/5.964/5.968 ms. Device allocation stayed at 55,639,130,756 bytes.
The attention-status-pick traffic check measured zero D2D, zero H2D,
one four-byte D2H and one sync per decode. The node-level graph check
verified 210 launches, 28 route windows per launch, two alternating
stream pairs and zero parameter updates.

For the 180 warm steps, profiled mean 6008.56 µs consisted of 3876.09
main alone, 1952.80 overlapping, 54.92 routing alone, 23.48 between
launches and 101.27 idle within graphs. Exposed attention dropped from
186.79 in the archived B1 profile to 103.66 µs. Bracketed unprofiled
latency improved by 83.55 µs. This qualifies the opt-in experiment
under the revised criteria only. The fifth-token disagreement and
independent model acceptance remain open.

### Exact route experiments on B1

B1 exposed only 53.29 µs of routing alone per token. Its weighted sum
and routed RMS accounted for 267.11 µs including overlap. The B2
diagnostic exposed 131.18 µs for those two kernels. Measure each
operator on its own first. Require exact agreement with B1, including
observer-visible intermediates and failure handling, and lower median
CUDA event time than both adjacent B1 controls. Warm up 256 calls,
then measure nine batches of 256. Connected timings and matched traces
are separate gates. Shorter kernel times cannot establish a decoder win.

R1 combines ten weighted rows and RMS on one 128-thread block. Round
each expert value, multiply and accumulate separately in expert order,
then round the sum before using B1's 768-wide tree. Preserve rows and
sum for observers. Probe both observer modes on zero, nonfinite,
overflow and 64 deterministic finite cases in nano-route-ops.

R2 independently selects ten experts per contiguous warp and merges
the sixteen lists in warp zero. Equal FP32 ranks retain the earlier
expert. The retained MIT kernel remains the control. Require identical
IDs, ordered weights, scores, ranks and invalid status on finite inputs
and matching rejection on nonfinite inputs and zero total. Include
ties between warps, all winners in one warp and negative ranks.

R3 rotates all 28 gate/down/up triples from the pinned checkpoint.
Count raw exceptions per matrix. Require rejection one word short,
verified packing at exact capacity, and bitwise agreement on four
inputs for each projection. Time 16 rotations per sample with nine
samples after warmup. Compare gate (1), down (2), up (4) and all (7)
against adjacent raw controls (0). Keep other roles in the rotation.
The fixture reserves worst-case space on both sides. Logical payload
savings including index entries for 5441, 8861 and 4933 exceptions
are 20635520, 30863744 and 31366528 bytes per step respectively.

#### Routing isolation on RTX

Signed 2478470, SM120a, CUDA 13.5, RTX PRO 6000 Blackwell Max-Q.
Both R1 observer modes matched across 68 cases. R2 matched across
72 cases. CUDA event medians in microseconds follow.

| Trial | Before | Trial | After |
| --- | ---: | ---: | ---: |
| R1 weighted sum and normalization | 5.6810 | 3.5174 | 5.6816 |
| R2 stable top ten | 7.2055 | 4.6013 | 7.2049 |
| R3 gate | 397.010 | 462.474 | 397.008 |
| R3 down | 397.008 | 452.562 | 396.964 |
| R3 up | 396.964 | 388.064 | 396.964 |
| R3 all | 396.964 | 501.474 | 396.964 |

All 84 matrices matched on four inputs and rejected short capacity.
Reject gate, down and combined packing. Up alone saves 8.90 µs per
rotation in isolation. Leave it unconnected pending a separate storage
trial. R1 and cumulative R1 + R2 in 087b9ff preserve the observer
writes and use the B1 numerical profile. Select their graph schedules
explicitly with --route r1 or --route r2 in nano_timeline.py. Require
the same 28 complete dependency windows and exact B1 trace bytes.

#### Connected exact routing on B1

Signed 087b9ff with the 9e82e2b schedule checker. Same pinned model,
SM120a host, CUDA 13.5 and 35-token field prompt as B1. Ordinary greedy
graph decode through EOS, one cold and six warm samples per process.
The shared middle control brackets both runs. R2 here includes R1.

| Run | Warm median tokens/s | TTFT ms |
| --- | ---: | ---: |
| B1 before | 166.197 | 186.81 |
| R1 | 165.684 | 185.94 |
| B1 middle | 166.145 | 186.84 |
| R1 + R2 | 169.405 | 182.95 |
| B1 after | 166.235 | 186.86 |

Reject R1 alone. Its isolated win coincided with less overlap in the
decoder. Retain the combined trial only as an experimental B1 variant.
It saved about 114 µs/token relative to the surrounding controls.
The field digest and device bytes matched. All 36 teacher-forced rows
matched the archived B1 bytes for five, literal and turns. Graph choices
agreed with full logits. Partial cancellation, invalid route and greedy
status, reset, retry, repeated execution, callback stop and release
retry passed. Both typed retrieval cases (4096 and 8064) returned
18 exact tokens through EOS. The 504-panel score was not remeasured.

Nsight graph node accounting in µs/token over 180 warm steps follows.
The B1 profile is archived, separate from the fresh timing brackets.

| Build | Mean | Main alone | Both | Route alone | Between launches | Within graph idle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 6078.15 | 3949.85 | 1947.21 | 53.29 | 26.92 | 100.88 |
| R1 | 6097.24 | 4011.09 | 1866.43 | 94.21 | 24.83 | 100.69 |
| R1 + R2 | 5977.55 | 3967.32 | 1834.35 | 50.09 | 26.34 | 99.45 |

Top ten took 143.89 µs in the combined profile versus 251.72 µs on
B1, counting concurrent work. Only 8.83 and 9.02 µs respectively ran
alone. The timing difference cannot be attributed to that one kernel.
Both trials passed 210 launches with 28 dependency windows per launch,
alternating stream pairs and zero graph parameter updates. The combined
traffic gate confirmed no D2D or H2D, one four-byte D2H and one host
sync per decode token. This does not establish independent numerical
acceptance, B3a composition, production readiness or a B2 speedup.

### Combined B3a attention and exact routing

Signed fa72103 combines B3a with R1 and R2. The opt-in
`NANO_COMBINED_TRIAL` targets use B3a's numerical profile and the
`--route r2` fixed graph schedule. The B1 routing trial and B3a
remain independently selectable. B2 and radix are excluded.
Independent numerical acceptance remains open. Production packages
and serving defaults are unchanged.

Run on the pinned Nano preview on rtx-85b4, one RTX PRO 6000
Blackwell Max-Q, NVCC 13.5 SM120a, ordinary greedy graph execution.
Use the same 35-token field request through EOS, 31 outputs,
one cold request and six warm samples per process. Report unprofiled
warm medians in run order.

| Build | Decode tok/s | TTFT ms | Total ms |
| --- | ---: | ---: | ---: |
| B3a before | 168.296 | 183.79 | 362.06 |
| R1 + R2 before | 169.383 | 182.97 | 360.11 |
| Combined | 171.603 | 179.49 | 354.29 |
| R1 + R2 after | 169.371 | 182.98 | 360.13 |
| B3a after | 168.327 | 183.75 | 361.98 |

The combined inter-token p50/p95/p99 were 5.830/5.854/5.862 ms.
The field output digest matched all controls. Device usage remained
55,639,130,756 bytes. Decode used zero H2D and D2D, one four-byte
D2H and one sync per token. The Nsight node trace validated 210 graph
launches with two stream pairs, 28 route windows per launch and no
parameter updates. The mean over 180 warm steps was 5907.88 µs,
including 3892.80 main alone, 1837.17 overlapping, 51.54 route alone,
26.36 between launches and 100.01 idle within graphs. Exposed
attention was 103.46 µs versus 184.92 in the archived routing profile.

All 36 logits rows matched the c3362cd B3a records byte for byte.
Graph winners matched full logits. The prior B3a comparison to mixed
therefore applies to these positions (29/36 greedy, 320/360 top ten,
0.053908 mean and 0.690494 maximum KL). The fifth-token disagreement
remains. All 504 task records matched B3a, including the same three
multilingual misses and two incomplete answers. Score 501/504.
Both typed retrieval cases (4096 and 8064) passed through EOS with
18 tokens each. Cancellation, invalid route and greedy status,
reset, repeat, callback stop and release retry passed.
