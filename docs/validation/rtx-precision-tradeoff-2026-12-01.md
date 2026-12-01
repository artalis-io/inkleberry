# RTX precision versus held-out quality — 2026-12-01

**Keep NVFP4 as the default.** All profiles passed all nine functional cases
(JSON, retrieval and compiled C). FP8 added no task passes and cost decode speed
and memory. BF16-dense passed one additional prose word-count case, but still
failed the short prose length requirement. This small suite does not establish a
general quality ranking or remove the earlier known precision-sensitive failures.

No production runtime, CUDA kernel, default or golden was changed.

## Primary result: identical 8K retrieval outputs

These are five measured fresh-cache AR requests after one warm-up, with the same
8,194 input tokens and **361 identical output token IDs**, including EOS.
Global KV is FP8, graphs on, MTP off, session capacity 65,536. Latency starts at
already-tokenized generation entry, not HTTP receipt. Memory is the sampled peak
over the full profile; it equals its observed steady device allocation here.

| Existing weight profile | Automatic task gates | Prefill tok/s | Decode tok/s | TTFT ms | Generation ms | Device GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 10/12 | 10,231.5 | **218.5** | 801.2 | 2,448.6 | **16.78** |
| FP8 dense / mixed experts | 10/12 | 9,795.4 | 176.1 | 836.8 | 2,880.6 | 19.06 |
| BF16 dense (`exact`) / mixed experts | 11/12 | 9,723.7 | 141.3 | 843.0 | 3,391.3 | 20.09 |

FP8 decode throughput is 19.4% lower than NVFP4; exact is 35.3% lower. Device
memory increases by 2.28 and 3.31 GiB respectively. These profiles are not pure
dense-precision ablations: NVFP4 also changes the final four expert layers. FP8
and exact share the same expert policy. Exact is not an all-BF16 model.

| Profile | Decode min / median / max tok/s | Sample CV | ITL p50 / p95 / p99 ms |
| --- | --- | ---: | --- |
| NVFP4 | 217.480 / 218.482 / 218.526 | 0.2040% | 4.577 / 4.631 / 4.652 |
| FP8 | 176.139 / 176.142 / 176.149 | 0.0026% | 5.677 / 5.686 / 5.690 |
| exact | 141.268 / 141.272 / 141.279 | 0.0033% | 7.078 / 7.088 / 7.092 |

Each ITL distribution contains 1,800 intervals from five measured responses.
Complete min/median/max/CV for phase throughput and latency, plus per-case token
lengths and hashes, are in the [JSON receipt](rtx-precision-tradeoff-2026-12-01.json).
Do not compare these AR rates with earlier speculative or different-context rates
as though they were the same workload.

## Thermal/order follow-up

The main run used NVFP4 → FP8 → exact. Sampled temperatures reached approximately
86–88°C, with later profiles warmer. A bounded reverse-order check therefore
replayed only the same 8K retrieval case: one warm-up plus five measurements per
profile, exact → FP8 → NVFP4, starting each profile at no more than 55°C. It added
18 generations and recorded clocks and thermal flags without changing settings.
The measurement client adds only a case selector; runtime/kernel/header source
hashes match the main run. All output token hashes match the primary result.

| Profile | Reverse/cool decode min / median / max tok/s | Reverse/cool prefill median tok/s | Observed measured temperature °C |
| --- | --- | ---: | --- |
| exact | 141.056 / 141.100 / 141.142 | 10,206.9 | 48.31–57.87 |
| FP8 | 176.094 / 176.117 / 176.195 | 10,211.5 | 56.18–63.14 |
| NVFP4 | 218.642 / 218.803 / 218.846 | 10,377.1 | 60.07–66.32 |

Decode medians changed by less than 0.15%; the decode ranking survived reversed
order and cooler operation. Every sampled software/hardware thermal-slowdown flag
was inactive. Memory clock was 13,365 MHz; sampled SM clocks varied roughly
2,017–2,295 MHz. These are sampled observations, not proof that no brief event
occurred. The prefill gap narrowed in the cooler check, so do **not** claim a large
or universal prefill improvement from the primary table.

## Task outcomes

| Task family | Contexts | NVFP4 | FP8 | exact |
| --- | --- | ---: | ---: | ---: |
| 24-record typed JSON | short, 8K, 32K | 3/3 | 3/3 | 3/3 |
| Twelve distributed exact identifiers | short, 8K, 32K | 3/3 | 3/3 | 3/3 |
| Four C11 functions, strict signatures + execution tests | short, 8K, 32K | 3/3 | 3/3 | 3/3 |
| Six paragraphs, 70–100 words each | short, 8K, 32K | 1/3 | 1/3 | 2/3 |

The functional gates include schema/types/values, every requested identifier,
actual compiled execution on empty/duplicate/extreme-integer inputs and array
preservation. JSON and retrieval outputs are token-identical across profiles at
all three contexts; short code is also token-identical. Longer code responses
can differ while passing the same tests. Their raw rates remain available, but
no pure decode speedup is inferred from different answer sequences.

All 36 profile/context/task cells were token-repeatable across warm-up and all
five measured runs. No refusal, unexpected channel, UTF-8 failure, truncated
response or runaway repetition occurred. The only automatic gate failures were
prose paragraph lengths. These are four task families under three contexts,
not 12 independent domains; repeated greedy responses are not independent
accuracy evidence.

Representative first-measured prose was manually reviewed at all nine
profile/context combinations. The scene/topic progression was broadly coherent.
Examples of remaining flaws include NVFP4 short prose's “a apprentice” and FP8
32K prose's “sound of its beam.” Do not equate automatic gate success with flawless
writing. Paragraph counts, content hashes and review notes are retained in JSON.
The short prose case missed 70 words in every paragraph for every profile; exact
fixed the 8K word-bound case, not short-form instruction following generally.

## Provenance and executed validation

- Main measurement source: `5d08c31`; stricter assessment: `35251f2`; reverse-order
  control: `7cc22d8`. Full SHAs, source/binary/input/model hashes and receipts are
  recorded in JSON. Grading changed to enforce exact C signatures and link the
  standard math library, without rerunning or altering the main GPU outputs.
  The initial and stricter assessments produced identical case scores.
- `core-1`, approved RTX PRO 6000 Blackwell Max-Q GPU0, native sm_120a; CUDA
  13.5.37, GCC 13.3.0, driver 620.70.10, existing 300 W power limit. Original
  Inkling checkpoint and tokenizer hashes match prior studies. No Spark accessed.
- Main: 216 naturally terminated generations, including 180 measured requests.
  Follow-up: 18 further generations, including 15 measured requests. All six
  guarded native subprocesses exited zero; every final input/source check passed.
- Full-profile sampled host RSS peaks were 14.59–14.91 GiB during loading, then
  approximately 581–584 MiB median steady RSS. Important memory is not inferred
  from allocator plans; these are sampled process/device observations.
- Both controllers ended with GPU0 at 2 MiB, GPU1 at 26 MiB and no compute
  processes. Services, model files, clocks, power limits and drivers were unchanged.
- Positive code oracle plus four deliberately wrong implementations were checked
  before inference. The stricter assessment additionally rejected a wrong return
  type. Generated C ran only in the pinned, offline, non-root compiler container.
- Host/installed-consumer checks, existing and new CPU regression suites,
  clang-format 18/reference-free checks, ASan/UBSan and modular/amalgamated fuzz
  smoke passed. The added single-case control rejects incomplete primary matrices.
  Final extracted release checks exercise the published package.
- An extra macOS ASan-instrumented installed Python ctypes test failed with
  `interceptors not installed`, including an attempted runtime preload. This is
  outside the standard `make sanitize` gate. Normal installed/ctypes and extracted
  release checks passed; no production workaround was introduced. Both failed
  test logs remain external under `/tmp/ifn-tradeoff-final-asan.log` and
  `/tmp/ifn-tradeoff-ffi-preload.log`.
- The first preparation attempt exceeded the counter's 1 MiB input budget. It
  ran **zero GPU generations**. Bounded calibration fixed it without changing
  task text or grading criteria; the failed directory/logs were preserved.

Raw captures, prompts, sampled telemetry, code/compiler logs, controllers,
source archives/manifests and assessment overlays remain outside Git at
`/data/scratch/ifn-rtx-precision-tradeoff-20261201-r2` on core-1, with reports,
captures and source receipts also retained under the matching local
`/Users/mark/artalis.io/data/` directory. The original failed preparation is kept
at the corresponding path without `-r2`. No model weights or raw generated
responses were committed. See the [method and commands](../precision-tradeoff.md).

## Recommendation

Retain NVFP4 for the current default. Do not select FP8 merely as an assumed
quality/performance compromise: it gave no new task passes here. Exact is a
candidate when particular precision-sensitive output requirements justify its
cost, but this suite is too small to establish that policy generally. Earlier
[precision-sensitive code failures](rtx-precision-controls-2026-12-01.md) remain
part of the evidence; this new suite does not erase them or prove a repair.

Before promoting another profile, qualify the actual serving configuration and
broader held-out tasks. These native tests deliberately omit MTP weights/work;
the provider also exposes MTP-free `fp8-ar`/`exact-ar`, while `fp8-mtp` and
`exact-mtp` load additional weights and have a different memory contract. No HTTP,
GB10/Ampere, vLLM or new HF comparison was executed in the native study.
