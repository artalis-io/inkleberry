# AR, fixed and adaptive serving measurements

`tools/benchmark_serving.py` owns a fresh authenticated loopback server and reuses
the existing idle-GPU guard, process supervisor, source attestation and telemetry.
It never benchmarks an existing endpoint or stops another service itself.

The existing native benchmark has an opt-in `MODEL --serving ar|fixed|adaptive`
mode. Its original invocation/configuration and goldens remain unchanged. Serving
mode uses 65,536-token FP8 KV capacity, graphs, greedy temperature zero, top-p 0.95,
seed zero and 1,024 output-token budgets. Fixed uses four drafts; adaptive uses
seven drafts, lookup and threshold 0.8. AR loads no MTP weights. Each case has one
warmup and five measured repetitions on one loaded model, with request cache reuse
disabled, matching the HTTP policy.

Export the seven existing frozen synthetic prompts with:

```sh
mkdir /external/new-workloads
.build/native-benchmark --export-serving-workloads /external/new-workloads
```

This never overwrites existing files. The prompts cover arithmetic, explanation,
prose, C generation, Python editing, JSON extraction and long retrieval. HTTP also
executes a two-turn function-call/result exchange with an independently checked
function name, arguments, correlation and exact returned value.

Run the native companion through `tools/run_cuda_smoke.py`, using an explicitly
reserved idle GPU and the existing process-tree supervisor. Save its JSONL output.
Then supply the same profile to the HTTP runner:

```sh
python3 tools/benchmark_serving.py \
  --server /external/inkleberry-serve --provider /external/libinkleberry_backend.so.1 \
  --counter /external/context-tokens --model /external/inkling-2-mini \
  --profile fixed --workloads /external/new-workloads \
  --native-report /external/fixed-native.jsonl \
  --gpu '<reserved GPU UUID>' --source-revision '<exact revision>' \
  --output /external/new-fixed-http
```

Supply the independently verified tokenizer, base-weight and (for speculation) MTP
SHA256 environment values as documented in serving-transport.md. Repeat with AR
and adaptive, fresh output directories and their corresponding native reports.
No sampling, tuning, kernel or golden changes are needed.

Client TTFT is time to the first nonempty content/reasoning/tool delta. Elapsed
includes full SSE consumption. Do not divide protocol chunk counts by time and
call that native token throughput: a delta can contain several tokens. Native
post-first-token throughput uses native generated tokens minus the first token
and elapsed minus first-token time; single-token answers have no such rate.
It includes callbacks/verification overhead, not isolated kernel time.

Acceptance comes from the existing engine counters in the separate native
companion, not inferred from HTTP output counts. Report accepted candidates /
verified draft candidates and accepted candidates / verification steps. Adaptive
counts include prompt lookup; they are not a pure MTP acceptance statistic.
Verification can accept a batch extending beyond EOS/output limits, so accepted
candidates are not necessarily delivered output tokens. Tool HTTP acceptance is
not available from this companion. No ABI or serving telemetry is changed.

Raw outputs, warmups, input/config hashes, finish reasons and measurements remain
in external receipts. Never recommend faster truncated/incorrect generations.
Arithmetic, extraction, retrieval and tool answers have exact checks; Python edits
have syntax/default checks. Prose/explanation/C semantics still require inspecting
the retained outputs. Comparisons must retain output lengths and these quality
qualifications rather than hide them behind a single tokens/s number.
