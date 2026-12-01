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

Build with the existing Make targets (`CUDA_ARCH=121a` on GB10):

```sh
make -j2 CUDA_ARCH=120a .build/native-benchmark serving-native .build/context-tokens
```

Export the seven existing frozen synthetic prompts with:

```sh
mkdir /external/new-workloads
.build/native-benchmark --export-serving-workloads /external/new-workloads
```

This never overwrites existing files. The prompts cover arithmetic, explanation,
prose, C generation, Python editing, JSON extraction and long retrieval. HTTP also
executes a two-turn function-call/result exchange with an independently checked
function name, arguments, correlation and exact returned value.

Run the native companion on an explicitly reserved idle GPU. This uses the existing
supervisor, retains the guard/build output, checks exit status, then validates all
42 rows before publishing the comparison input. Set `MODEL`, `PROFILE` and
`INKLEBERRY_TEST_GPU_UUID` to the external checkpoint, selected profile and reserved
GPU. Use a fresh evidence directory; do not run against an occupied device.

```sh
mkdir /external/new-native-evidence
export MODEL=/external/inkling-2-mini PROFILE=fixed
export INKLEBERRY_TEST_GPU_UUID='<reserved GPU UUID>'
python3 - <<'PY_NATIVE'
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, 'tools')
from process_tree import run
from benchmark_serving import native_grade
root = Path('/external/new-native-evidence')
profile = os.environ['PROFILE']
command = [sys.executable, 'tools/run_cuda_smoke.py', '/usr/local/cuda/lib64',
           '.build/native-benchmark', os.environ['MODEL'], '--serving', profile]
with (root/'native.log').open('x') as out:
    result = run(command, stdout=out, stderr=subprocess.STDOUT,
                 env=dict(os.environ, INKLEBERRY_TEST_TIMEOUT_SECONDS='1800',
                          INKLEBERRY_TEST_LONG_RUN='1'), timeout=1830)
if result.returncode:
    raise SystemExit(result.returncode)
rows = [json.loads(line) for line in (root/'native.log').read_text().splitlines()
        if line.startswith('{')]
native_grade(rows, profile)
with (root/'native.jsonl').open('x') as out:
    for row in rows:
        out.write(json.dumps(row)+'\n')
PY_NATIVE
```

The companion report is an operator-supplied measurement input: keep its command,
model identity and build receipts with it. Do not mix reports from other weights,
sampling settings or devices. The executed campaign's configuration/identity
receipts are recorded alongside its results. Supply the same profile/model to the
HTTP runner (update the example's report path for your evidence directory):

```sh
python3 tools/benchmark_serving.py \
  --server /external/inkleberry-serve --provider /external/libinkleberry_backend.so.1 \
  --counter /external/context-tokens --model "$MODEL" \
  --profile "$PROFILE" --workloads /external/new-workloads \
  --native-report /external/new-native-evidence/native.jsonl \
  --gpu "$INKLEBERRY_TEST_GPU_UUID" --source-revision '<exact revision>' \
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
It includes callbacks/verification overhead, not isolated kernel time. Speculative
batches emit bursts: excluding time through the first token can favor short
completions. Use HTTP end-to-end time as the primary serving comparison, and do
not extrapolate short post-first-token rates to sustained long completions.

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

The runner's `analysis` section pairs all 42 native/HTTP usages, rejects missing or
duplicate repetitions, and reports native timing/rate distributions, weighted
candidate acceptance, lookup counts and deterministic-token observations. It also
retains the limited automated quality flags and exits nonzero if any fail. Passing
these checks still requires reviewing prose/explanation and C semantics.
`sample_cv` is sample standard deviation divided by the mean. Retained older
receipts can be regraded with the pure `analyze(native_rows, http_requests, profile)`
helper without rerunning inference; record the measurement and analysis revisions
separately when doing so.

Executed results: [RTX and GB10 profile comparison, 1 December 2026](validation/serving-profiles-2026-12-01.md).
