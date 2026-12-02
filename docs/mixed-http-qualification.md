# Mixed-workload HTTP qualification

`tools/qualify_mixed_http.py` composes existing native HTTP/tool checks in one
loaded worker (AR by default). It owns a fresh paired authenticated `--serve` installation,
private key, loopback port and process group. It never uses an existing service.
No runtime, scheduling, kernel, sampling or numerical-golden changes are required.

Each seeded cycle contains five episodes, shuffled reproducibly:

1. A real 32K tool prompt runs while a short request queues. An extra request must
   receive the existing per-principal HTTP 429; both ordinary requests must finish.
2. A retained 16K tool-result history runs while another short request queues.
3. An activated 32K request disconnects before reading headers, with a survivor
   queued behind it. The cancelled work must retire and the survivor must succeed.
4. A real content-producing stream disconnects with a short survivor queued.
5. A queued request disconnects without native execution. A replacement queues,
   the active stream disconnects, and the replacement must succeed.

Every episode ends with an ordinary deterministic recovery probe. There are no
ordinary-request retries, forced session resets or substitutions of explicit errors
for successful recovery. The existing public template/tokenizer counter measures
complete request tokens; this is actual inference, not synthetic KV allocation.
HTTP activation alone cannot identify the precise native cancellation phase.

One full cycle warms up the same workload before five measured repetitions by
default. The schedule, requests, responses, metrics, lifecycle records and telemetry
stay in a fresh external receipt. The final grader rereads wire/lifecycle evidence,
checks exact answers/arguments, finishes, usage, IDs, queue waits, cancellation
counts, admission/response correlation, no native execution for each specifically
identified queued cancellation, clean retirement and zero
unexpected provider/deadline/output-limit outcomes. Short content and usage must
match the clean-session baseline. Missing episodes, resource telemetry or ordinary
responses fail rather than receive partial qualification credit.

```sh
make serving-native .build/context-tokens
# Supply the verified INKLEBERRY_TOKENIZER_SHA256 / INKLEBERRY_WEIGHTS_SHA256.
python3 tools/qualify_mixed_http.py \
  --server .build/inkleberry-serve \
  --provider /external/sdk/lib/libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model /external/inkling-2-mini \
  --source-revision "$(git rev-parse HEAD)" \
  --gpu '<approved idle GPU UUID>' --seed 5090 --repetitions 5 \
  --output /external/new-mixed-http-receipt
```

The existing idle-GPU guard, source attestation and bounded process supervisor
are reused. An archive requires its explicit source manifest. Artifact hashes are
checked before and after the campaign. Model/session load happens once. Default
bounds: 1,800-second campaign, 65,536-token session, 30-second queue wait,
120-second request deadline, two retained requests per principal. Large tool turns
use a 1,024-token output budget; deliberately interrupted streams use 4,096.

Linux host RSS/CPU time/descriptors/threads and device memory/utilization/power/
temperature are sampled every 0.5 seconds, not guaranteed allocation peaks.
Identical idle checkpoints after each cycle must remain within 256 MiB RSS,
64 MiB VRAM, four descriptors and no additional threads of the post-warmup
checkpoint. Report distributions for like workloads, separating warmup. Client
elapsed time includes queueing and response consumption; server lifecycle timing
provides actual queue/first-output intervals. Neither is isolated prefill throughput.

This establishes bounded progress under this single-principal FIFO workload,
not preemptive scheduling or fairness between independent tenants. The default mode disables prefix reuse. The explicit cache-enabled
[endurance mode](serving-endurance.md) adds real reuse and changed-suffix checks;
default-mode results do not establish cache-hit coverage. Native ABI cache-scope qualification remains
separate. No GB10, Ampere or speculative tool qualification follows from an RTX AR
run. CPU oracle regressions run with `make mixed-http-qualification-check` and are
not native inference evidence.

GB10 has no numeric per-device VRAM counter. Its telemetry records `vram_mib: null`
and an explicit unified-memory kind, plus system total/available memory. Sampling
and checkpoints require at least 8 GiB available; process RSS, descriptor and thread
bounds remain enforced. The dedicated-GPU 64 MiB VRAM-growth check remains intact
on other devices. System headroom is a safety observation, not an attribution of
GPU allocations or proof of leak-free unified GPU memory. Workloads, token counts,
semantic expectations, cancellation and queue assertions are unchanged.

Use `--profile fixed` or `--profile adaptive` to qualify the existing speculative
profiles, with the verified external MTP hash. Profile and MTP identity are recorded
and checked; baseline probes remain local to the selected profile. Cases, budgets,
queue limits and failure rules are unchanged. See the [tool qualification profile
contract](long-context-tools.md#existing-speculative-profiles).
