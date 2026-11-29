# Persistent HTTP qualification — 29 November 2026

The final serving implementation passed three isolated campaigns on core-1's
RTX PRO 6000 Blackwell Max-Q (`sm_120a`, CUDA 13.5.37, driver 620.70.10).
Each campaign loaded one model/session and kept the same worker process alive.
No existing service, GPU setting or production endpoint was modified.

## Results

| Profile | Seed | Measured actions | HTTP requests | Admitted/retired jobs | Steady RSS growth | VRAM growth |
| --- | --- | --- | --- | --- | --- | --- |
| Default AR | 5091 | 1,000 | 7,178 | 2,144 / 2,144 | 0.090 MiB | 0 MiB |
| Fixed draft 4 | 5092 | 128 | 1,015 | 291 / 291 | 0.074 MiB | 0 MiB |
| Adaptive draft 7 / lookup | 5093 | 128 | 1,020 | 291 / 291 | 0.203 MiB | 0 MiB |

Total: **9,213 HTTP requests and 2,726 retired jobs**. HTTP counts include metrics
scrapes and expected rejection responses; jobs include cancellation/validation
work, not just completed generations. Each campaign additionally ran eight
warm-up actions and two clean baseline probes. Checkpoints independently reconcile
retired/admitted/outcome totals against the deterministic workload's expected
job count. Both lifecycle and protocol retained gauges returned to zero.

All deterministic ALPHA/BETA probes matched their clean-session response hashes,
finish reasons and token usage after collected/streamed traffic, concurrent
clients, native input rejection, wrong credentials, early/stream disconnects,
queued cancellation and enforced principal saturation. Ordinary failures were
fatal; no failing request was retried until success, and no worker was replaced.

Each campaign observed a constant **45 descriptors and 7 threads** at quiescent
checkpoints. Steady device allocations were 16,274 MiB (AR), 16,658 MiB (fixed),
and 16,662 MiB (adaptive). These are sampled quiescent observations, not peak
memory guarantees. The GPU returned to its initial 2 MiB idle state afterward.

For identical recovery probes after warm-up, client first-visible-SSE medians
were about **29.7–30.5 ms**, with p99 below 30.7 ms across these campaigns. Full
recovery response medians were about 40–41 ms. Raw distributions are in the JSON.
Mixed-disruption traffic and tiny copy probes are not peak decode benchmarks or
broad model-quality evidence. Campaign wall times (162 s AR, 73 s fixed, 74 s
adaptive) include startup/artifact verification and must not be interpreted as
inference throughput.

## Source, models and reproducibility

The accompanying JSON identifies exact qualified source revision, important
source inputs, server/provider binaries and external model artifact checksums.
The qualified implementation is `4a399ef`; only this evidence/documentation was
added afterward. Inference code, CUDA kernels, native defaults and goldens are
unchanged from the HTTP foundation. Keel remains pinned at 3.6.0 and isolated in
its replaceable adapter.

The runner verified the operator-attested source archive, executable/provider
identity and model bytes. Artifact hashes were also supplied to the native
provider's public verification extension. No model bytes or credentials are in
Git. Test credentials were ephemeral. Raw manifests, exact commands, ordered
histories, stderr and resource snapshots remain outside Git at:

`/Users/mark/artalis.io/data/inkleberry-persistent-http-2026-11-29/{5091,5092,5093}/`

For the principal campaign:

```sh
make -j4 CUDA_ARCH=120a install-infer-backend PREFIX="$PWD/.build/sdk"
make serving-native
# Supply independently verified external model SHA256 environment values.
python3 tools/qualify_http.py --server .build/inkleberry-serve \
  --provider .build/sdk/lib/libinkleberry_backend.so.1 \
  --model /external/inkling-2-mini --profile ar \
  --source-revision '<exact qualified revision>' \
  --source-manifest /external/source-manifest-final.json \
  --gpu GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05 \
  --steps 1000 --seed 5091 --checkpoint-every 64 \
  --output /external/new-http-results-5091
```

Fixed/adaptive used 128 measured actions, seeds 5092/5093 and their corresponding
`--profile` flags. All runs were supervised through the existing owned-process
and idle-GPU guard. The earlier implementation also passed seed 5090's 1,000
actions; the table deliberately reports only the final-version campaigns.

## Regression checks

Executed on macOS ARM64 and Linux AMD64:

- 22 real-socket tests, including metrics authorization, privacy, histogram
  consistency and cancellation accounting after transport retirement.
- Three qualification-oracle tests, including a real short persistent campaign
  and rejection of ordinary errors/wrong answers.
- Six alternative-transport cases without Keel and all 20 startup allocation
  failure points, preserving memory/descriptor cleanup.
- Deterministic core timing, invalid optional timing, saturation and exactly-once
  accounting tests; all existing lifecycle cases also reconcile final metrics.
- ASan/UBSan and TSan core/HTTP suites; full controller host/sanitizer regressions.
- Installed C/C++ consumers, lint/audit checks, static analysis with no diagnostics,
  reference-free builds and extracted source/install/release checks.
- Modular/amalgamated fuzz smoke, 10 seconds per target with the installed LLVM
  sanitizer toolchain. The controller's default Apple compiler lacked libFuzzer;
  selecting the existing LLVM installation resolved that toolchain prerequisite.

The new short campaign initially assumed an immediately available admission slot
after disconnect. It now waits for bounded core **and protocol** retirement,
then fails any ordinary recovery error. A separate packaging check caught the
CPU fixture's inappropriate full-release source-inventory assumption; fixture
provenance now records explicit CPU inputs while real native runs still require
full source verification. Both regressions are covered by the final checks.

## Limits

These were finite campaigns, not an overnight soak. Prefix reuse is off; this
cannot qualify cache hits or authenticated cache scopes. Disconnect before
headers does not establish the precise CUDA phase interrupted. GB10/Ampere HTTP
qualification, Windows serving, production TLS/proxy deployment, broad harness
APIs, held-out model quality and maximum-context/throughput qualification remain
separate. Native resource qualification currently requires readable numeric
GPU-memory telemetry; unified-memory telemetry needs a separate GB10 treatment.

See [metrics semantics and operations](../serving-qualification.md).
