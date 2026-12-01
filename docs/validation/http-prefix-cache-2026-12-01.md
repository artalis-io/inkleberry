# Opt-in HTTP prefix reuse — RTX qualification, 2026-12-01

Implementation `5b40326681662a739bf5e6fea0bfa646adcf257f`, built from an
operator-attested source archive; before/after source and artifact hashes passed.
See the [machine-readable report](http-prefix-cache-2026-12-01.json) for exact
identities, environment, resource measurements, metrics and scope-test evidence.
The report commit adds documentation only after this measured source revision.

## Result

One epoll server loaded NVFP4 once on the approved RTX PRO 6000 Blackwell Max-Q
(UUID ending `0e05`), CUDA 13.5.37, driver 620.70.10. Autoregressive greedy decode,
FP8 KV, graphs, 65,536-token session and 1,536-token output budget; prefix reuse
explicitly enabled with a 2,048 MiB provider-owned host budget.

- **72/72 task requests matched the uncached native baseline exactly**, including
  content hashes, input/output token usage, terminal state and HTTP/SSE framing.
- **12/12 after-output cancellations recovered cold** on the next task. Five
  warm repeats followed each cold task; all 40 long-context warm requests reused
  the expected 8,192 or 32,768 tokens. Short requests legitimately missed.
- 84 admitted/retired jobs: 72 successful, 12 cancelled, no ordinary errors,
  incomplete generations, output limits or dropped observations. Clean exit 0.
- **Quality remained 10/12**: short and 8K prose still failed the original word
  bounds. JSON, retrieval and compiled/executed C checks passed. Cache parity is
  not a claim that those model-quality failures were fixed.
- 819,200 reused tokens across 40 requests, counted once at retirement.
  Campaign elapsed 229.4 seconds including verification and shutdown.

## First-output latency

Milliseconds from server admission to first output; one cold observation and five
warm observations for each workload. Collected and SSE are interleaved, so these
are combined samples, not a protocol comparison. Short-request speed differences
are not prefix-cache gains: their reuse count was zero.

| Task | Prompt target | Cold ms | Warm median ms | Warm min–max ms | Warm reused tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| json | short | 109.0 | 64.3 | 64.3–64.5 | 0 |
| json | 8192 | 919.1 | 40.9 | 40.2–41.2 | 8,192 |
| json | 32768 | 3507.3 | 44.6 | 44.1–45.9 | 32,768 |
| copy | short | 157.8 | 76.9 | 76.7–77.0 | 0 |
| copy | 8192 | 921.4 | 30.1 | 29.7–31.0 | 8,192 |
| copy | 32768 | 3597.9 | 33.3 | 33.0–34.4 | 32,768 |
| code | short | 138.0 | 55.6 | 55.5–55.7 | 0 |
| code | 8192 | 936.0 | 39.1 | 38.5–39.7 | 8,192 |
| code | 32768 | 3603.1 | 42.0 | 42.0–43.6 | 32,768 |
| prose | short | 81.3 | 34.0 | 33.8–34.1 | 0 |
| prose | 8192 | 922.2 | 32.8 | 32.3–32.8 | 8,192 |
| prose | 32768 | 3630.7 | 36.1 | 35.6–36.9 | 32,768 |

At 8K, cold first output was 919–936 ms versus warm medians of 30–41 ms. At 32K,
cold was 3,507–3,631 ms versus warm medians of 33–45 ms. This measures exact-prefix
reuse, not faster uncached prefill or decode kernels. HTTP wall-latency
min/max/median and all individual reuse counts are in the JSON report.

## Resources and isolation

Sampled after readiness: peak RSS **1,265.2 MiB**, device memory **17,184 MiB
(16.78 GiB)**. All settled checkpoints used 45 descriptors and eight threads;
device memory stayed at 17,184 MiB. Maximum RSS growth relative to the first
checkpoint was 226.8 MiB, within the explicit 256 MiB acceptance threshold.
Cache-on host memory includes native checkpoint allocations; it should not be
compared with cache-off RSS as a leak test. This short run does not establish a
long-term memory bound, and loading peaks were not sampled.

A separate fresh installed-provider lifetime run passed **12 seeded cycles / 60
stress requests plus two clean baselines**, exercising both isolation scopes,
changed suffixes, forbidden cross-scope reuse, warm reuse, three cancellation modes
and exact clean-baseline recovery. All modes were exercised (seed 5090). That run
uses the suite's NVFP4-MTP profile and is separate from the AR HTTP campaign.

The real HTTP executable has one configured credential/trust domain. Two verified
principals, credential rejection and forged scope rejection are exercised by the
real-socket HTTP tests with a provider double; native scope behavior is tested
separately above. This is compositional evidence, not a multi-user native HTTP
campaign. Embedded users must supply stable verified principal identities.

## Validation and reproduction

Passed: canonical `make -j4 check install-check install-contract-check`, lint,
reference-free/source release checks, full ASan/UBSan checks, modular/amalgamated
fuzz smoke (3,000 iterations per target), and Linux Clang core/HTTP ThreadSanitizer.
GCC ThreadSanitizer failed at startup with `unexpected memory mapping` before
executing tests; the Clang run passed. An initial custom-build-directory host run
hit an existing canonical-path assertion in `test/cuda_profiles.py`; the clean
canonical run passed. Neither was hidden by altering unrelated code. macOS skipped the Windows Job
Object test and three Linux-only packaging checks; Linux packaging checks ran
under Clang TSan. Native Windows execution was not run.

Build and run commands are in [the operator guide](../http-prefix-cache.md).
The exact tested source and executable/provider/model hashes, source manifest,
compiler image and raw archive hashes are recorded in the JSON. External evidence:
`/Users/mark/artalis.io/data/ifn-http-prefix-20261201` and
`core:/data/scratch/ifn-http-prefix-20261201`.

No existing service was restarted or reconfigured. Keel/pins, kernels, native
cache algorithms, numerical defaults, inference ABI and goldens are unchanged.
Caching remains off by default. GB10, Ampere, other profiles, multi-user native
HTTP and an overnight cache-enabled HTTP soak were not run here.
