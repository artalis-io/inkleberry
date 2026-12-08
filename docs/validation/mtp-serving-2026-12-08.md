# Fixed-cohort MTP1 HTTP qualification — 8 December 2026

The production server/provider at
`6e1a4e37ae2a93c0616e979d949218ff4b47bd2d` ran the explicit
`grouped-mma-mtp1-v1` profile on core-1's RTX PRO 6000 Blackwell. Each campaign
loaded one model and retained the worker across its requests. Source inventories,
binaries, target/tokenizer/draft identities and raw responses were retained.
This is scoped serving correctness evidence, not an eight-hour endurance result
or a throughput benchmark.

| Campaign | Parallel text results | Tool round-trips | Active disconnects | Admitted / retired |
| --- | ---: | ---: | ---: | ---: |
| MTP1 HTTP + tokenizer | 12 | 6 | 5 | 61 / 61 |
| MTP1 long copy/extraction | 6 | 3 | 2 | 38 / 38 |

Text pairs use one warm-up and five measured repetitions; long pairs use one
warm-up and two measured repetitions. Tool round-trip totals include warm-ups.
The long campaign also establishes clean solo baselines, checks six paired long
results against their authoritative records and observes three early retirements
while a peer remains active. All successful campaigns verify stable solo/cohort
output and usage, profile headers, per-member disconnect recovery, rejected
sampling, terminal accounting, zero retained work and clean process shutdown.
Both recorded zero dropped diagnostic records and zero provider/notification
failures. CPU socket/ownership suites separately exercise deadline, backpressure,
failed-close and allocation boundaries; those injections were not all repeated
on the GPU in this campaign.

## Tokenizer and resources

Five real text/tool/history counts matched generation usage: 18, 66, 97, 16 and
137. Ten counts while consuming SSE preserved the complete 128-token output and
usage. An over-context prompt returned its full 50,016-token count against a
32,768-token reservation. Anonymous counting returned 401. These are native count
and scratch-isolation checks; deployed gateway authentication wiring remains a
separate operator decision.

Short-campaign samples observed approximately 601–602 MiB host RSS and 17,096 MiB
device memory. Long-campaign samples observed approximately 597–600 MiB RSS and
the same device-memory reading. These are sampled measurements, not guaranteed
peaks or capacity limits. Raw samples and labelled short-request latency
statistics are in the machine-readable report; they are not decode tokens/s.

## Retained failures and scope

The first integration attempt refused `REFILL=0` before model loading. Refill now
uses strict boolean parsing instead of the positive-number parser, with regression
coverage for explicit zero, invalid encodings and incompatible MTP1 modes.

The initial long-JSON test failed its unchanged semantic oracle: the generated
answer contains the requested array followed by extra text. The unchanged
`grouped-mma-v1` AR control produced exactly the same 3,090-byte content, SHA-256
`34271f9661b28fe891dc889c5afd28cf7a16cbc477f37d63497693a82cb33839`.
This is a shared free-form JSON-compliance failure, not a newly introduced
speculative regression. It remains **failed**; no suffix stripping, oracle change
or golden regeneration was used. Successful copy/extraction results do not turn
this into an all-task-quality pass.

The separate [native](mtp-executor-2026-12-08.md) and
[public-provider](mtp-provider-2026-12-08.md) campaigns retain exact frozen MMA
tokens, including their original long-output framing. They use their recorded
chat configuration and must not be conflated with this HTTP free-form prompt.

No CUDA kernels, model policy, quantization, frozen references, singleton default
or Keel implementation changed. MTP1 remains opt-in: eager B2, greedy, one proposal,
no refill/sliced prefill/prefix reuse. Other GPUs, fresh MTP1 endurance, cohort
graphs and new performance claims are outside this result.

The controller paused/restored vLLM exclusively through hsctl after verified idle
admission. Final HTTP health, service state and zero-restart evidence are retained
in [the machine-readable report](mtp-serving-2026-12-08.json).
Raw artifacts remain outside Git under
`/data/scratch/ifn-mtp-http-20261208` and the controller's matching external data
directory; earlier failed attempts remain intact.
