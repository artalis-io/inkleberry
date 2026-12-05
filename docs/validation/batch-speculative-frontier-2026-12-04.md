# B2 speculative verification: correctness checkpoint

Private greedy one-proposal native implementation on core-1's RTX PRO 6000
Blackwell, CUDA 13.5 / sm_120a. Production sources, CUDA kernels, singleton
execution defaults, public ABI and serving are unchanged.

| Native suite | Trials | Frozen AR references | Result |
| --- | ---: | ---: | --- |
| Controlled/lookup frontier (`9b805fa`) | 100 | 8 | Passed |
| Learned DSpark extension (`0f31130`) | 124 | 8 | Passed |

Both suites include forced matching/wrong/alternating proposals, lane swaps,
reversed execution, independent EOS, output-budget truncation, cancellation after
four output tokens, continuation after rejection and final legacy singleton
replays. Every committed target token matched the independently recorded frozen
grouped-MMA sequences. The existing GPU acceptance kernel also matched the CPU
publication oracle.

The learned suite additionally checked each observed DSpark proposal against the
proposal produced by an independent one-token AR continuation at that lane's own
prefix. This covers draft history after skipped/accepted temporal rows and after
rejection; correct target outputs alone could hide corrupted drafts behind frequent
rejection. All proposal-state checks passed.

There were 1,560 learned proposals and 1,116 accepted proposals (71.5%) across the
short repeated/cancellation corpus. This is a correctness-run acceptance statistic,
not general draft quality or evidence of throughput improvement. The controlled
oracle proposals are not performance evidence. Prompt lookup had zero hits within
this short output budget.

Host policy/layout and receipt tests passed, including temporal-row sentinels,
unchanged history bindings, model-supplied vocabulary/EOS policy, canonical MTP
layout checks, pointer/capacity drift and malformed/incomplete receipt rejection.
The greedy publication policy also passed Linux ASan/UBSan. Host/install,
reference-free and extracted release checks passed on implementation checkpoints;
final-head CI remains authoritative. Model-backed long-output tests have not run.

## Performance hold (historical)

Superseded by the authorized [2026-12-05 timing measurement](batch-speculative-timing-2026-12-05.md):
two monitored campaigns passed the throughput gate, with a tail-latency trade-off.
The paragraph below records the earlier checkpoint.

**No valid performance measurement has been collected. Further performance work
awaits the user's explicit command.** The attempted timing campaign stopped during
preflight when new vLLM workers appeared and occupied about 87 GiB per card, leaving
about 10 GiB free. It did not launch the inference benchmark. Admission checks were
not weakened and no external workloads were stopped or modified.

The native correctness suites ran earlier while GPU 0 passed the idle-device
admission guard. Qualification wall times include setup/loading/checks and must not
be converted into decode-throughput claims. The optional timing mode is prepared,
not qualified. No speculative performance, latency or production-promotion claim
is made here.

The [machine-readable receipt](batch-speculative-frontier-2026-12-04.json) records
source, model/sidecar, binary and raw-output hashes plus revalidated assessments.
Raw artifacts are in `/Users/mark/artalis.io/data/ifn-batch-spec-2026-12-04` and
`/data/scratch/ifn-batch-spec-20261204` on core-1. The failed setup attempt
`learned-01.log` and the preflight refusal are retained; neither is counted as a
successful native run.

Next gates are matched monitored performance when authorized, long-output/context
qualification, speculative graphs, B4, sampled distribution/acceptance tests and
provider/HTTP integration. See the [design and ownership contract](../design/batched-speculative-decode.md).
