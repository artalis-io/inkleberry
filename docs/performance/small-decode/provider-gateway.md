# Experimental Small serving through Herding Sparks

The [accepted direct HTTP run](provider-interleave.md#accepted-control-and-binary-identity)
remains the control. These tests use its two-layer interleaving provider,
the original checkpoint and an authenticated, isolated HS gateway on core-1.
The positional Small host accepts gateway mode only with the explicit
loopback binding below. Its default still requires a key.

```sh
# In an isolated deployment with the pinned checkpoint digests already exported
INKLEBERRY_SERVE_MODE=gateway-managed \
INKLEBERRY_SERVE_BIND_ADDRESS=127.0.0.1 \
INKLEBERRY_SERVE_POLICY=throughput \
INKLEBERRY_SERVE_COHORT_WAIT_MS=100 \
INKLEBERRY_SERVE_REFILL=1 \
INKLEBERRY_SERVE_PREFILL_SLICES=0 \
./gateway-host "$MODEL" ./s2/lib/libinkleberry-small.so 0 small
```

Omit credentials on the backend. Processes in the network namespace
can bypass HS by connecting directly to the private listener. Restrict
this configuration to a trusted namespace. HS owns client access,
quotas and audit. Inkleberry rejects forwarded credentials. See
[the trust boundary](../../gateway-managed-serving.md).

## Concurrent prefill and latency

Small uses ID6 with internal layer boundaries. A replacement prefill
still returns as one provider operation. ID7 caller-controlled prefill
remains unavailable. The measurements compare how often an active
peer can advance within that operation. No model precision changed.

On two RTX PRO 6000 Max-Q GPUs, the first panel cancels an incoming
prompt or a decoding peer and replays the cancelled request. The
second panel reverses which initial member finishes first in order
0, 1, 1, 0 for each of four prompt families. Both require exact replay.
Throughput counts only complete useful output tokens over the summed
wall time of the exercises, excluding isolated reference generation.
Maximum gaps are between consecutive nonempty SSE text fragments per
surviving stream. With 8 or 16 samples nearest-rank p95 is the maximum.

| Panel | Layer interval | Streams | Useful tok/s | Median max gap, ms | p95 max gap, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cancellation and replay | 2 | 8 | 22.63 | 377.16 | 502.98 |
| Cancellation and replay | 1 | 8 | 22.29 | 232.75 | 250.04 |
| Reversed order | 2 | 16 | 26.30 | 472.14 | 593.23 |
| Reversed order | 1 | 16 | 26.14 | 361.43 | 600.76 |

The one-layer build missed the 250 ms target. The gap reduction during
refills cost about 1.5% and 0.6% throughput on these panels. The first
attempt at reversing order received 429 because the short response had
finished before its principal permit was released. The repeated test
waits for retirement before submitting a replacement, including that
wait in measured time. Neither the admission bound nor the retry policy
was changed.

The accepted 368 / 3,220 split is exactly 92 repetitions of 4 / 35.
Each mixed cycle produces 22 slot-one refills. Each varied cycle adds
4 slot-zero and 13 slot-one refills. The first member normally survives
while the second is replaced. Core refill claims order simultaneous
arrivals by generation. Counts alone say little about latency fairness.

The mirrored test gave each slot eight replacements. With one layer,
replacing slot 0 yielded 26.05 tok/s and 235.62 ms median maximum gap.
Replacing slot 1 yielded 26.24 tok/s and 521.65 ms. All eight streams
surviving in slot 0 had their longest pause immediately after their
first fragment, under both builds. The first member of ID6 begin can
publish before the second prompt runs synchronously. An interleaving
policy limited to later admissions cannot fix that pause.

## Event timing

The HTTP loop records the first incomplete transport close and the
retirement callback on the same monotonic clock. For one cancellation
subtract the counters before and after the operation. Require exactly
one increment of `ifn_http_disconnect_retirements_total` and convert
the delta of `ifn_http_disconnect_retirement_nanoseconds_total` to ms.
The sum covers cancelled jobs with valid timestamps. It excludes
network propagation before the server observes a disconnect and
the client's subsequent metrics polling. It measures the callback
after native cleanup, before final envelope deallocation.

The eight direct observations per build gave median event / client
poll times of 61.12 / 107.34 ms at interval two and 70.50 / 107.11 ms
at interval one. Do not attribute the entire difference to polling.

## Gateway and recovery drills

The lab runs the installed HS gateway executable as a separate process.
The fixture creates a temporary HS_ROOT and ephemeral principals. Its
setup helper substitutes the root check for administrative fixture
commands only. The daemon runs unchanged. Admission uses a private
HS-schema record built from two overlapping real streams and the active
job gauge. It is local test evidence, not an hs-benchmark certification.
Direct probes access the backend for capacity and metrics. The mixed
workload itself uses HS. No live credentials or service definitions
are used.

The pilot passed discovery, missing and invalid credentials, forbidden
aliases, generation limits, private metrics, two concurrent streams,
four overload refusals and four disconnects. All 34 workload jobs
retired. The initial fixture lacked the HS monitor runtime directory.
The endurance launcher creates it and checks a fresh monitor snapshot
at each drain, including queue and latency fields.

The switch drill uses the gateway's drain barrier. Mini was probed
through HS, drained and reaped. An isolated Small test library returned
a GPU error after its sixteenth successful native decode advance, before
the two next tokens could be published. Both partial streams ended
without a success marker and both IDs reported backend failure and
complete cleanup. The failed host exited 1. The supervisor verified GPU
reclamation, reloaded Mini, checked an exact replay and restored access.
After another drain, a healthy Small process passed a two-stream capacity
probe. HS discovery listed only Small and its answer matched direct
execution. Shutdown returned both GPUs to idle.

This is a supervised fixture for a failed candidate and successful
replacement. It does not exercise a physical device reset, crash of the
supervisor, durable restart of its transaction, or a fleet-wide
`hsctl node switch`. Production remains untouched.

## Verified gateway endurance control

The isolated HS run on 20 December 2026 completed 185 cycles in
28,834.805 seconds with one Small process. The two-layer control ran
93 mixed and 92 varied cycles. Each drain produced a monitor snapshot.
The [reconciliation](evidence/gateway-8h/reconciliation.json) matches
every admission ID to a terminal event with complete cleanup.

| Observation | Result |
| --- | --- |
| Backend admissions and retirements | 6,844 each, including two direct capacity probes |
| Terminal dispositions | 2,599 completed, 2,953 output limit, 1,200 cancelled, 92 rejected |
| HS chat responses | 5,550 OK, 1,200 disconnects, 372 overloads, 186 unauthorized, 1 forbidden, 93 bad requests |
| Disconnect to retirement, 1,015 timed | 58.50 ms median, 95.64 ms p95, 133.79 ms max |
| Maximum peer gap, 736 varied streams | 372.56 ms median, 495.13 ms p95, 526.88 ms max |
| Refills by slot | 368 and 3,243 including one slot-one capacity probe |
| Drained GPU process usage | 93,930 and 95,248 MiB throughout |
| Drained anonymous RSS | 594.70–605.50 MiB, zero steady median growth in each family |
| Drained resources | 29 threads, 65 descriptors, zero swap throughout |

This qualifies endurance for the control. It missed the 250 ms peer
gap target. The experiment below has a separate, shorter qualification.

The [input identities](evidence/gateway-8h/inputs.sha256) include the
installed HS executable and helper. Both were checked on the host.
The private controller archive at
`~/artalis.io/data/inkleberry-small-p4-20261220/gateway-8h/hs8.tar.gz`
contains the raw run directory, test programs and local binaries.
It excludes installed HS programs and weights. Its
[archive digest](evidence/gateway-8h/hs8.archive.sha256) and
[run manifest](evidence/gateway-8h/evidence.sha256) pin the evidence.
The independent copy passed all included input and log hashes and
produced byte-identical reconciliation before the next experiment.

```sh
# From the private archive directory in a fresh shell with pipefail
shasum -a 256 -c hs8.archive.sha256
(cd hs8 && shasum -a 256 -c evidence.sha256)
grep -v '  /opt/' hs8/inputs.sha256 | shasum -a 256 -c -
python3 -B test/small_persistent/http_reconcile.py hs8 | cmp - hs8/reconciliation.json
```

## Reproduction

Use the [resident Small lab](provider-interleave.md#reproduction),
the same checkpoint, toolchain, reservation lock and idle checks. Build
the host from `0b2040f96904dc9f2fe763c97496118d11c6c14c` and use the
qualification scripts at `f5d4d9a5800bb19e95d3987cf959d62327c80523`.
Run the gateway and replacement commands in separate, empty work
directories with absolute artifact paths. The recovery probe also
expects the repository's `tools` directory in its working directory.

```sh
make -j3 serving-native infer-shared
bash test/small_persistent/provider.sh resident one pair-interleave 1
bash test/small_persistent/provider.sh resident s2 pair-interleave 2
bash test/small_persistent/provider.sh resident fault test-terminal
p="$PWD/test/small_persistent"
host="$PWD/.build/inkleberry-serve"
pins="$PWD/.build/small_checkpoint_pins.inc"
provider="$PWD/s2/lib/libinkleberry-small.so"
for prefix in one s2; do
    for mode in --varied --balanced; do
        python3 -Bu "$p/http_refill.py" "$host" "$PWD/$prefix/lib/libinkleberry-small.so" "$MODEL" "$pins" "$mode"
    done
done
mkdir switch soak
ln -s "$PWD/tools" switch/tools
(cd switch && python3 -Bu "$p/http_replace.py" "$host" "$provider" "$MODEL" "$pins" \
    ../fault/lib/terminal-test-only.so ../libinkleberry_backend.so.1 "$MINI_MODEL")
(cd soak && timeout --kill-after=120s 9h python3 -Bu "$p/http_gateway.py" \
    "$host" "$provider" "$MODEL" "$pins" --endurance >http.log 2>http.err)
python3 -B "$p/http_reconcile.py" soak
```

Never deploy the fault library. The Mini fixture uses revision
`c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. The control and experimental
binaries are identified by SHA-256.

| Artifact | SHA-256 |
| --- | --- |
| Direct timing host | `b230a8230cc8b8d68154aba4bf59863b537a655a64e9f663167985a92d8d022c` |
| Gateway-capable host | `f17a07c0998ccc620818b72a42b8adfefbfb0b66e5062bb2b9d6d7fbdcbbe61f` |
| Two-layer provider | `59f36569c7fe6707c03f261684814ef8c836414388cbbb544cbd38fbc4071dd4` |
| Installed hs-gateway | `465addafea53315a0997452e040306fe3345afda5dca3462e9597f6115ffa1b6` |
| hs_common.py | `b6af3215c9a790496725ddfa58537a49724ed9b1075d2d38f3f214d92ddc2411` |

## Initial admission experiment

Build with `bash test/small_persistent/provider.sh resident start pair-interleave-start`.
This experimental ID6 variant lets slot zero advance during the second
initial prompt. Prompts through 64 tokens offer a decode every eight
layers to limit the cost on short requests. Longer prompts offer one
per layer. As with refill, the first and last boundaries are always
eligible. The initial caller must tolerate extra slot-zero callbacks
before begin returns. One-shot execution and existing builds keep their
schedules. The Linux CPU protocol suite checks initial peer advancement
and one-shot isolation under ASan and UBSan. The GPU comparison follows.

## Matched fairness qualification

On 20 December 2026 the same gateway-capable binary ran in **direct
authenticated HTTP** mode, bypassing HS for this comparison. Each
provider loaded once. Run order was one-layer control, initial
interleaving, two-layer control. All used a 100 ms join window, the
same checkpoint and two GPUs, with caller slicing off. The candidate
also changes the cadence for short replacement prompts. Treat this
as a comparison of complete schedules.

Each run repeated both panels three times. The mirrored panel used
English prose, Hungarian prose, TypeScript and JSON, each with the
same four vacancy orders. Rows below identify the **surviving slot**,
opposite the recorded vacancy. Each row covers 24 streams. Times
are median / nearest-rank p95 / maximum in milliseconds. First text
starts at pair submission, including the wait for first admission
before submitting the second request. Throughput includes all three
completed outputs per exercise.

| Schedule | Survivor | First text | Maximum text gap | Useful tok/s |
| --- | ---: | ---: | ---: | ---: |
| Two layers | 0 | 997 / 1126 / 1141 | 515 / 611 / 622 | 26.42 |
| Two layers | 1 | 1584 / 1726 / 1743 | 418 / 497 / 499 | 26.16 |
| One layer | 0 | 996 / 1114 / 1115 | 524 / 603 / 609 | 26.26 |
| One layer | 1 | 1596 / 1727 / 1740 | 238 / 271 / 284 | 25.97 |
| Initial interleaving | 0 | 994 / 1113 / 1114 | 234 / 259 / 261 | 26.24 |
| Initial interleaving | 1 | 1785 / 1971 / 1972 | 237 / 277 / 278 | 25.86 |

Each schedule completed 21,024 useful mirrored tokens. The controls
had their longest gap immediately after the first fragment on all
24 slot-zero streams. The candidate had zero such cases across 48
streams. Its pooled p95 fell from 606.08 to 271.35 ms at 26.05 versus
26.29 tok/s. **Keep opt-in.** Both slots missed the 250 ms target.
Of 14 candidate misses, 11 were JSON and three were code. Slot-one
p95 first text increased by 244 ms against the one-layer control.
The more even gaps therefore do not establish equal admission latency.

The cancellation panel timed 12 incoming prefill disconnects in slot
one and 12 decode disconnects in slot zero per provider. These positions
are coupled to the cancellation phase. Each row gives the server event
median / p95 / maximum in ms. Throughput excludes abandoned work.

| Schedule | Prefill cancellation | Decode cancellation | Peer gap p95, ms | Useful tok/s |
| --- | ---: | ---: | ---: | ---: |
| Two layers | 51.87 / 119.01 / 119.01 | 60.54 / 77.49 / 77.49 | 493.60 | 22.67 |
| One layer | 68.41 / 99.76 / 99.76 | 65.31 / 72.99 / 72.99 | 267.19 | 22.26 |
| Initial interleaving | 68.08 / 102.82 / 102.82 | 60.35 / 73.74 / 73.74 | 260.64 | 22.67 |

Pooled event p95 increased from 87.76 to 100.23 ms against the
two-layer control. The candidate's corresponding client poll p95
was 110.62 ms. Six additional smoke disconnects per build are included
in the retirement counts only.

All three replay digests matched. Each process retired 306 admissions
with complete cleanup, including 30 cancellations and three context
rejections. Six missing-key probes per build were rejected before
native execution. Across 51 drained snapshots per process, GPU usage
remained 93,930 and 95,248 MiB with 65 descriptors, 29 threads and no
swap. Anonymous RSS median growth was 10.24, 10.32 and 10.14 MiB
for two layers, one layer and the candidate respectively, within the
32 MiB guard. These are short-run checks with one process per profile.
Only the two-layer control completed the gateway endurance run.

See [full distributions and provider hashes](evidence/fairness/results.json)
and the [private archive digest](evidence/fairness/full.sha256).
The controller stores the full archive in the sibling `fairness`
directory alongside `gateway-8h`. It includes all three providers,
shared libraries, HTTP host, harness, launcher and raw logs.

```sh
# Run in the reserved lab with idle GPUs and the host and providers above.
mkdir fair
for variant in one start s2; do
    sha256sum gateway-host "$variant"/lib/*.so "$p"/http_{gateway,reconcile,refill,replace,resources,varied}.py >"fair/$variant.sha256" || exit 1
    python3 -Bu "$p/http_refill.py" ./gateway-host "$variant/lib/libinkleberry-small.so" "$MODEL" "$pins" --fairness >"fair/$variant.log" 2>"fair/$variant.err" || exit 1
    sha256sum -c "fair/$variant.sha256" || exit 1
done
echo 0 >fair/exit.code
python3 -B "$p/http_fairness.py" fair
```

## Interactive gateway endurance, 20–21 December 2026

**Passed for this isolated configuration.** See the [pilot procedure and
HS integration gates](small-pilot.md). No live service was switched.
The interactive candidate used the same authenticated HS daemon, HTTP
host, checkpoint, numerical profile, admission limits and mixed / varied
workload as the two-layer run. The new lab used a fresh network namespace
and the opt-in provider identified in the [inputs](evidence/interactive-8h/inputs.sha256).
The two campaigns ran at different times. This comparison cannot isolate
small throughput changes from run-to-run variation.

| Measure | Two layers | Initial interleaving |
| --- | ---: | ---: |
| Elapsed seconds | 28,834.805 | 28,998.725 |
| Mixed / varied cycles | 93 / 92 | 92 / 92 |
| Admissions / retirements | 6,844 / 6,844 | 6,810 / 6,810 |
| Deliberate disconnects | 1,200 | 1,196 |
| Retirement event p95, ms | 95.64 | 95.16 |
| Maximum peer gap median / p95 / max, ms | 372.56 / 495.13 / 526.88 | 233.89 / 277.44 / 328.82 |
| Useful tok/s across the varied exercises | 22.66 | 22.47 |

Each campaign contains 736 varied exercises. Divide the sum of useful
completed output tokens by the sum of exercise elapsed seconds. Cancelled
work consumes wall time but contributes no tokens. The p95 maximum gap
fell 44.0% with a 0.83% throughput difference. The gateway workload does
not mirror initial slot order, so this measures the complete schedule,
including refill cadence. The direct matched test isolates position.

| Surviving stream | Control p95, ms | Interactive p95, ms | Interactive gaps ≥250 ms out of 184 |
| --- | ---: | ---: | ---: |
| Prose | 297.94 | 201.88 | 1 |
| Hungarian | 351.63 | 233.50 | 5 |
| TypeScript with repeated C input | 468.32 | 260.88 | 34 |
| JSON | 509.46 | 284.07 | 119 |

A single PID survived all 184 cycles. At drain, both GPUs remained at
93,930 and 95,248 MiB. Threads stayed at 29, descriptors at 65 and
swap at zero. Anonymous RSS spanned 10.97 MiB and its steady median
growth was zero for each family. All 184 monitor snapshots and terminal
IDs reconciled. The 1,012 timed disconnects exclude smoke disconnects.
There were 368 and 3,221 refills by slot including the capacity probe.

Three setup attempts were excluded. The first read the host's sysfs
network listing, the second mapped the fixture user to root and failed
credential-store setup, and the third could not write the HS monitor
because its group was unmapped. That attempt stopped at the first
drain. The successful run restarted from zero. The [namespace check](evidence/interactive-8h/network-proof.json)
observed only two private IPv4 loopback listeners and no IPv6 listener.
The parent could bind both addresses independently and could not reach
either service. The worker retained the unprivileged user identity
with empty effective and bounding capability sets.

The [reconciliation](evidence/interactive-8h/reconciliation.json) was
recomputed on the controller from the private copy and matched byte
for byte. The [archive](evidence/interactive-8h/archive.sha256) is at
`~/artalis.io/data/inkleberry-small-p4-20261220/interactive-8h/hs8i4.tar.gz`.
It includes the launch script, raw logs, namespace proof, harness and
local binaries. Installed HS programs and model weights stay on the
node. Verify the [run manifest](evidence/interactive-8h/evidence.sha256)
as for the control, substituting `hs8i4` for `hs8`.

## Where the remaining gaps occur

A separate timing build aligned monotonic timestamps at the provider's
joined layer boundaries with client SSE fragment times on the same
host. Each of the 16 exercises compared both content channels and final
usage to isolated generation. The original C prompt repeats one line.
The additional repository prompts use prefixes of
`src/infer/small/batch.h` and `provider.c` at almost identical token
counts. All comparisons use the same surviving prompt and output budget
within a pair. This measures service continuity during incoming prefill.
The tasks do not measure repository editing skill.

| Surviving task / incoming document | Input tokens | Worst gap range, ms | Largest internal interval, ms | Useful tok/s |
| --- | ---: | ---: | ---: | ---: |
| TypeScript / repeated C | 5,525 | 241–269 | 268 | 24.25 |
| TypeScript / repository | 5,526 | 242–287 | 248 | 22.98 |
| JSON / repeated JSON | 7,415 | 253–274 | 273 | 28.40 |
| JSON / repository | 7,415 | 293–308 | 307 | 24.57 |

Each row summarizes four reversed-order exercises. Internal intervals
run between successive borrowed decode emissions, excluding the initial
and final handoffs. The [individual measurements](evidence/gap-timing/analysis.json)
also partition each largest observed client gap into prefill work,
borrowed peer work and time outside the incoming admission. These are
wall times. They cannot distinguish GPU execution from CPU waits.
The diagnostic emits timing records and bypasses HS. Use the endurance
run for the gateway latency distribution.

- All four repeated JSON worst gaps overlapped zero-based layer 41 in
  the final MXFP8 region. Prompt work occupied 215–231 ms, and a
  borrowed peer step occupied another 38–43 ms.
- Six of eight repository worst gaps crossed the end of layer 47.
  The tail inside admission occupied 153–186 ms, followed by 95–129 ms
  outside it. Profiling the return to paired execution is worthwhile.
- All eight JSON-survivor runs also had internal intervals above
  250 ms, even excluding that handoff. The largest was 307.43 ms.
  Eliminating the handoff alone cannot close those observed gaps.

**Decision** — keep the two-layer control and allow the opt-in profile
in isolated evaluations. A sub-250 ms p95 without further first-text
or throughput cost remains unproven. The long-prompt path already
serves the peer at all 47 available layer boundaries. First profile
the late-layer work and the first paired tick separately. A finer
handoff would need a new safe suspension point, scratch ownership
checks, exact replay and a fresh matched latency and throughput trial.
Do not delay client delivery to smooth measured intervals.

To reproduce, build the test-only provider alongside the original
candidate. Use the same host and checkpoint in a clean reserved lab.
The first diagnostic attempt submitted generation options to
`/tokenize` and was rejected. The corrected test sends just the model
and messages. The timed provider was unchanged on retry.

```bash
set -euo pipefail
bash "$p/provider.sh" resident timing pair-interleave-trace
bash "$p/private_network.sh" python3 -Bu "$p/http_refill.py" "$host" \
    "$PWD/timing/lib/libinkleberry-small.so" "$MODEL" "$pins" --gaps \
    >http.log 2>http.err
python3 -B "$p/http_gaps.py" http.log http.err >analysis.json
```

[Binary and harness hashes](evidence/gap-timing/inputs.sha256) and
[raw archive identity](evidence/gap-timing/archive.sha256) correspond to
`~/artalis.io/data/inkleberry-small-p4-20261220/gap-timing/trace-i2.tar.gz`.
The archived analyzer produced `results.json`. The current analyzer
adds internal maxima and exceedance counts from the same raw traces.
All original fields match, and Linux and macOS reproduced identical
expanded JSON.
