# Keeping a Small stream moving during replacement admission

The [ordinary pair provider](provider-refill.md) admits a replacement by
running its complete prompt synchronously. An existing stream can go
quiet for several seconds. The experimental `pair-interleave` build gives
that stream one decode opportunity after each of the first 47 layers of
the incoming prompt. The `pair-interleave-aging` variant also opts into
[score aging](queue-aging.md). Default singleton and ordinary pair
builds keep their existing schedules.

## Contract for callers

Only an explicit **refill admit** can deliver these extra callbacks. Be
ready for the *other request's* callback during that call. Initial begin
and one-shot execution keep their existing behavior. The owner still
returns after the complete prompt. The incoming request can wait longer
for its first token. Never block a callback waiting for admission to
return. The provider does not advertise extension 7 or a wall-clock
latency guarantee. Caller-controlled slices, bounded cancellation of
incoming prefill and HTTP backpressure remain separate work.

The [borrowed step](../../../experimental/small/host/borrow.h) is shared
with the native qualification driver. It checks the peer generation and
outer failure latch, uses the spare scratch bank and restores history
ownership and scan state before publishing a token. The provider checks
cancellation before each opportunity and before delivery. A terminal
peer is skipped until admission returns and the caller can retire its
ticket. No new CUDA allocation, kernel, profile or public ABI is needed.

## Installed consumer experiment

Source `321be0ebfa8b32db0b4dc670da9ebd2031d9850f`. Same 8K prompts
and slot orders as the [previous study](provider-refill.md). The survivor
has delivered 131 tokens before replacement. Measure the longest gap
between consecutive callbacks from that last pre-admission token through
the first step after admission, including all intervening callbacks.
The window includes detaching the old request and creating the new one.
Refill time covers only the admission call. No prefix reuse.

The control requires zero survivor tokens during admission. The candidate
requires exactly 47 with each ID checked, then resumes both histories
and verifies the scalar tail. Extra schedules exhaust or cancel the
survivor on token four while its peer prefills. They verify terminal
status, retirement and correct continuation of the incoming request.

## Results on core-1

| Build | Client | Replaced slot | Survivor tokens in admit | Longest gap ms | Refill s |
|---|---|---:|---:|---:|---:|
| pair | C11 | 0 | 0 | 5,600 | 5.483 |
| pair | C11 | 1 | 0 | 5,596 | 5.479 |
| pair-interleave | C11 | 0 | 47 | 255 | 7.490 |
| pair-interleave | C11 | 1 | 47 | 256 | 7.605 |
| pair-interleave | C++17 | 0 | 47 | 257 | 7.457 |
| pair-interleave | C++17 | 1 | 47 | 246 | 7.563 |
| pair-interleave-aging | C++17 | 0 | 47 | 242 | 7.309 |
| pair-interleave-aging | C++17 | 1 | 47 | 274 | 7.322 |

**Keep interleaving opt-in.** In both matched C11 slot orders the
survivor's longest gap fell by about 95%. The incoming request waited
2.01–2.13 seconds longer. These single observations demonstrate the
tradeoff on this panel. They cannot establish a latency SLA or rank
the score policies. A useful next experiment is to vary the number
of layers between opportunities with a preselected survivor-gap target.

All four consumers passed 1,070 paired token checks each and the three
interleaved consumers passed 12 additional token checks each for early
peer termination, totaling 4,316. Each then passed the singleton suite.
Sampled peak device usage was 93,940 and 95,282 MiB. Both devices
returned to idle and service states were unchanged.

The GCC and Clang ASan/UBSan protocol tests covered an admission fault
after a peer published its terminal result. Full check, Small admission,
install and install-contract passed on Linux and macOS. Two initial Mac
build attempts exhausted local disk space before the successful rerun.
Audit, lint and ShellCheck passed. No hosted CI or CUDA sanitizer result
is claimed.

## Reproduction

Follow the [provider prerequisites](provider-refill.md#reproduction).
The following runs both installed consumers for each build. The table
lists the subset executed, in separate processes using the same installed
headers and fixtures. The measured order was C interleaved, C control,
C++ interleaved with aging, C++ interleaved. The driver verified each
library path with ldd before execution.

```bash
set -euo pipefail
p=test/small_persistent
bash "$p/build.sh" resident boundaries
for variant in pair pair-interleave pair-interleave-aging; do
    bash "$p/provider.sh" resident "$variant" "$variant"
    mode=interleave
    if [[ $variant == pair ]]; then mode=pair; fi
    bash "$p/qualify-provider.sh" resident "$variant" "results-$variant" "$mode"
done
```

Local scratch evidence is in `$ROOT/p4-layer-refill-1797700810104`
on core-1. See run.sh, run.log, native.csv, per-client logs and verified
SHA-256 manifests. The measured provider library hashes follow.

| Build | SHA-256 |
|---|---|
| pair | `b361c818eb0ffe080d77b988f6f739b5f9d09be6c7716c6d5b5989ca4107f131` |
| pair-interleave | `37b65734b282f52a9e1281be72ad0118cea60eca728c4fe020103cff8713f395` |
| pair-interleave-aging | `073a163d17753e21605a5a04772abebe0ce0eb638e3dd839b560047702e9961d` |

## Choosing how often to advance the surviving request

At `61e402557356cb3bad697bd70560d513b34fce8d`, the optional fourth
argument to `provider.sh` selects an interval of 1, 2 or 3 layers for
either interleaved build. The first and last opportunities stay in
place, and cancellation is checked even when decode is skipped. Leaving
the interval unspecified keeps the one-layer schedule. Its library hash
matched the previous interleaved build.

On core-1 we used one freshly loaded process per interval, in order
2, 1, 3. Each processed three 8,192-token prompt panels in both slot
orders, retaining the expert cache across panels. No aging or prefix
reuse. Each row summarizes six observations. Admission times are
medians with ranges. The gap column is the worst survivor callback
interval across all six schedules. Wall time runs from initial begin
through close, including both initial prompts and 530 token checks.

| Layers | Peer tokens during admission | Admission, s | Worst gap, ms | Median wall, s |
|---:|---:|---:|---:|---:|
| 1 | 47 | 8.118 (7.499–8.375) | 294.362 | 34.764 |
| 2 | 24 | 7.227 (6.735–7.404) | 484.411 | 34.438 |
| 3 | 17 | 6.928 (6.256–7.019) | 695.538 | 34.407 |

Two layers saved a median 889 ms in matched pairs. All six observed
gaps stayed under 500 ms, with only 16 ms of margin in the worst case.
Keep it opt-in for admission-sensitive workloads. Three layers missed
the target in every run. Keep one layer for smoother streaming.
These short, ordered trials cannot establish a latency guarantee or a
general throughput improvement.

To repeat with the same resident build, pinned P2 fixture and GPU
reservation as above, use the installed C consumer under the same
two-device lock and idle checks. The `qualify-provider.sh` single-panel
equivalent accepts `interleave 2` for both C and C++.

```bash
p=test/small_persistent
for i in 0 1 2; do
    python3 -B "$p/fixtures.py" --dynamic=$i "$HELD" "$CODE" >"panel$i"
done
for n in 2 1 3; do
    bash "$p/provider.sh" resident "s$n" pair-interleave "$n"
    gcc -std=c11 -Wall -Wextra -Werror -O2 -I"s$n/include" "$p/client.c" \
        -L"s$n/lib" -Wl,-rpath,"$PWD/s$n/lib" -linkleberry-small -pthread -o "consumer$n"
    timeout 18m "./consumer$n" "$MODEL" qualification/fixture panel0 \
        --interleave "$n" panel1 panel2 >"s$n.log"
done
```

All 9,738 checked pair IDs matched across the three builds. Each
panel includes 2 × 530 IDs plus 10 completion and 12 peer
completion/cancellation IDs. P2 replay, chat and cancellation checks
also passed in each process. C++17 compiled and linked for interval 2.
The three-panel GPU comparison used C11 only. Device-wide memory
sampled every 500 ms peaked at 93,940 and 95,282 MiB on the two RTX
PRO 6000 Blackwell Max-Q cards. This schedule reuses existing scratch.

Core-1 scratch evidence lives under `$ROOT/p4-stride-1797702119111`
in `run.sh`, `session.log`, `native.csv`, `s[123].log` and the three
verified SHA-256 manifests. The interval-2 provider hash is
`0964de975c02fba84dbd4867c1ba3fef99034e15e05c0b3e6307928a224f8471`.

## Experimental HTTP refill

Host revision `2cbd28df3193ba6993de21cee764528cda376cea` adds a
development-only positional profile named `small`. It serves greedy
text chat as `inkling-small` on loopback. The packaged service does
not accept this profile. Mini, the public ABI and the default serving
policy are unchanged. The provider verifies the 28 pinned files. The
host also checks the model ID, tokenizer digest and aggregate fingerprint
before session creation. The fingerprint is SHA-256 over the concatenated
lowercase hex digest strings in pin order.

Use the same isolated two-GPU reservation and interval-2 build above.
With both GPUs idle, CUDA visibility set to the reserved UUIDs and the
lock held, run the following in a fresh checkout with the built provider
and generated checkpoint pins available.

```bash
make -j2 serving-native
for gpu in "$GPU0" "$GPU1"; do
    INKLEBERRY_TEST_GPU_UUID="$gpu" python3 -B tools/run_cuda_smoke.py "$CUDA_ROOT/lib64" /bin/true
done
timeout 12m python3 -Bu test/small_persistent/http_refill.py \
    .build/inkleberry-serve s2/lib/libinkleberry-small.so "$MODEL" \
    .build/small_checkpoint_pins.inc
```

The [test](../../../test/small_persistent/http_refill.py) launches
`MODEL PROVIDER 0 small` with an ephemeral API key, expected hashes,
`INKLEBERRY_SERVE_POLICY=throughput`, `INKLEBERRY_SERVE_REFILL=1` and
`INKLEBERRY_SERVE_PREFILL_SLICES=0`. Use a pair provider. The scheduler
requires batch capabilities and the selected lifecycle interface.
Small supports ticketed refill (ID6). Fixed batches still require ID5
and caller-driven slices require ID7. Default context is 8,192 tokens,
configurable up to 8,704 with separate 8,192 input and 512 output limits.

### One loopback run on core-1

* Four incomplete startup configurations failed before serving.
  An unauthenticated chat returned 401 with zero admissions.
* A 256-token SSE stream continued as a second prompt of 7,020 tokens
  entered slot 1. Metrics recorded one refill. The second request
  finished first, in 4.170 s including 54 ms queue time. Its first
  model output took 4.046 s. The longest client-observed gap between
  nonempty stream fragments was 281.72 ms.
* An isolated replay of the second prompt matched the message and
  usage. Disconnecting another stream cancelled it after one token.
  A subsequent short chat matched the initial message and usage.
  Six requests were admitted and retired. The server exited cleanly.

This checks the real scheduler, Keel transport and installed experimental
provider on a synthetic repeated-padding prompt. The text gap measures
client fragments over one stream. It cannot establish a tail percentile
or cover sustained overload, slow readers or device failure. The worker
still owns the full admission call. Keep this path opt-in.

Evidence on core-1 is under `$ROOT/p4-stride-1797702119111`, with
the separate host build under `host/`, launch script `http-run.sh`
and `http.qOLRQeEt/{http.log,http.err,SHA256SUMS}`. The verified host
binary hash was
`e8751d6cada37e12c0752f833acd7e6364091c8c1d6c6126c8ee2f0a12783907`.

## Mixed HTTP workload

Append `--mixed` to the loopback test command above. Driver
`7075ec33ee432620d30b0b98d98e9cd778a06361` runs the smoke sequence
first and retains one loaded worker. It sets the cohort wait to 100 ms
for this run so two barrier-synchronized clients can start together.
The default remains 2 ms. The same host, interval-2 provider, pins and
dual-GPU guard were used on core-1. Raw evidence is in
`$ROOT/p4-stride-1797702119111/http.atosPSDw`. The host, provider,
pins and test script passed SHA-256 verification.

| Scenario | Observed result |
|---|---|
| Two simultaneous 256-token streams | Both matched isolated content, reasoning and usage. The fast reader completed while the other reader paused 80 ms per text fragment. |
| Four extra requests with the same principal | All returned 429 with Retry-After of one second. None reached inference. |
| Three replacement disconnects | The client observed two active jobs and no response for 150 ms before closing the incoming connection. All three 7,020-token prompts retired cancelled with zero output. |
| Six short replacements after each disconnect | All 18 matched isolated replay. The three surviving streams also matched isolated execution. |
| Final replay and drain | 34 admissions, 34 matching terminal records, 22 refills including the smoke run, zero retained work or dropped observations. Both GPUs returned to idle. |

**Baseline before layer cancellation.** From client close to observed
retirement took 3.674, 3.697 and 3.696 seconds, including metrics polling.
The provider checks the incoming request before synchronous prompt
admission. Borrowed steps poll the surviving peer. Cancellation during
admission can therefore occupy a slot for most of the prompt. The follow-up below repeats this workload.

This single run covers per-principal pressure. The two-request limit
prevents this principal from filling the global queue. A paced reader
also does not establish that kernel socket buffers filled. No sustained
overload or endurance claim follows from this test.

## Cancelling an incoming prompt

Revision `6e4a47a516f3825842c768977fda2aa6d5607f66` lets the Small
pair worker poll the incoming request at each joined prompt layer
boundary. A borrowed decode finishes independently. The existing
abort path fences both devices and validates each layer's attention
and convolution positions before resetting the destination history.
An abort failure still poisons the worker. After a successful abort,
the caller retires the cancelled public ticket as usual. The native
slot has no new attachment.

The same mixed HTTP test on core-1 used the previous host binary,
checkpoint pins, two-layer interval and 100 ms cohort wait. Rebuild
the experimental provider with
`bash test/small_persistent/provider.sh resident s2 pair-interleave 2`
and repeat the guarded HTTP command above with `--mixed`.

| 7,020-token replacement | Previous retirement, ms | Layer cancellation, ms |
|---|---:|---:|
| First | 3,674 | 104 |
| Second | 3,697 | 102 |
| Third | 3,696 | 107 |

All three observations met the 500 ms cancellation target. Polling
every 100 ms limits timing resolution. This measures client close
to observed retirement and includes transport and scheduling time.
No cancelled replacement produced output. All three surviving streams
and 18 short replacements matched isolated execution. The run logged
34 matched admissions and retirements, 22 refills and no retained jobs.
The initial stream's longest observed text gap was 293.64 ms.

A separate installed C11 consumer checked both physical slots with
8,192-token inputs. Survivor callbacks cancelled the incoming request
at layer boundaries 1 and 25. Each cancellation produced zero tokens
and zero completed prompt rows. The next admission reused that slot,
rejected the stale ticket and matched eight replay tokens alongside
96 survivor tokens. The ordinary full-admission schedules measured
514.533 and 483.160 ms worst survivor gaps. One exceeded the separate
500 ms streaming target. Keep the two-layer interval opt-in.

Host protocol tests ran with address and undefined behavior sanitizers.
Both C11 and C++17 consumers compiled. The GPU run used C11 with
`./client-gcc "$MODEL" fixture panel0 --interleave 2` and the previous
pinned fixture. Core-1 scratch evidence is in
`$ROOT/p4-cancel-1797706823007` under `protocol.log`, `mixed/run.sh`,
`http.VT76p3TE/`, `native.sh`, `native.log` and `native.sha256`.
Provider SHA-256
`59f36569c7fe6707c03f261684814ef8c836414388cbbb544cbd38fbc4071dd4`.

## Sustained HTTP slot reuse

Driver `5ed9cfaffac65874221a3f808181c381737a0e6e` ran on core-1
with the same verified host and interval-2 provider as the layer
cancellation test. No serving or kernel changes. Under the same exclusive
two-GPU lock, visibility and idle checks, use the following command.

```bash
timeout 20m python3 -Bu test/small_persistent/http_refill.py \
    .build/inkleberry-serve s2/lib/libinkleberry-small.so "$MODEL" \
    .build/small_checkpoint_pins.inc --sustained
```

One loaded worker ran the mixed test with 32 reuse waves. Each wave
kept a 256-token stream alive, disconnected a 7,020-token replacement
during prefill, then submitted six short requests. All 32 surviving
streams and 192 short replacements matched isolated content and usage.
All 225 live refills succeeded, including the initial smoke refill.
The log review matched all 266 admitted IDs to terminal records.
There were 197 completions, 36 output limits and 33 cancellations
including the initial streaming disconnect. One unauthorized request
and four over-limit requests were rejected before admission.

All 32 cancelled prefills produced zero output. Observed client close
to retirement was 102 ms minimum, 105 ms median, 111 ms nearest-rank
p95 and 112 ms maximum with 100 ms metrics polling. No observation
drops or retained jobs remained at drain. Both GPUs returned to their
initial idle memory levels after clean shutdown.

| Drained worker resource | Range after warm-up |
|---|---:|
| Anonymous RSS | 594.74 MiB throughout |
| Total RSS including mapped pages | 373,132.20 MiB throughout |
| GPU 0 / GPU 1 process memory | 93,930 / 95,248 MiB throughout |
| Threads / file descriptors | 29 / 65 throughout |

The first and last idle snapshots were 290.29 seconds apart. The
driver skips two warm-up waves and compares medians of the first and
last five remaining snapshots. It flags anonymous RSS growth above
32 MiB and any median growth in per-GPU memory, threads, descriptors,
swap or Linux locked and pinned counters. All deltas were zero.
File-backed pages are recorded separately. Linux reported zero for
VmPin and VmLck, which cannot establish CUDA host pinning totals.
These idle snapshots cover repeated identical inputs. They cannot
establish transient device peaks or multi-hour stability.

Core-1 evidence is under `$ROOT/p4-cancel-1797706823007` in
`sustained-1797707705566/run.sh` and
`http.LkocQ2tL/{http.log,http.err,SHA256SUMS}`.

## Heterogeneous HTTP replay

On core-1, driver `31964b89529846d9bcb5830cdc7c8a7552db9f88`
used the same host, interval-2 provider and exclusive GPU reservation
as the sustained test. Repeat its command with `--varied` in place of
`--sustained`. The [fixtures](../../../test/small_persistent/http_varied.py)
pair a short creative or coding request with a longer repeated document
followed by a counting instruction. The test compares isolated greedy
outputs with concurrent responses. It measures execution consistency,
without grading the answers or requiring complete JSON at the output cap.

| Pair | Survivor input / output tokens | Document input / output tokens | Prefill / decode retirement (ms) | Worst survivor text gap (ms) |
|---|---:|---:|---:|---:|
| English prose | 32 / 192 | 1,043 / 96 | 108.75 / 108.98 | 292.94 |
| Hungarian prose | 38 / 256 | 2,713 / 128 | 107.63 / 105.83 | 347.07 |
| TypeScript and C | 29 / 320 | 5,525 / 160 | 111.25 / 108.14 | 472.24 |
| JSON | 28 / 384 | 7,415 / 192 | 107.47 / 105.92 | 482.26 |

* During prefill the document entered slot 1. Disconnects followed
  observations of two active requests by 250, 500, 850 and 1,250 ms.
  Each cancelled request accounted for its prompt and zero output.
* During decode the document started in slot 0. After its first text
  fragment the other stream started in slot 1. The client disconnected
  after reading 8, 24, 48 and 64 text fragments respectively. The
  server recorded 26, 26, 48 and 64 generated tokens. Both streamed
  channels matched prefixes of the isolated response.
* All eight surviving streams and eight full document replays matched
  their controls in content, reasoning, finish reason and usage.
  Per-slot counters confirmed 16 live refills across the eight schedules.
  Median observed cancellation was 107.82 ms with 100 ms polling.
  The four cases do not establish a general 500 ms streaming guarantee.
* Including smoke checks, all 40 admitted IDs had matching terminal
  records and completed cleanup. The process drained with zero retained
  jobs. Both GPUs returned to idle.

The first trial disconnected after 50 ms while the document was still
queued. The driver now checks actual input and generation counts as
well as slot reuse. The second trial exposed a 13,715-token JSON prompt
that exceeded the 8,192-token context. The final run retained that input
as an HTTP 400 control, confirmed rejection before inference, and used
410 JSON rows for the valid case.

Core-1 evidence under `$ROOT/p4-cancel-1797706823007` includes the
earlier trials `http.cilBACLf` and `http.O4s2uXA3`, the final launcher
`varied-1797712756424/run.sh` and the verified final logs and binary
manifest in `http.c1FcQY5K`.

## Eight-hour mixed HTTP endurance on core-1, 19–20 December 2026 UTC

Passed on two RTX PRO 6000 Blackwell Max-Q GPUs. Harness revision
`51e4ac18735d607cc54108dfd6cd4562ce2fafd1` reused the host and Small
provider binaries checked against `http.c1FcQY5K/SHA256SUMS`. From the
same lab root with the GPU reservation and model environment above, run

```sh
timeout --kill-after=120s 9h python3 -Bu "$run/http_refill.py" \
  host/.build/inkleberry-serve s2/lib/libinkleberry-small.so \
  "$MODEL" .build/small_checkpoint_pins.inc --endurance
```

The authenticated loopback server used opt-in throughput, refill, no
prefill slices and a 100 ms cohort wait. One process (PID 1824182)
alternated 92 mixed and 92 varied cycles over 28,830.201 seconds after
startup. The harness finished the active cycle at the deadline. Eleven
regular request bodies retained their first responses as cross-cycle
controls for content, reasoning, usage and finish reason.

| Observation | Result |
|---|---:|
| Admitted / retired / unique matching terminal records | 6,808 / 6,808 / 6,808 |
| Completed / output limit | 2,576 / 2,944 |
| Deliberate disconnects before / after HTTP 200 | 644 / 552 |
| Admitted over-context controls (400) | 92 |
| Pre-admission unauthorized (401) / saturated (429) | 184 / 368 |
| Live refills in slots 0 / 1 | 368 / 3,220 |
| Retained jobs or responses at drain / dropped observations | 0 / 0 |

All terminal records reported complete cleanup and zero close status.
Across 276 mixed replacement cancellations, observed retirement took
105 ms median, 111 ms p95 and 112 ms maximum with 100 ms polling.
Across 736 varied cases the largest text gap per surviving stream
had median 377.39 ms, p95 498.01 ms and maximum 528.26 ms.
30 cases exceeded 500 ms. This qualifies continuity and replay on
these workloads, without establishing a 500 ms service guarantee.

All 184 drained snapshots showed 93,930 and 95,248 MiB per process on
the two GPUs, 29 threads, 65 descriptors and zero swap. After excluding
two warm-ups per mode, the last five samples' median anonymous RSS
exceeded the first five by 12 KiB in each mode. Peak observed RSS was
373,143.57 MiB including file-backed weights. Shutdown exited cleanly
and GPU usage returned to 2 and 26 MiB.

Evidence on core-1 under
`$ROOT/p4-cancel-1797706823007/endurance-1797713668808` includes the
launcher, binary and harness hashes, HTTP logs, reconciliation script
and results. SHA-256 of `evidence.sha256` is
`f320e23cd0b0c4631d0c24ed86b5c8a6dcef24fce8002233c33e8d36d4f47a1f`.

### Accepted control and binary identity

The accepted scope is the preceding eight-hour run with the experimental
two-layer provider and caller-driven slices disabled. The
[binary manifest](evidence/SHA256SUMS) pins the executable, provider,
three component libraries, checkpoint manifest and harness. The
[log manifest](evidence/evidence.sha256) covers the original logs
and reconciliation tools. An independent [archive](evidence/control.sha256)
of the binaries and evidence was copied off core-1 and verified on the
controller. To verify an extracted copy, run from its root

```sh
shasum -a 256 -c endurance-1797713668808/SHA256SUMS
cd endurance-1797713668808
shasum -a 256 -c evidence.sha256
python3 -B reconcile.py | diff - reconciled.txt
```

The archive contains no model weights. Access to the original checkpoint
is still required to repeat inference.

See the [gateway and slot-order qualification](provider-gateway.md) for the next experiments.
