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

The [borrowed step](../../../test/small_persistent/borrow.h) is shared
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
