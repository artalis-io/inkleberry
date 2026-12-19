# Experimental Small provider with two independent requests

Source `3cc965ae6c882787795417039d39d322a1e574e7`. The optional Linux
provider now exposes the existing batch and refill tables through
`ifn_infer_get_api`. The only exported function remains the API getter.
The installed [singleton](streaming-provider.md) is the default build.

| Build argument | Prepared histories | Scoring | Optional tables |
|---|---:|---|---|
| omitted or `singleton` | 1 | Original | None |
| `pair` | 2 | Last prompt | Batch v1 and refill v1 |
| `pair-aging` | 2 | [Score aging](queue-aging.md) | Batch v1 and refill v1 |

Select exactly one build per process. Pin its artifact hash. Scoring is a
build choice and does not change the execution profile. Both pair variants
reserve two KV, convolution and attention scratch allocations plus four
32 MiB pinned staging slots at session preparation. The checkpoint,
resident weights, expert caches and prompt workspaces are shared. The
child charges its own host allocation with allocator overhead and adds
zero device bytes. Nonzero additional free-device headroom requests
are unsupported. The input and generation caps remain 8,192 and 512
tokens per request within the session's configured context.

## Using the installed interface

1. Prepare one Small session and create ordinary greedy requests. Query
   extensions 3 and 6 and check capabilities. Use the same Small profile
   for singleton and paired execution.
2. Create and prepare one child with one or two distinct request handles.
   It holds exclusive use of the session. A one-shot run and a refill
   lifecycle are mutually exclusive.
3. For refill, call begin, save the tickets, then step and check individual
   request results. A cancellation or terminal callback affects only its
   own request. Retire a terminal ticket before closing that request.
4. Admit into an empty slot and keep the new ticket. A stale generation
   cannot retire its replacement. A nonzero ticket on an admission error
   still means the child owns the attachment. Close the child to drain it.
5. On a device fault, outstanding requests fail and prior terminal results
   stay immutable. Failed cleanup retains attachments. Retry close and
   replace the poisoned process. Never dispatch new work to that session.

**Admission is synchronous.** The owner processes the complete incoming
prompt before returning. During that time the peer cannot decode and a
cancellation can wait for the in-flight forward. The provider does not
advertise bounded prefill, HTTP scheduling or simultaneous GPU owners.
The [native queue experiment](queue-aging.md) interleaves peer steps at
layer boundaries and measures a different execution schedule.

## Reproduction

Use the [8K reservation](pinned-generation.md#reproduction) on core-1
with the same checkpoint and six OpenMP threads. Use fresh output
directories for each build. The protocol checks require no GPU.

```bash
set -euo pipefail
p=test/small_persistent
for cc in gcc clang; do CC=$cc bash "$p/protocol.sh"; done
bash "$p/build.sh" resident boundaries
for variant in pair pair-aging; do
    bash "$p/provider.sh" resident "$variant" "$variant"
    bash "$p/qualify-provider.sh" resident "$variant" "results-$variant" pair
done
```

The commands exercise both consumers per variant. The final rerun below
used the same installed consumer binaries with the library path selected
per process and verified by ldd. It ran C and C++ on pair and C on
pair-aging. The fixture contains H1, C0 and H3 from the pinned 8K scalar
archive. In each slot order cancel one request at 130 tokens, advance its
peer, retire, admit the third prompt, reject the obsolete ticket and
finish both remaining requests. Each order checks 530 output IDs.
A separate one-shot run checks unequal budgets of seven and three.
Then run the singleton checks in the same process, including two full
512-token replays, cancellation, callbacks, UTF-8 chat and stop strings.

## Results

All three final consumers passed, including 3,210 token comparisons on
the batch path. Rates count 258 delivered tokens across the first 129
two-lane steps after both prompts. Refill measures the admission call
including the first callback. Both metrics are single observations per
slot and client. These checks do not establish an aging speedup.

| Library and client | Replaced slot | Aggregate tok/s | Refill s |
|---|---:|---:|---:|
| pair C11 | 0 | 32.98 | 5.488 |
| pair C11 | 1 | 34.83 | 5.460 |
| pair C++17 | 0 | 33.90 | 5.438 |
| pair C++17 | 1 | 34.26 | 5.532 |
| pair-aging C11 | 0 | 37.00 | 5.541 |
| pair-aging C11 | 1 | 37.65 | 5.518 |

GCC and Clang host protocol schedules passed ASan and UBSan including
failed admission, failed close and immutable peer completion. The native
boundary probe passed 12 exact interruption replays. The initial local
parallel suite timed out in the installed HTTP equal-deadline test.
The complete serial check, Small admission, install and install-contract
rerun passed unchanged. Audit, lint and ShellCheck passed. No hosted CI,
CUDA sanitizer or production rollout is claimed.

Evidence under `$ROOT/p4-provider-1797699183481` on core-1 includes
`rerun.sh`, per-client logs and SHA-256 manifests, `native.csv` and
`qualification/boundaries.log`. Both GPUs returned to idle. Service
states were unchanged.

| Artifact | SHA-256 |
|---|---|
| pair library | `261e17e6d583f0ae29661f338c667b14ad3320574a237f2722f7d151614fbe4b` |
| pair-aging library | `0cf83207dfb540e99a6e33006c3436873dab74a14fcaac7a8a4e6071d5da3a28` |
| panel | `d4ee69054364a159a018cd616987c989c1c211b0566143b751f3004e5cbc4b40` |

The next gate is to bound the survivor pause during refill while preserving
independent callbacks, cancellation and ownership of both histories.
