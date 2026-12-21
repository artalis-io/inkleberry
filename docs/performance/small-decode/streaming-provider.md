# Experimental Small provider · P2

18 December 2026, core-1, two RTX PRO 6000 Blackwell Max-Q devices,
CUDA 13.5.37, Linux x86-64. The [P1 executor](persistent-worker.md)
now has an opt-in provider for the [existing v1 ABI](../../inference-abi.md).
Mini remains the default. No server, gateway, scheduler or production
installation changed.

## Embedding

Load `libinkleberry-small.so` from its own directory, keep the three
companion DSOs together, and resolve `ifn_infer_get_api` on that handle.
Do not mix handles across providers. Use one process per reserved pair.
The build selects the accelerated Small contract on sm_120a. The original
NVFP4/MXFP8 checkpoint and FP32 control builds remain unchanged.

1. Negotiate ABI 1.1 and inspect `backend_info`. Initialize each config
   with `IFN_INFER_INIT` and `defaults`. Check the resolved GPU pair
   against the reservation. The default `0,1` means the ordered visible
   devices. Set the comma-separated pair of GPU UUIDs instead to demand
   those exact devices. The build requires exactly two visible devices.
2. Load an `inkling-safetensors` directory. Load verifies all 28 pinned
   files. The model fingerprint hashes their concatenated lowercase SHA-256
   hex digests in manifest order. The pinned tokenizer and template hashes
   match the qualified byte-level tokenizer and chat renderer. The native
   runtime uses no Python.
3. Plan the session before preparing. The aggregate device ceiling includes
   both vendor reserves. The fixed per-device checks remain in the private
   executor. Mapped bytes are separate from host ownership. The base ABI
   cannot express asymmetric overrides. A typed extension is deferred.
   Prepare exercises prompt and decode before readiness. Larger shapes can
   still trigger lazy allocation. Failed preparation requires close.
4. Admit one greedy run at a time with at most 8,192 input and 512 output
   tokens, subject to the configured total context. Tokens, raw text and
   text chat use the existing encoder, event and stop pipeline. Token input
   requires token or discard output. Capture only committed events and copy
   borrowed spans before returning. Prefix reuse, vision, sampling beyond
   greedy, tools, speculative decoding and batching are unsupported.
5. Cancel through the live request handle. Keep callbacks bounded.
   Never close a handle concurrently with arbitrary calls. On a device
   error stop dispatching, retain parents during failed close and replace
   the worker process. Never automatically replay partially emitted text.

## Interruption and retirement

The shared cancellation CAS and terminal seal retain the existing ABI
semantics. The Small worker polls at dispatch, before every layer and at
token boundaries. At layer entry the previous layer has joined both
expert stripes. Cancellation waits for both devices. For each attention
cursor and both convolution cursors, layers before the split must be at
start plus window length and the rest at start. Only a verified split
permits logical invalidation. The worker preserves immutable expert slots.
An unexpected cursor, stream failure or incomplete drain poisons execution.

Successful requests retire before terminal publication. Discarding an
unpublished token never retracts an earlier callback. An accepted cancel
cannot become normal success. Failed retirement takes precedence.
A poisoned or uncertain worker cannot relinquish its process admission
slot to a replacement in the same process. Existing formal models cover
the shared protocol within their prior scope. They do not prove CUDA
memory safety or hardware recovery.

## Reproduce

Use the P1 environment variables for the model, HELD fixture, UUIDs, lock
and CUDA toolkit. Use a fresh checkout with an exclusive idle reservation.
The installer here stages a research artifact outside the ordinary package.

```bash
CC=gcc bash test/small_persistent/protocol.sh
CC=clang bash test/small_persistent/protocol.sh
bash test/small_persistent/build.sh qualified
bash test/small_persistent/build.sh qualified boundaries
bash test/small_persistent/provider.sh qualified install
bash test/small_persistent/qualify-provider.sh qualified install panel
```

The last script consolidates the individual guarded commands used in
the lab. It runs each program in a new process. No service is stopped.
The 300 ms and 4,800 ms requests sample prefill on this machine. Their
elapsed delays alone cannot establish the layer of interruption.
The separate boundary program selects exact layers without timing.

## Evidence

- All 12 native interruption schedules passed. Each stopped immediately
  before layer 0, 11, 23, 24, 36 or 47 in either a 33-token prefill or a
  following scalar decode. Each subsequent four-output probe matched the
  full clean logit digest.
- The initial installed C11 client matched both 512-token oracle streams,
  before and after the interruption panel. It also checked EOS, callback
  STOP, CANCEL and invalid actions, pre-cancel, cancellation on the final
  token, one-shot reuse, BUSY reentry, discard and stop-string suppression.
  Chat returned “Hello from Budapest!” and a stop spanning tokens withheld
  “from Budapest”. The final build adds close and budget guards.
- Linux GCC and Clang ASan/UBSan schedules passed with a CPU worker double,
  including stale cancellation, input ownership, capability rejection,
  exact budget and prompt boundaries, a failed drain overriding cancellation,
  poisoning, retained parents and close retry.
- macOS host, Small admission, installed consumer, lint and contract checks
  passed, including 90 Unicode and stop cases. The new Linux CPU schedule
  is wired into CI. Hosted CI and a fresh Mini GPU benchmark are pending.
- Extracted source, C/C++ embedding and runtime archives passed
  `make -j4 release-check`. This gate covers the ordinary distribution.
  The Small DSO is separately staged and remains outside the release.
  No version, public header or model kernel changed.

The initial checks caught a stale amalgamation, outdated formal source
mappings and an ASan link against an unused Mini batch table. Regenerating
the amalgamation, reviewing the affected transitions and compiling only
the batch profile lookup translation unit separately resolved these.
The provider, protocol test and shared request path run under ASan and
UBSan. The Mini batch translation unit is outside that instrumentation.
- `make formal-cancel-check` passed using Lean 4.19.0 and pinned TLC
  1.7.4. Six theorems had no axiom dependencies. Removing a C decision
  row failed as expected. All seven TLC configurations produced the
  expected outcomes, including the deliberately incorrect CAS and the
  accepted, late and retry witnesses. The C driver exercises the shared
  seal. The installed clients exercise the new executor composition.

## Measurement method

The reference stream uses Held-plain prompt 0, with 8,192 prompt IDs
and 512 generated IDs. The client checks every ID against the P1 oracle.
Decode rate divides 511 by elapsed time from the first to the last raw
callback. It includes consumer checks. First-token latency begins at
request run entry. The discard path counts committed tokens but does
not sample callbacks, so only its total elapsed time is comparable.
It runs immediately after the repeated stream with a different cache
history. Subtracting these totals would overstate callback overhead.

The shared library SHA-256 is
`a0aa60c3fe0899b9876609ceab163003c17f5409f3b5315be1c4165b0b5da55c`.
The only exported provider function is `ifn_infer_get_api`.
Fixture SHA-256 is
`e865a56e70b55e898eb179cbe5b2355c54fb5b764332a5876a62c697600618a0`.
The raw logs live under
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400/p2-1797631168476`
on core-1. Compare `finalc.log`, `finalcpp.log`, `boundaries.log` and
`host3.log`. The earlier `live.log` corresponds to the initial C client.

| Measurement | C11 | C++17 |
| --- | ---: | ---: |
| Checkpoint load (s) | 96.431 | 93.787 |
| Prepare (s) | 1.559 | 1.497 |
| First TTFT (s) | 11.863 | 12.236 |
| First stream (tok/s) | 42.382 | 42.401 |
| Replay TTFT (s) | 10.164 | 10.141 |
| Replay stream (tok/s) | 43.460 | 43.421 |
| Discard total (s) | 18.503 | 18.464 |
| Cancel to return at 300 ms (ms) | 83.834 | 73.574 |
| Cancel to return at 4,800 ms (ms) | 224.043 | 1.265 |
| Cancel during held callback (ms) | 20.097 | 20.103 |

Each final client passed 22 requests, including eight successful recovery
probes. All four 512-token callback streams matched the oracle. The held
callback intentionally slept 20 ms after the other thread cancelled it.
Neither client emitted a subsequent event. Both timed prefill cancellations
in each run emitted nothing. Cancel-to-return includes the remainder of
the current layer and retirement. The spread reflects where cancellation
landed. These are individual observations, not a latency guarantee.
A stuck driver or consumer can still block safe reuse.

Both GPUs returned to the original 2 and 26 MiB idle readings. Services
were left as found. Before deployment the next gate is process-level
containment and tested replacement after device faults. Multi-request
scheduling, HTTP and gateway integration remain separate milestones.
