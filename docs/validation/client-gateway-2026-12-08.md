# Client and gateway integration qualification — 7–8 December 2026

The unreleased integration candidate passes exact native HTTP prompt-count parity
and the pinned real-Pi smoke suite on one RTX PRO 6000 Blackwell. This is separate
from the published v0.2.0 release and from production batched-speculation work.
The [machine-readable receipt](client-gateway-2026-12-08.json) pins runtime source,
qualifier source, binaries, model configuration and external evidence hashes.

## Executed

- Full local `make check`; 47 real-socket HTTP cases, including count validation,
  authorization, tools, oversized-context counts and counting during generation.
- Canonical CPU chat/raw parity, exact mapped-byte checksum refusal, and concurrent
  loop/worker encodes using independent scratch handles.
- The 47 HTTP cases and CPU counter/concurrency tests under LLVM 22 ASan/UBSan.
- Five public-example stream/retry/budget tests; three external gateway-source
  selection tests; two native-parity grader tests, including wrong-usage rejection.
- Linux native build: `make -j16 serving-native infer-shared` from the pinned
  source archive, without changing kernels, quantization or Keel.
- Real Mini tokenizer CPU consumer on core, then packaged native serving with
  tools enabled, AR profile and 8,192-token context.
- Five exact native count/generation cases: counts **18, 66, 97, 16, 137** for
  ordinary text, named/multi-role Unicode/literal-marker text, tool declaration,
  disabled tools, and matched tool-result history respectively.
- Ten count calls while streaming 128 generated tokens: text and full usage match
  the undisturbed deterministic baseline. No generation-side scratch is borrowed.
- A **50,016-token** prompt is counted in full beyond the 8,192-token reservation.
  Anonymous counting against the keyed server returns HTTP 401.
- Real Pi **0.73.1**, 12 requests: repair, reopen, search-and-edit and
  cancellation/recovery all pass. The server records one native cancellation;
  the recovery answer passes its oracle. Runtime: approximately 17.45 seconds
  through the qualification SSH-exec relay, not a serving-throughput benchmark.
- The deployed HS gateway's actual `count_prompt` function consumes three real
  HTTP count responses against the CPU fixture. Source checksum is pinned; the
  gateway daemon and its configuration are unchanged.

## Placement and reproduction

Public examples are in `examples/http/`; native input composition is in
`apps/serve/serve_tokenizer.*`; the HTTP layer receives generic callbacks only.
Qualification controllers stay in `tools/`, regression schedules in `test/`,
and operating recipes in [the operations guide](../serving-operations.md).
The [integration design](../design/client-gateway-integration.md) keeps production
speculation promotion inside the executor/provider, separate from these clients.

Use the commands in [the tool guide](../../tools/README.md) with an explicitly
started, isolated packaged server and external model/key paths. The actual native
run reused `server_launch` from `tools/qualify_long_tools.py`, the existing idle-GPU
guard, and `tools/pi/ssh_relay.py`. vLLM pause/restore uses `hsctl` only.
Fresh Pi dependencies use the checked-in lockfile, `npm ci --ignore-scripts`,
and an external directory; the previous dependency tree remains unchanged.

The final controller restored vLLM through `hsctl`; health returned **HTTP 200**,
with `ActiveState=active`, `SubState=running`, and `NRestarts=0`. Both temporary
Mini serving and the qualification relay were stopped; ephemeral keys were removed.

## Failures and limits

The first attempt could not use SSH TCP forwarding; the SSH policy was preserved.
The second used positional mode, which had not enabled the service tool adapter.
The third passed native counts but found an incomplete old Pi dependency tree
before any model request. All failed receipts remain preserved; only the fresh
packaged/locked-client run qualifies the combined path.

The default Apple sanitizer runtime hangs before `main` in its initialization
spin lock on this macOS installation. Its full wrapper failed; LLVM 22 targeted
ASan/UBSan tests passed. No system toolchain was installed or changed.

The deployed gateway does not forward backend credentials, whereas packaged
serving requires a key. That explicit trust-boundary choice is unresolved; this
PR does not silently disable authentication. The gateway also omits `tool_choice`
from count requests, so it can overcount a generation using `none`; the direct
Inkleberry endpoint counts that setting correctly. Production gateway deployment,
custom templates, broad model-quality acceptance, a new endurance run and
production batched-speculative serving are not established by this receipt.
