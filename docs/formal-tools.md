# Tool framing and finalization verification

The fifteenth host verification scope covers the Inkling tool adapter and its
serialized caller contract. No runtime, ABI, CUDA, Keel or numerical policy changes
are included. The server returns tool calls; it does not execute them.

## Boundaries

`formal/tools/source-map.json` pins the reviewed adapter, public headers, HTTP
caller, yyjson and tool protocol guide. Any edit requires explicit mapping review;
the runner never updates source hashes. `test/formal_tools.c` uses the public
v-table for all operations. Private field injection is confined to exhaustive
scalar guard/fragment/identity boundaries; those combinations are defensive test
inputs, not claims that every combination is reachable through normal calls.

The TLA+ model keeps grammar, pending output, validation, native termination,
finish acceptance and final delivery separate. It explores two calls, two chunks
per section, history collision/no collision, capacity exhaustion, malformed JSON,
header/body truncation and native output limit. Rejected pending operations leave
the adapter state unchanged. JSON validity is abstracted; actual parsing is tested
by the existing malformed/duplicate-key/truncation corpus.

A successful text output-limit `finish` can queue pending text. The HTTP caller
must drain `next` again before final delivery. `message` has a documented caller
precondition: successful finish followed by drained output. It does not itself
enforce that precondition. Native reasons and generation identity must remain
truthful and consistent throughout a turn. Already streamed valid call fragments
cannot be retracted when a later call fails; only a successfully terminated turn
is a complete tool-call result.

## Checks

- Lean checks all 1,152 push/finish guard combinations and post-states, 63 selected
  fragment boundaries and 48 call-ID/history boundaries from the compiled C
  adapter. Eighteen batches of 64 preserve full coverage without Linux stack
  overflow. Removing a decision row must fail the coverage theorem.
- Six finite theorems use no axioms; three general arithmetic theorems use only
  Lean's `propext` and `Quot.sound`. They establish candidate capacity, bounded
  fragment advancement and the worst-case escaped fragment frame bound.
- TLA+ checks safety and conditional progress in ten positive configurations,
  rejects five named faulty models and proves reachability with five witnesses.
  Negative runs require TLC exit 12, the named invariant and ordered trace events.
- Seven independently compiled C mutations must build and export successfully,
  then fail named Python oracles: pending push, pending finish, incomplete call,
  bad EOS, premature fragment drain, history ID collision and split UTF-8. A
  compiler error, crash or timeout is not accepted as mutation detection.
- A public two-call Unicode schedule reassembles streamed JSON arguments and
  compares them byte-for-byte with the collected message. Existing protocol tests
  cover malformed calls, every truncated prefix, literal control markers, history,
  hidden reasoning, OOM and partial UTF-8 output-limit text.

## Run

```sh
make formal-tools-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-tools-check
```

Proof tools reuse `formal/cancellation/tools.json`; versions and TLC checksum are
verified. The output directory must be new. It retains raw logs and a JSON report.
The checked-in receipt is
[`validation/formal-tools-2026-12-02.json`](validation/formal-tools-2026-12-02.json).
Host checks, HTTP ASan/UBSan and TSan run the executable oracle; the mandatory
lifecycle CI job also runs Lean/TLC. Source packages retain the model and tests.

## Assumptions and review

This is one-owner protocol verification. It assumes valid turn lifetime, injected
codec/allocator contracts, immutable request bytes after create, a constant
conversation generation and serialized calls. Progress additionally assumes the
caller keeps draining and native/callback operations return. It is not a proof of
the entire JSON parser, arbitrary Unicode inputs, transport concurrency, model
quality or GPU performance. Those retain their separate tests and qualification.

Five-question self-review:

1. **Observable invariant?** No pending input/finish acceptance, successful final
   delivery only after validation and drain, lossless ordered fragments and
   collision-free stable IDs.
2. **Actual boundary?** Adapter v-table calls and HTTP drain/finish/delivery order;
   no invented per-field thread interleavings.
3. **Vacuity?** Complete independent Lean domains, missing-row rejection, positive
   temporal witnesses and an actual public Unicode multi-call schedule.
4. **Fault sensitivity?** Named model mutations plus successfully executed C
   mutations, independently judged from raw JSON bytes and outcomes.
5. **Overclaim?** Bounded temporal grammar, selected byte boundaries and explicit
   caller obligations; no claim of general parser or native inference correctness.
