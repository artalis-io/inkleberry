# Streaming filter lifecycle verification

The stream has one owning caller. Synchronous callbacks execute while `busy` is
set; reentry is rejected rather than being another concurrent owner. Terminal
reason, sticky decoding error, input kind, pending stop/Unicode bytes and byte
counts are independent dimensions. LENGTH and CANCELLED finish flush unmatched
prefixes and incomplete Unicode by configured policy. Reset discards pending
state, retains configuration/allocation and starts fresh counters. Finish after a
terminal outcome preserves its disposition and emits nothing further.

## Reproduction and evidence

```sh
make formal-stream-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java IFN_TLA_JAR=/path/to/tla2tools.jar \
  IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-stream-check
```

The shared pinned proof tools are in `formal/cancellation/tools.json`. The runner
writes raw logs and a machine-readable summary to a fresh output directory.
Ordinary checks, HTTP ASan/UBSan and TSan run the real C/negative tests without
Java or Lean. CI additionally runs both proofs. Source packages retain the checks.

- **420 guard inputs:** all seven terminal reasons, busy/not busy, three input
  kinds, sticky-error presence and five public actions. Private injection supplies
  exhaustive guard states (including defensive combinations); actual public
  functions supply decisions. An independent Python/Lean rule checks precedence,
  terminal preservation, reset state and counts. Removing a row must fail coverage.
- **72 public-entry partition cases:** nine selected stop/Unicode/reset inputs,
  four chunk sizes, LENGTH/CANCELLED finish, duplicate finish and post-terminal
  push. Actual output bytes, replacement counts and dispositions are exported.
  They include overlapping stops, split emoji, incomplete Unicode replacement,
  and reset discarding both stop prefixes and incomplete codepoints.
- **Existing coverage reused:** all 90 independent Unicode/leftmost-stop fixtures
  still run through the existing driver. The existing partition fuzzer remains
  the broad byte-level regression; this model does not replace it.
- **Real callback/error schedules:** callbacks reject push/finish/reset/info/destroy
  reentry; callback stop accounts the consumed chunk and preserves its finish;
  strict Unicode errors stay sticky until reset; byte-counter exhaustion fails
  without wrapping or invoking the callback.
- **Lean:** complete exported domains and independent status, reason, reset,
  partition-byte and finish-once propositions. Proof dependencies are printed and
  checked. These are finite lifecycle/selected-byte proofs, not a proof of every
  possible Unicode string or tokenizer protocol.
- **TLC:** separate Unicode finalization, prefix filtering, counter publication,
  callback entry/return, sealing, repeated finish and generation reset/probe.
  Reentrant reset cannot take ownership; terminal error/callback reasons persist;
  produced-byte counts match callback consumption; the next generation carries no
  old bytes. Correct bounded scenarios check safety and conditional progress;
  buggy reentry/reset/seal/count cases fail named invariants with ordered traces.
- **Compiled C negatives:** bypassed BUSY reset, ignored sticky errors, reopened
  terminal finish, missing metadata reset and missing pending-byte reset must
  execute exports and fail their named independent oracle. Crashes, timeouts or
  compiler failures do not count as detection.

## Mapping, assumptions and review

`formal/stream/source-map.json` pins whole canonical source and contracts. A source
change requires manual mapping/model review; generation cannot refresh hashes.
TLA abstracts retained unmatched prefixes/partial Unicode rather than enumerating
all decoder bytes. C/Lean partition observations and the independent byte oracle
supply that separate bridge. It is not a full C/compiler or GPU proof. Progress
assumes the owning caller continues and synchronous callbacks return. Unsupported
multi-threaded access, token-protocol classification and transport delivery are
separate contracts. Produced-byte counts are not network-delivery receipts.

Five-question self-review: repeated finish cannot duplicate output or resurrect
terminal state; unknown finish arguments and input-kind mismatches preserve state;
reset/error/callback paths retain their documented ownership and disposition;
models distinguish buffers, counters and terminal state and mutants fail intended
properties; no duplicate runtime policy or owner was introduced. No production
source, ABI, kernels, Keel or numerical defaults changed.
