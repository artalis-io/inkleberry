# M1: reusable native batch executor

The qualified fixed-B2 greedy MMA AR path now has a reusable internal executor,
separate from benchmark switches, expected outputs, HTTP and scheduling policy.
It shares one loaded model and prepared session while owning private sequence
histories and row-contiguous activation scratch. The public provider and HTTP
server have not acquired batching support in this milestone.

## Executed qualification

Native source `43d788c973f516f76fc9c6515210b68569e505a8` was built and run on
core-1's RTX PRO 6000 Blackwell Max-Q, GPU
`GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`, driver 620.70.10,
CUDA 13.5.37 / sm_120a, unchanged stock 300 W power limit.
The model was `/data/models/safetensors/inkling-2-mini-c9d028302cd0`.
The [machine-readable receipt](native-batch-executor-2026-12-05.json) pins
model/tokenizer, sources, binaries, raw records and formal inputs.

| Final corpus | Cohorts | Member results | Singleton replays | Result |
| --- | ---: | ---: | ---: | --- |
| Short, eight requests | 24 | 40 | 4 | Exact frozen MMA outputs |
| Long, four requests | 12 | 20 | 2 | Exact frozen MMA outputs |

Every pair exercises normal/reversed physical slots, solo padding in either
slot, and independent cancellation of either member. Cancellation occurs after
four short tokens or 1,024 long tokens; the peer finishes with its exact reference
output. Complete long generations are JSON 3,411 tokens, copying 5,247, code 2,720
and extraction 3,733. Cancellation tests preserve the expected prefixes rather
than silently dropping output. After all scenarios for each pair, the native
consumer compares a released singleton replay with its pre-cohort singleton
output and fails on any changed token or length.

Expected answers never enter the executor. The offline validator compares the
consumer's outputs with the already-qualified frozen MMA corpus. Controller-side
reassessment independently reproduces all final summaries and checks raw hashes.
Initial source `b0f3185` also passed the full short/long schedule; those artifacts
remain retained. The final rerun includes the subsequent context-restoration
failure-path fix. Post-run source/binary checks match for all four runs.

Frozen references:

- Short: `/data/scratch/ifn-batch2-reference-20261203/mma-queue-isolation2-01`.
- Long: `/data/scratch/ifn-mma-long-width2-20261203-01`.

## Ownership and profiles

`src/engine/engine_batch.h` is private, not an installed ABI. A one-shot child
leases its prepared parent from creation through successful close. Conflicting
parent generation/destruction returns BUSY. Inputs explicitly name the matching
MMA profile and physical slot; mismatches and duplicate slots are rejected before
execution. Physical width remains two for solo/padded requests. Legacy requests
continue to use the released runner. MTP-enabled, graphed and prefix-enabled
parents are rejected; the executor never silently disables those features.

Memory planning counts resident model/session arenas once, two owned histories,
activation scratch, head storage and host bookkeeping. Additional-device budget
and available-memory/headroom checks precede device allocation. Totals describe
owned arenas, not exact vendor/driver workspace. Decode performs no owned device
allocation or free. Logical member completion retains all four device allocations
until close. A failed synchronization retains referenced resources and the parent
lease; a failed free remains recorded for retry without double-free. Failed
context restoration retains the original caller scope and restores it before
later cleanup. Failed device selection cannot trigger prefill or synchronization
on the caller's device.

Borrowed input/control/callback records remain alive and immutable until
successful close, including after a failed run. No callback occurs after run
returns. Accepted-run results may then be inspected, but they do not authorize
resource reuse. Validation/BUSY rejection leaves result storage untouched.
Future provider integration must retain request attachments across this boundary.

Canonical layout helpers now live in the engine, with compatibility includes for
the historical qualification harness. Existing shared forward phases and CUDA
launches supply numerical computation. The first-token prefill handoff reuses the
released runtime under the already-owned session lease. CUDA kernels, goldens,
public ABI, Keel and serving defaults are unchanged.

## Failure tests and formal extension

Real-owner CPU tests cover explicit profiles, bounded/overflow-safe planning,
host allocation failure, every partial device allocation, cancellation before
prefill and during decode, peer continuation, first-token EOS, callback reentry,
ordinary execution failure, synchronization/free failure, retained context
restoration, failed device selection and idempotent close. Linux ASan/UBSan tests
passed against the final native implementation. Receipt tests reject changed
tokens/profile/slots/statuses, incomplete schedules and failed or changed runs.
CPU doubles establish ownership/control flow, not GPU arithmetic.

The existing retirement verification runner now checks one additional bounded
TLA+ model, `formal/retirement/Cohort.tla`, using the existing pinned TLC artifact
and retirement guard data. Its safe model passes (62 distinct states); the
deliberate early-free mutation fails `NoEarlyFree` (43 states), and the cleanup
recovery witness is reached (25 states). Source maps and model/runner/tool hashes
are retained in the receipt. This is an abstract two-lane retirement safety model,
not machine-checked equivalence of arbitrary C/CUDA execution. No new Lean model
or parallel verification framework was introduced. Request attachment,
HTTP/ring composition and dynamic slot-reuse proofs remain M2–M4 work.

Host, installed-contract/consumer, lint, reference-free and extracted package
checks passed. The native source commit passed all 20 reported Linux/Windows/sanitizer/formal
CI checks; the final evidence/test-only commit is checked separately.

## Reproduce

```sh
make -j4 batch-executor-check
python3 tools/run_batch_executor.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_SHORT_B2" --out "$NEW_SHORT_OUTPUT"
python3 tools/run_batch_executor.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_LONG_B2" --long-output --out "$NEW_LONG_OUTPUT"
IFN_TLA_JAR=/path/to/pinned/tla2tools.jar \
  IFN_JAVA=/path/to/java IFN_FORMAL_OUTPUT=/new/formal-output \
  make formal-cohort-check
```

Runners require an explicitly selected idle GPU, no resident compute processes,
at least 32 GiB free memory and the existing serialized GPU lock. Source/model/raw
hashes are pinned. No forced native timeout or kill is used. Raw artifacts and
both source archives remain under `/data/scratch/ifn-m1-executor-20261205` and
`/Users/mark/artalis.io/data/ifn-m1-executor-2026-12-05`.

This is integration/correctness evidence, not a new speedup claim. The native
optimization campaign remains frozen. New TTFT/ITL/throughput measurements and
end-to-end singleton performance gates belong to subsequent provider/serving
qualification before promotion. Maximum reserved-context occupancy, other GPUs,
sampling, wider cohorts, graphs and speculation are not qualified through this
new executor by these runs. Their previous prototype evidence remains preserved.

Next: [M2 provider integration](../design/batch-product-integration.md), with an
additive discovered ABI, retained request attachments, typed capability/profile
discovery, cancellation/results/cleanup and installed C/C++ consumers. No automatic
deployment or serving-default change is part of M1.


vLLM was idle before reservation (running/waiting request metrics both zero).
It was stopped only through hsctl job `hs-job-service-stop-357d0085` and restored
through `hs-job-service-start-ec1cd2ed`. Before handoff, `/health` returned HTTP
200, the unit was active/running and `NRestarts=0`. No direct systemd mutations,
forced kills, gateway changes, driver installs or power/clock changes occurred.

The closeout commit adds evidence, a retention assertion, source-map/report hashes
and input-lifetime comment clarification. Executable production code is unchanged
from the pinned final native revision above.
