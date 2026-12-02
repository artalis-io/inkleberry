# Allocator-budget reservation and rollback verification

`ifn_infer_local_budget_allocate` checks payload-plus-header overflow before
reserving a charge with a weak CAS. A successful CAS reserves capacity before the
upstream allocator is called. A blocked upstream call therefore still consumes
budget. On upstream failure, the exact charge is refunded. A successful allocation
retains its charge until upstream deallocation returns; releasing `NULL` changes
nothing. Nested allocators each reserve their own header-inclusive extent.

These are requested allocation extents, not a hard bound on RSS, allocator arena
metadata or an upstream allocator's private over-allocation. Scalar accounting
uses relaxed atomics; publication and lifetime of the returned pointer require
the caller's synchronization. No additional fences or runtime changes are needed.

## Reproduction

```sh
make formal-budget-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java IFN_TLA_JAR=/path/to/tla2tools.jar \
  IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-budget-check
```

Proof tools reuse `formal/cancellation/tools.json` pins. Ordinary host and HTTP
ASan/UBSan/TSan checks run the C schedules, source guard and compiled mutations
without Java/Lean. CI additionally runs both proofs. Source packages retain the
same checks and the reference-free build requires no historical oracle.

## Evidence boundaries

- **Actual C:** the driver includes canonical `src/infer/infer.c`. It exports the
  complete 140-case domain (seven payload boundaries, four starting balances,
  five limits), including zero payload, exact fit, invalid starting balance and
  size/counter maxima. The upstream allocator deliberately fails each guard case;
  observations record whether it was called, its full charge, rollback and NULL
  release behavior. Two successful exports check upstream-free-before-refund.
- **Platform extents:** the export reports the actual private header and SIZE_MAX.
  The Python oracle checks numeric decisions using that actual extent. The Lean
  table uses normalized case identifiers and proves the same observed relation
  for each reviewed 64-bit header extent (8/16/32 bytes). This permits the normal
  Clang/GCC/Linux ABI differences without pretending a header size is universal.
  It is not evidence that every ABI has run locally; unknown extents fail closed.
- **Seven real schedules:** competing CAS reservations with one forced spurious
  failure per actor; blocked allocation success/failure; blocked deallocation;
  nested success; parent-limit rejection; and root allocation failure. Two actors
  read the same initial balance before the CAS barrier; one may own the only
  available charge. After join and release, retry succeeds and balances reach zero.
  All blocking test hooks have bounded waits; production allocators are unchanged.
- **Lean:** full exported coverage, independent admission, reserve-before-upstream,
  failed-allocation rollback/NULL behavior, deallocation ordering, general bound
  arithmetic and exact subtraction. Five finite proofs have no axioms; the general
  arithmetic proofs report standard Lean `propext`/`Quot.sound` dependencies. A
  deleted row must fail the intended coverage theorem.
- **TLC:** two/three actors and one/two allocator levels; snapshot reads, CAS,
  retries, pending allocation, failure, physical deallocation and refunds are
  separate actions. Accounting equals outstanding reservations, remains within
  each limit, and covers upstream allocations until freed. Correct configurations
  complete safety and conditional progress checks. Broken CAS/header/rollback/free
  ordering produces named ordered counterexamples. Witnesses require pending
  reservation, retry, nested rollback and deallocation.
- **Five compiled negative variants:** unchecked addition, omitted header, missing
  failure refund, early free refund, and rejection of a permitted spurious CAS
  failure. Each must compile, execute and fail its named independent oracle. The
  no-retry variant runs the real two-actor schedule. Guard variants use a failing
  allocator; success fixtures provide extra backing storage so broken header
  accounting cannot turn a crash into supposed oracle detection.

## Assumptions and review

Whole reviewed production/contract files are pinned in
`formal/budget/source-map.json`. Regeneration does not update those hashes.
A source edit requires manual mapping/model review. The scalar proof does not
establish pointer publication, native CUDA allocation behavior, GPU memory bounds,
or inference performance/quality. Budget/allocator owners outlive their charges;
only valid owned pointers are freed exactly once. Arbitrary pointers, double free,
allocator cycles and destruction with live allocations violate the API contract.
There is no wait-free claim: progress assumes returning upstream calls, valid
client release, fair actors and eventually successful non-spurious CAS attempts.
TLC bounds spurious failures to one per actor; C explicitly forces those failures.

Self-review: concurrent reservations cannot lose a charge; overflow and invalid
balances reject before upstream work; failure and NULL paths cannot double-refund;
pending upstream allocation/deallocation retains capacity; nested failure unwinds
both ledgers; proof domains and atomic boundaries match actual C observations and
negative variants execute their named faults. No duplicate runtime budget owner,
production code, ABI, kernels, Keel or numerical policy was introduced.
