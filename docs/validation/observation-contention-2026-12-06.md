# Observation admission contention — 6 December 2026

## Failure and diagnosis

The mixed-cohort campaign on source
`6acfff2c70c1a2d53f134019ee7bd11b66d25362` stopped before eight hours:
`ifn_http_observation_dropped_total` became nonzero. Its last progress checkpoint
recorded 1,121 episodes and 15,841.68 measured seconds. The incomplete run is not
a passing endurance receipt. GPU services were subsequently restored through hsctl.

External evidence remains under
`/data/scratch/ifn-cohort-soak-20261206/overnight/` on core-1 and
`/Users/mark/artalis.io/data/ifn-cohort-soak-2026-12-06/` on the controller.
The payload-free server log contains 7,865 lifecycle records across 3,933 request
IDs; request generation 3932 has a completed/cleanup-complete final record but no
admitted record. The metric does not distinguish queue-full rejection from lock
contention, so the exact historical queue occupancy cannot be reconstructed.
No inference-corruption conclusion follows from this metric alone.

Inspection identifies a reproducible unnecessary drop path: the observer calls
`pthread_mutex_trylock` and rejects immediately if the diagnostics writer owns
the queue mutex, even when every queue slot is available. The original logger
test retries rejected submissions; the real HTTP observer submits only once.

A controlled fixture holds that mutex before submitting a valid observation.
Against the original code it fails `assert(!rejected)` with an empty queue; after
the change it accepts available capacity. This establishes the contention defect
independently of the incomplete soak, not proof that historical pressure was absent.

## Change and regression boundaries

The CLI diagnostics sink retains its 64-record limit and dedicated writer. One
serialized HTTP-loop producer release-publishes copied records; the writer
acquire-loads publication and release-publishes reclamation after its private copy.
No queue mutation by the producer takes the writer's wait mutex or performs I/O.
The writer uses its condition variable as a hint with a 10ms predicate recheck,
so a lost wake cannot strand work indefinitely under normal clock operation.
Stop still requires a quiescent producer and uses the existing bounded flush /
writer-only cancellation/join procedure. True full queues still drop diagnostics.
No provider, HTTP, Keel, CUDA, model arithmetic or default serving policy changes.

`test/serve_log_contention.c` includes the canonical implementation once to control
the private wait mutex; no test hook or public interface is added. It admits all
64 records while the writer is barred from dequeue, rejects the 65th, and verifies
exact copied IDs in FIFO order after flush. It repeats across unsigned counter
wrap. Existing tests retain blocked-output pressure, producer progress and bounded
shutdown coverage. The regression is part of `serving-log-check`, ordinary host
CI and the existing serving ASan/UBSan and TSan targets.

## Validation

The original controlled empty-queue contention reproduction failed as expected.
The corrected logger and capacity/FIFO/wrap regression pass locally on macOS ARM64.
Executed and passed:

- macOS ARM64: `make -j4 check install-check install-contract-check`;
  `make serving-log-check`; `make audit-check generated-check amalgamation-check`;
  clang-format 18 `make lint`.
- Linux AMD64 on core-1, in an isolated source extraction: `serving-log-check`
  with the normal compiler, Clang 18 ASan/UBSan (no recover), and Clang 18 TSan.
  Both the original pressure/shutdown test (now without admission retries) and
  the controlled contention/capacity/FIFO/wrap regression pass under each profile.
  No GPU code was built or executed. Logs remain in
  `/data/scratch/ifn-observation-fix-20261206/{normal,asan,tsan}.log`.

Extracted-package results and CI are recorded in the PR.
No new model-backed qualification or eight-hour rerun is claimed by this fix.
The original strict no-dropped-observations endurance gate is unchanged.
