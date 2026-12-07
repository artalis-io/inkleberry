--------------------------- MODULE Cohort ---------------------------
\* Fixed-cohort refinement of the existing retirement protocol. Terminal member
\* results do not authorize releasing resources or the exclusive parent lease.
\* Abstract model, not a proof of CUDA or arbitrary C memory accesses.
EXTENDS Naturals, FiniteSets, RetireData
CONSTANT BuggyEarly
VARIABLES phase, allocations, terminal, inflight, synced, lease, failures, earlyFree
vars == <<phase, allocations, terminal, inflight, synced, lease, failures, earlyFree>>
Lanes == {0, 1}
\* Four AR buffers or five MTP1 buffers. Cardinality/profile validation is
\* separately checked by the real C planner; retirement is independent of it.
Init == /\ phase = "new" /\ allocations = 0 /\ terminal = {}
        /\ inflight = FALSE /\ synced = FALSE /\ lease = FALSE
        /\ failures = 0 /\ earlyFree = FALSE
Create == /\ phase = "new" /\ phase' = "preparing" /\ lease' = TRUE
          /\ UNCHANGED <<allocations,terminal,inflight,synced,failures,earlyFree>>
Acquire == /\ phase = "preparing" /\ allocations < 5 /\ allocations' = allocations + 1
           /\ UNCHANGED <<phase,terminal,inflight,synced,lease,failures,earlyFree>>
PrepareFailure == /\ phase = "preparing" /\ phase' = "failed"
                  /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree>>
Ready == /\ phase = "preparing" /\ allocations \in {4, 5} /\ phase' = "running"
         /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree>>
Submit == /\ phase = "running" /\ ~inflight /\ terminal # Lanes
          /\ inflight' = TRUE /\ synced' = FALSE
          /\ UNCHANGED <<phase,allocations,terminal,lease,failures,earlyFree>>
Complete == /\ phase = "running" /\ inflight /\ inflight' = FALSE /\ synced' = TRUE
            /\ UNCHANGED <<phase,allocations,terminal,lease,failures,earlyFree>>
Finish(i) == /\ phase = "running" /\ ~inflight /\ i \notin terminal
             /\ terminal' = terminal \cup {i}
             /\ UNCHANGED <<phase,allocations,inflight,synced,lease,failures,earlyFree>>
RunDone == /\ phase = "running" /\ terminal = Lanes /\ ~inflight
           /\ phase' = "complete"
           /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree>>
SyncFailure == /\ phase \in {"running", "failed"} /\ inflight /\ failures < 2
               /\ phase' = "failed" /\ terminal' = Lanes /\ failures' = failures + 1
               /\ UNCHANGED <<allocations,inflight,synced,lease,earlyFree>>
Sync == /\ phase \in {"failed", "complete", "preparing"}
        /\ phase' = "closing" /\ inflight' = FALSE /\ synced' = TRUE
        /\ UNCHANGED <<allocations,terminal,lease,failures,earlyFree>>
Free == /\ phase \in {"failed", "closing"} /\ allocations > 0
        /\ (BuggyEarly \/ (synced /\ ~inflight))
        /\ allocations' = allocations - 1 /\ earlyFree' = (earlyFree \/ inflight)
        /\ UNCHANGED <<phase,terminal,inflight,synced,lease,failures>>
FreeFailure == /\ phase = "closing" /\ allocations > 0 /\ failures < 2
               /\ failures' = failures + 1
               /\ UNCHANGED <<phase,allocations,terminal,inflight,synced,lease,earlyFree>>
Close == /\ phase = "closing" /\ allocations = 0 /\ ~inflight
         /\ ReleaseDecision(1 + 2 + (IF synced THEN 4 ELSE 0)) = 1
         /\ phase' = "closed" /\ lease' = FALSE
         /\ UNCHANGED <<allocations,terminal,inflight,synced,failures,earlyFree>>
Idle == /\ phase = "closed" /\ UNCHANGED vars
Next == Create \/ Acquire \/ PrepareFailure \/ Ready \/ Submit \/ Complete \/ RunDone
        \/ (\E i \in Lanes: Finish(i)) \/ SyncFailure \/ Sync \/ Free \/ FreeFailure \/ Close \/ Idle
Spec == Init /\ [][Next]_vars
NoEarlyFree == ~earlyFree
ParentRetained == (~lease => allocations = 0 /\ ~inflight)
ClosedRetired == (phase = "closed" => synced /\ allocations = 0 /\ ~inflight /\ ~lease)
NoMTPAllocationWitness == ~(phase = "closing" /\ allocations = 5 /\ synced)
NoFailureRecoveryWitness == ~(phase = "closed" /\ failures > 0)
=====================================================================
