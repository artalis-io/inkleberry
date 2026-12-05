------------------------ MODULE LaneRetirement ------------------------
\* Refinement of the same shared-allocation/parent-lease retirement domain.
\* Two cohorts, two physical lanes; no admission while a peer remains attached.
EXTENDS Cohort
CONSTANTS BuggyRelease, BuggyTicket
VARIABLES occupied, generation, cancelled, badRelease, staleEffect, rounds
laneVars == <<vars, occupied, generation, cancelled, badRelease, staleEffect, rounds>>
LaneInit == /\ Init /\ occupied = {} /\ generation = [i \in Lanes |-> 0]
            /\ cancelled = {} /\ badRelease = FALSE /\ staleEffect = FALSE /\ rounds = 0
KeepLane == UNCHANGED <<occupied,generation,cancelled,badRelease,staleEffect,rounds>>
Setup == (Create \/ Acquire \/ PrepareFailure \/ Ready) /\ KeepLane
Begin == /\ phase = "running" /\ occupied = {} /\ ~inflight
         /\ \A i \in Lanes: generation[i] < 2
         /\ generation' = [i \in Lanes |-> generation[i] + 1]
         /\ occupied' = Lanes /\ terminal' = {} /\ cancelled' = {}
         /\ inflight' = TRUE /\ synced' = FALSE /\ rounds' = rounds + 1
         /\ UNCHANGED <<phase,allocations,lease,failures,earlyFree,badRelease,staleEffect>>
Tick == /\ occupied # {} /\ ~(occupied \subseteq terminal)
        /\ Submit /\ KeepLane
Boundary == Complete /\ KeepLane
LaneFinish(i) == /\ i \in occupied /\ synced /\ Finish(i) /\ KeepLane
Cancel(i) == /\ i \in occupied /\ i \notin cancelled
             /\ cancelled' = cancelled \cup {i}
             /\ UNCHANGED <<vars,occupied,generation,badRelease,staleEffect,rounds>>
Release(i) == /\ phase = "running" /\ i \in occupied
              /\ (BuggyRelease \/ (i \in terminal /\ synced /\ ~inflight))
              /\ occupied' = occupied \ {i}
              /\ badRelease' = (badRelease \/ ~(i \in terminal /\ synced /\ ~inflight))
              /\ UNCHANGED <<vars,generation,cancelled,staleEffect,rounds>>
StaleAction(i) == /\ i \in occupied /\ generation[i] = 2
                 /\ staleEffect' = (staleEffect \/ BuggyTicket)
                 /\ UNCHANGED <<vars,occupied,generation,cancelled,badRelease,rounds>>
Failure == /\ phase = "running" /\ inflight /\ failures < 2
           /\ phase' = "failed" /\ failures' = failures + 1
           /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,earlyFree>>
           /\ KeepLane
FinishRun == /\ occupied = {} /\ rounds > 0 /\ ~inflight
             /\ phase = "running" /\ phase' = "complete"
             /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree>>
             /\ KeepLane
Cleanup == (Sync \/ Free \/ FreeFailure) /\ KeepLane
CloseOwner == /\ Close /\ occupied' = {}
              /\ UNCHANGED <<generation,cancelled,badRelease,staleEffect,rounds>>
LaneNext == Setup \/ Begin \/ Tick \/ Boundary \/ Failure \/ FinishRun \/ Cleanup \/ CloseOwner
            \/ (\E i \in Lanes: LaneFinish(i) \/ Cancel(i) \/ Release(i) \/ StaleAction(i))
LaneSpec == LaneInit /\ [][LaneNext]_laneVars
SafeRelease == ~badRelease
StaleRejected == ~staleEffect
GenerationBounded == \A i \in Lanes: generation[i] \in 0..2
NoIndependentWitness == ~(occupied = {1} /\ terminal = {0} /\ cancelled = {0} /\ rounds = 1)
NoReuseWitness == ~(rounds = 2 /\ occupied = Lanes /\ generation[0] = 2 /\ ~staleEffect)
NoRecoveryWitness == ~(phase = "closed" /\ failures > 0 /\ occupied = {})
=======================================================================
