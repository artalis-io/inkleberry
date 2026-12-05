------------------------ MODULE LaneRefill ------------------------
\* Native admission refinement; no numerical, HTTP or fairness policy.
EXTENDS LaneRetirement
CONSTANTS BuggyOccupied, BuggyBoundary, BuggyPeer
VARIABLES refillCount, badAdmission, badPeer
refillVars == <<laneVars, refillCount, badAdmission, badPeer>>
RefillInit == /\ LaneInit /\ refillCount = 0
              /\ badAdmission = FALSE /\ badPeer = FALSE
KeepRefill == UNCHANGED <<refillCount,badAdmission,badPeer>>
Admit(i) == /\ phase = "running" /\ rounds > 0 /\ refillCount < 2
            /\ generation[i] < 2
            /\ (BuggyOccupied \/ i \notin occupied)
            /\ (BuggyBoundary \/ (synced /\ ~inflight))
            /\ generation' = [j \in Lanes |->
                 IF j = i THEN generation[j] + 1
                 ELSE IF BuggyPeer THEN 0 ELSE generation[j]]
            /\ occupied' = occupied \cup {i}
            /\ terminal' = terminal \ {i} /\ cancelled' = cancelled \ {i}
            /\ inflight' = TRUE /\ synced' = FALSE
            /\ refillCount' = refillCount + 1
            /\ badAdmission' = (badAdmission \/ i \in occupied \/ inflight \/ ~synced)
            /\ badPeer' = (badPeer \/ \E j \in occupied \ {i}: generation'[j] # generation[j])
            /\ UNCHANGED <<phase,allocations,lease,failures,earlyFree,
                           badRelease,staleEffect,rounds>>
RefillNext == (LaneNext /\ KeepRefill) \/ (\E i \in Lanes: Admit(i))
RefillSpec == RefillInit /\ [][RefillNext]_refillVars
AdmissionSafe == ~badAdmission
PeerPreserved == ~badPeer
NoRefillWitness == ~(refillCount > 0 /\ occupied = Lanes /\ generation[0] = 2
                     /\ generation[1] = 1 /\ 1 \notin terminal /\ synced /\ ~inflight)
NoRefillRecoveryWitness == ~(refillCount > 0 /\ failures > 0 /\ phase = "closed")
==================================================================
