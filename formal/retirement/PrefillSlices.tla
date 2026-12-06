------------------------ MODULE PrefillSlices ------------------------
\* Native cursor refinement of the same lane/refill/retirement domain.
\* Two abstract slices; no model arithmetic or wall-clock fairness proof.
EXTENDS LaneRefill
CONSTANT BuggyPartialTerminal
VARIABLES prefilling, offset, peerTicks, interleaved
sliceVars == <<refillVars,prefilling,offset,peerTicks,interleaved>>
KeepSlices == UNCHANGED <<prefilling,offset,peerTicks,interleaved>>
SliceInit == /\ RefillInit /\ prefilling = {}
             /\ offset = [i \in Lanes |-> 0] /\ peerTicks = 0 /\ interleaved = FALSE
SliceSetup == /\ (Setup \/ Begin) /\ KeepRefill /\ KeepSlices
Enqueue(i) == /\ phase = "running" /\ rounds > 0 /\ refillCount < 2
 /\ i \notin occupied /\ generation[i] < 2 /\ synced /\ ~inflight
 /\ generation' = [generation EXCEPT ![i] = @+1]
 /\ occupied' = occupied \cup {i} /\ terminal' = terminal \ {i}
 /\ cancelled' = cancelled \ {i} /\ refillCount' = refillCount+1
 /\ prefilling' = prefilling \cup {i} /\ offset' = [offset EXCEPT ![i] = 0]
 /\ UNCHANGED <<phase,allocations,inflight,synced,lease,failures,earlyFree,
                badRelease,staleEffect,rounds,badAdmission,badPeer,peerTicks,interleaved>>
PromptSlice(i) == /\ phase = "running" /\ i \in prefilling /\ synced /\ ~inflight
 /\ offset[i] < 2 /\ i \notin cancelled
 /\ offset' = [offset EXCEPT ![i] = @+1] /\ inflight' = TRUE /\ synced' = FALSE
 /\ UNCHANGED <<phase,allocations,terminal,lease,failures,earlyFree,occupied,generation,
                cancelled,badRelease,staleEffect,rounds,refillCount,badAdmission,badPeer,
                prefilling,peerTicks,interleaved>>
PromptBoundary == /\ Boundary /\ KeepRefill /\ KeepSlices
EnableDecode(i) == /\ phase = "running" /\ i \in prefilling /\ offset[i] = 2
 /\ synced /\ ~inflight /\ prefilling' = prefilling \ {i}
 /\ UNCHANGED <<refillVars,offset,peerTicks,interleaved>>
DecodeTick == /\ (occupied \ (terminal \cup prefilling)) # {} /\ peerTicks < 2
 /\ Tick /\ KeepRefill /\ peerTicks' = peerTicks+1
 /\ interleaved' = (interleaved \/ (0 \in prefilling /\ offset[0] = 1
                         /\ 1 \in occupied \ (prefilling \cup terminal)))
 /\ UNCHANGED <<prefilling,offset>>
FinishLane(i) == /\ (i \notin prefilling \/ BuggyPartialTerminal)
 /\ LaneFinish(i) /\ KeepRefill /\ KeepSlices
CancelPending(i) == /\ phase = "running" /\ i \in prefilling \cap cancelled
 /\ synced /\ ~inflight /\ prefilling' = prefilling \ {i}
 /\ terminal' = terminal \cup {i}
 /\ UNCHANGED <<phase,allocations,inflight,synced,lease,failures,earlyFree,occupied,
                generation,cancelled,badRelease,staleEffect,rounds,refillCount,
                badAdmission,badPeer,offset,peerTicks,interleaved>>
OtherLane == /\ (\E i \in Lanes: Cancel(i) \/ Release(i) \/ StaleAction(i))
 /\ KeepRefill /\ KeepSlices
SliceFailure == /\ Failure /\ KeepRefill /\ KeepSlices
SliceCleanup == /\ Cleanup /\ KeepRefill /\ KeepSlices
SliceClose == /\ CloseOwner /\ KeepRefill /\ prefilling' = {}
 /\ UNCHANGED <<offset,peerTicks,interleaved>>
SliceFinishRun == /\ FinishRun /\ KeepRefill /\ KeepSlices
SliceNext == SliceSetup \/ PromptBoundary \/ DecodeTick \/ OtherLane \/ SliceFailure
 \/ SliceCleanup \/ SliceClose \/ SliceFinishRun
 \/ (\E i \in Lanes: Enqueue(i) \/ PromptSlice(i) \/ EnableDecode(i)
                       \/ FinishLane(i) \/ CancelPending(i))
SliceSpec == SliceInit /\ [][SliceNext]_sliceVars
PendingRetained == prefilling \subseteq occupied
NoPartialTerminal == prefilling \cap terminal = {}
OffsetBounded == \A i \in Lanes: offset[i] \in 0..2
NoInterleavedSliceWitness == ~(0 \in prefilling /\ offset[0] = 1 /\ interleaved
                              /\ 1 \in occupied /\ 1 \notin terminal /\ synced)
NoSliceRecoveryWitness == ~(refillCount > 0 /\ failures > 0 /\ phase = "closed")
=======================================================================
