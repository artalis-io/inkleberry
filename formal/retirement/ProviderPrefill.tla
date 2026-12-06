------------------------ MODULE ProviderPrefill ------------------------
\* Provider ownership refinement of the native bounded-prefill protocol.
\* Two lanes/two abstract slices; no arithmetic or scheduler fairness proof.
EXTENDS PrefillSlices
CONSTANT BuggyPendingPublish
VARIABLES attached, published
providerSliceVars == <<sliceVars,attached,published>>
KeepProvider == UNCHANGED <<attached,published>>
ProviderSliceInit == /\ SliceInit /\ attached = {} /\ published = {}
ProviderSetup == /\ Setup /\ KeepRefill /\ KeepSlices /\ KeepProvider
DeferredBegin == /\ phase = "running" /\ occupied = {} /\ rounds = 0
 /\ ~inflight /\ synced' = TRUE
 /\ generation' = [i \in Lanes |-> 1] /\ occupied' = Lanes
 /\ terminal' = {} /\ cancelled' = {} /\ rounds' = 1
 /\ prefilling' = Lanes /\ offset' = [i \in Lanes |-> 0]
 /\ attached' = {<<i,1>>: i \in Lanes}
 /\ UNCHANGED <<phase,allocations,inflight,lease,failures,earlyFree,
                badRelease,staleEffect,refillCount,badAdmission,badPeer,
                peerTicks,interleaved,published>>
ProviderEnqueue(i) == /\ Enqueue(i)
 /\ attached' = attached \cup {<<i,generation[i]+1>>}
 /\ UNCHANGED published
ProviderAdvance == /\ (PromptBoundary \/ DecodeTick \/ SliceFailure \/ SliceCleanup
                        \/ SliceFinishRun) /\ KeepProvider
 \/ /\ (\E i \in Lanes: PromptSlice(i) \/ EnableDecode(i) \/ FinishLane(i)
                        \/ CancelPending(i) \/ (Cancel(i) /\ KeepRefill /\ KeepSlices))
    /\ KeepProvider
PublishPending(i) == /\ <<i,generation[i]>> \in attached /\ synced /\ ~inflight
 /\ (i \in terminal \/ (BuggyPendingPublish /\ i \in prefilling))
 /\ published' = published \cup {<<i,generation[i]>>}
 /\ UNCHANGED <<sliceVars,attached>>
ProviderRelease(i) == /\ <<i,generation[i]>> \in published
 /\ Release(i) /\ KeepRefill /\ KeepSlices
 /\ attached' = attached \ {<<i,generation[i]>>} /\ UNCHANGED published
ProviderPublishFailure == /\ phase = "failed"
 /\ published' = published \cup attached /\ UNCHANGED <<sliceVars,attached>>
ProviderClose == /\ SliceClose /\ attached' = {}
 /\ published' = published \cup attached
ProviderSliceNext == ProviderSetup \/ DeferredBegin \/ ProviderAdvance \/ ProviderClose \/ ProviderPublishFailure
 \/ (\E i \in Lanes: ProviderEnqueue(i) \/ PublishPending(i) \/ ProviderRelease(i))
ProviderSliceSpec == ProviderSliceInit /\ [][ProviderSliceNext]_providerSliceVars
PendingUnpublished == phase = "running" => \A i \in prefilling: <<i,generation[i]>> \notin published
ProviderBorrowsRetained == \A i \in occupied: <<i,generation[i]>> \in attached
NoTwoPendingWitness == ~(prefilling = Lanes /\ offset[0] = 1 /\ offset[1] = 1 /\ synced)
NoProviderSliceRecoveryWitness == ~(phase = "closed" /\ failures > 0 /\ attached = {})
=======================================================================
