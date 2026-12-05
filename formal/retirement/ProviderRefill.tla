------------------------ MODULE ProviderRefill ------------------------
\* Provider refinement of the native refill protocol, not numerical execution.
EXTENDS LaneRefill
CONSTANTS BuggyDetach, BuggyPublicTicket
VARIABLES attached, published, requestClosed, publicGeneration,
          started, accepted, providerFailed, pending, stalePublicEffect
publicRefillVars == <<refillVars,attached,published,requestClosed,publicGeneration,
                     started,accepted,providerFailed,pending,stalePublicEffect>>
Current(i) == <<i,publicGeneration[i]>>
Tickets == {<<i,g>>: i \in Lanes, g \in 1..2}
KeepPublic == UNCHANGED <<attached,published,requestClosed,publicGeneration,
                         started,accepted,providerFailed,pending,stalePublicEffect>>
PublicRefillInit == /\ RefillInit /\ attached = {} /\ published = {} /\ requestClosed = {}
                    /\ publicGeneration = [i \in Lanes |-> 0]
                    /\ started = FALSE /\ accepted = FALSE /\ providerFailed = FALSE
                    /\ pending = 2 /\ stalePublicEffect = FALSE
CreatePublic == /\ ~accepted /\ phase = "new" /\ accepted' = TRUE
                /\ publicGeneration' = [i \in Lanes |-> 1]
                /\ attached' = {<<i,1>>: i \in Lanes}
                /\ UNCHANGED <<refillVars,published,requestClosed,started,
                               providerFailed,pending,stalePublicEffect>>
PublicSetup == /\ accepted /\ Setup /\ KeepRefill /\ KeepPublic
PublicBegin == /\ accepted /\ ~started /\ Begin /\ KeepRefill /\ started' = TRUE
               /\ UNCHANGED <<attached,published,requestClosed,publicGeneration,
                              accepted,providerFailed,pending,stalePublicEffect>>
Advance == /\ started /\ ~providerFailed /\ pending = 2
           /\ (Tick \/ Boundary \/ Failure \/ (\E i \in Lanes: LaneFinish(i) \/ Cancel(i)))
           /\ KeepRefill /\ KeepPublic
Publish(i) == /\ started /\ Current(i) \in attached /\ i \in terminal
              /\ Current(i) \notin published /\ pending = 2
              /\ published' = published \cup {Current(i)}
              /\ UNCHANGED <<refillVars,attached,requestClosed,publicGeneration,
                             started,accepted,providerFailed,pending,stalePublicEffect>>
AttachNew(i) == /\ started /\ phase = "running" /\ ~providerFailed /\ pending = 2
                /\ Current(i) \notin attached /\ i \notin occupied
                /\ publicGeneration[i] < 2 /\ refillCount < 2 /\ synced /\ ~inflight
                /\ publicGeneration' = [publicGeneration EXCEPT ![i] = @ + 1]
                /\ attached' = attached \cup {<<i,publicGeneration[i]+1>>} /\ pending' = i
                /\ UNCHANGED <<refillVars,published,requestClosed,started,accepted,
                               providerFailed,stalePublicEffect>>
NativeAdmit == /\ pending \in Lanes /\ Admit(pending) /\ pending' = 2
               /\ UNCHANGED <<attached,published,requestClosed,publicGeneration,
                              started,accepted,providerFailed,stalePublicEffect>>
AdmissionFailure == /\ pending \in Lanes /\ phase = "running"
                    /\ phase' = "failed" /\ pending' = 2 /\ providerFailed' = TRUE
                    /\ published' = published \cup attached
                    /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree,
                                   occupied,generation,cancelled,badRelease,staleEffect,rounds,
                                   refillCount,badAdmission,badPeer,attached,requestClosed,
                                   publicGeneration,started,accepted,stalePublicEffect>>
PublishFailure == /\ phase = "failed" /\ ~providerFailed /\ pending = 2
                  /\ providerFailed' = TRUE /\ published' = published \cup attached
                  /\ UNCHANGED <<refillVars,attached,requestClosed,publicGeneration,
                                 started,accepted,pending,stalePublicEffect>>
Detach(t) == /\ started /\ ~providerFailed /\ pending = 2
             /\ t \in published /\ Current(t[1]) \in attached
             /\ (BuggyPublicTicket \/ t = Current(t[1]))
             /\ (IF BuggyDetach THEN UNCHANGED refillVars
                 ELSE Release(t[1]) /\ KeepRefill)
             /\ attached' = attached \ {Current(t[1])}
             /\ stalePublicEffect' = (stalePublicEffect \/ t # Current(t[1]))
             /\ UNCHANGED <<published,requestClosed,publicGeneration,started,
                            accepted,providerFailed,pending>>
RequestClose(t) == /\ t \in Tickets /\ t[2] <= publicGeneration[t[1]]
                   /\ t \notin attached /\ t \notin requestClosed
                   /\ requestClosed' = requestClosed \cup {t}
                   /\ UNCHANGED <<refillVars,attached,published,publicGeneration,
                                  started,accepted,providerFailed,pending,stalePublicEffect>>
Abort == /\ accepted /\ phase = "running" /\ pending = 2
         /\ phase' = "failed" /\ providerFailed' = TRUE /\ published' = published \cup attached
         /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree,
                        occupied,generation,cancelled,badRelease,staleEffect,rounds,
                        refillCount,badAdmission,badPeer,attached,requestClosed,
                        publicGeneration,started,accepted,pending,stalePublicEffect>>
PublicCleanup == /\ pending = 2 /\ Cleanup /\ KeepRefill /\ KeepPublic
PublicClose == /\ pending = 2 /\ CloseOwner /\ KeepRefill /\ attached' = {}
               /\ published' = published \cup attached
               /\ UNCHANGED <<requestClosed,publicGeneration,started,accepted,
                              providerFailed,pending,stalePublicEffect>>
PublicRefillNext == CreatePublic \/ PublicSetup \/ PublicBegin \/ Advance \/ NativeAdmit
                    \/ AdmissionFailure \/ PublishFailure \/ Abort \/ PublicCleanup \/ PublicClose
                    \/ (\E i \in Lanes: Publish(i) \/ AttachNew(i))
                    \/ (\E t \in Tickets: Detach(t) \/ RequestClose(t))
PublicRefillSpec == PublicRefillInit /\ [][PublicRefillNext]_publicRefillVars
NativeBorrowsRetained == \A i \in occupied: Current(i) \in attached
GenerationAgrees == \A i \in occupied: publicGeneration[i] = generation[i]
ClosedRequestsSafe == requestClosed \cap attached = {}
StalePublicRejected == ~stalePublicEffect
NoPublicRefillWitness == ~(refillCount > 0 /\ publicGeneration[0] = 2
                           /\ <<0,1>> \in requestClosed /\ Current(0) \in attached
                           /\ 1 \in occupied /\ 1 \notin terminal /\ pending = 2)
NoAcceptedFailureWitness == ~(providerFailed /\ publicGeneration[0] = 2
                              /\ Current(0) \in attached /\ 0 \notin occupied)
NoProviderRefillRecoveryWitness == ~(phase = "closed" /\ publicGeneration[0] = 2 /\ failures > 0)
=======================================================================
