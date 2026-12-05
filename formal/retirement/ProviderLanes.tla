-------------------------- MODULE ProviderLanes --------------------------
\* Fixed-membership provider child over M4.1 native lane retirement. No refill.
EXTENDS LaneRetirement
CONSTANT BuggyDetach
VARIABLES attached, published, requestClosed, started, admitted, providerFailed
publicVars == <<laneVars,attached,published,requestClosed,started,admitted,providerFailed>>
KeepPublic == UNCHANGED <<attached,published,requestClosed,started,admitted,providerFailed>>
PublicInit == /\ LaneInit /\ attached = {} /\ published = {} /\ requestClosed = {}
              /\ started = FALSE /\ admitted = FALSE /\ providerFailed = FALSE
Admit == /\ ~admitted /\ phase = "new" /\ admitted' = TRUE /\ attached' = Lanes
         /\ UNCHANGED <<laneVars,published,requestClosed,started,providerFailed>>
PublicSetup == /\ admitted /\ attached = Lanes /\ Setup /\ KeepPublic
PublicBegin == /\ admitted /\ ~started /\ attached = Lanes /\ Begin /\ started' = TRUE
               /\ UNCHANGED <<attached,published,requestClosed,admitted,providerFailed>>
PublicAdvance == /\ started /\ ~providerFailed
                 /\ (Tick \/ Boundary \/ Failure \/ (\E i \in Lanes: LaneFinish(i) \/ Cancel(i)))
                 /\ KeepPublic
Publish(i) == /\ started /\ i \in attached /\ i \in terminal /\ i \notin published
              /\ published' = published \cup {i}
              /\ UNCHANGED <<laneVars,attached,requestClosed,started,admitted,providerFailed>>
PublishFailure == /\ started /\ phase = "failed" /\ ~providerFailed
                  /\ providerFailed' = TRUE /\ published' = published \cup attached
                  /\ UNCHANGED <<laneVars,attached,requestClosed,started,admitted>>
Detach(i) == /\ started /\ ~providerFailed /\ i \in attached /\ i \in published
             /\ (IF BuggyDetach THEN UNCHANGED laneVars ELSE Release(i))
             /\ attached' = attached \ {i}
             /\ UNCHANGED <<published,requestClosed,started,admitted,providerFailed>>
RetireFailure == /\ started /\ ~providerFailed /\ published \cap attached # {}
                 /\ providerFailed' = TRUE
                 /\ UNCHANGED <<laneVars,attached,published,requestClosed,started,admitted>>
RequestClose(i) == /\ admitted /\ i \notin attached /\ i \notin requestClosed
                   /\ requestClosed' = requestClosed \cup {i}
                   /\ UNCHANGED <<laneVars,attached,published,started,admitted,providerFailed>>
AbortToClose == /\ admitted /\ phase = "running" /\ phase' = "failed"
                /\ UNCHANGED <<allocations,terminal,inflight,synced,lease,failures,earlyFree,
                               occupied,generation,cancelled,badRelease,staleEffect,rounds>>
                /\ KeepPublic
PublicCleanup == /\ admitted /\ Cleanup /\ KeepPublic
PublicClose == /\ CloseOwner /\ attached' = {}
               /\ published' = (IF started THEN published \cup attached ELSE published)
               /\ UNCHANGED <<requestClosed,started,admitted,providerFailed>>
Abandon == /\ admitted /\ phase = "new" /\ attached = Lanes /\ attached' = {}
           /\ UNCHANGED <<laneVars,published,requestClosed,started,admitted,providerFailed>>
PublicNext == Admit \/ PublicSetup \/ PublicBegin \/ PublicAdvance \/ PublishFailure
              \/ RetireFailure \/ AbortToClose \/ PublicCleanup \/ PublicClose \/ Abandon
              \/ (\E i \in Lanes: Publish(i) \/ Detach(i) \/ RequestClose(i))
PublicSpec == PublicInit /\ [][PublicNext]_publicVars
NativeBorrowsRetained == occupied \subseteq attached
ClosedRequestsSafe == requestClosed \cap occupied = {} /\ requestClosed \cap attached = {}
DetachedTerminal == (started /\ phase # "closed") => (Lanes \ attached) \subseteq published
NoPublicIndependentWitness == ~(requestClosed = {0} /\ attached = {1} /\ occupied = {1} /\ published = {0})
NoPublicAbortWitness == ~(phase = "closed" /\ started /\ published = Lanes /\ failures = 0)
NoPublicRecoveryWitness == ~(phase = "closed" /\ providerFailed /\ requestClosed = Lanes /\ failures > 0)
==========================================================================
