------------------------ MODULE ServingCohort ------------------------
\* Independent HTTP/input retirement over the incremental public provider.
\* Original cohort entries remain masked after done, even if a loop slot is reused.
EXTENDS ProviderLanes
CONSTANTS BuggyEnvelopeRelease, BuggyVisit, BuggyDispatch
VARIABLES transportGone, workerDone, freedInputs, slotGeneration, queuedNew,
          runningNew, staleTouch, ownerReleased
httpVars == <<transportGone,workerDone,freedInputs,slotGeneration,queuedNew,
              runningNew,staleTouch,ownerReleased>>
servingVars == <<publicVars,httpVars>>
ServingInit == /\ PublicInit /\ transportGone = {} /\ workerDone = {} /\ freedInputs = {}
               /\ slotGeneration = [i \in Lanes |-> 1] /\ queuedNew = {} /\ runningNew = {}
               /\ staleTouch = FALSE /\ ownerReleased = FALSE
ProviderStep == PublicNext /\ UNCHANGED httpVars
Disconnect(i) == /\ admitted /\ i \notin transportGone
                 /\ transportGone' = transportGone \cup {i}
                 /\ UNCHANGED <<publicVars,workerDone,freedInputs,slotGeneration,queuedNew,
                                runningNew,staleTouch,ownerReleased>>
WorkerDone(i) == /\ i \in requestClosed /\ i \notin workerDone
                 /\ workerDone' = workerDone \cup {i}
                 /\ UNCHANGED <<publicVars,transportGone,freedInputs,slotGeneration,queuedNew,
                                runningNew,staleTouch,ownerReleased>>
FreeInputs(i) == /\ i \in transportGone /\ i \in requestClosed /\ i \notin freedInputs
                 /\ (BuggyEnvelopeRelease \/ i \in workerDone)
                 /\ freedInputs' = freedInputs \cup {i}
                 /\ UNCHANGED <<publicVars,transportGone,workerDone,slotGeneration,queuedNew,
                                runningNew,staleTouch,ownerReleased>>
ReuseSlot(i) == /\ i \in freedInputs /\ slotGeneration[i] = 1
                /\ slotGeneration' = [slotGeneration EXCEPT ![i] = 2]
                /\ queuedNew' = queuedNew \cup {i}
                /\ UNCHANGED <<publicVars,transportGone,workerDone,freedInputs,runningNew,
                               staleTouch,ownerReleased>>
WorkerVisit(i) == /\ admitted /\ i \in workerDone /\ slotGeneration[i] = 2 /\ i \in queuedNew
                  /\ staleTouch' = (staleTouch \/ BuggyVisit)
                  /\ UNCHANGED <<publicVars,transportGone,workerDone,freedInputs,slotGeneration,
                                 queuedNew,runningNew,ownerReleased>>
ReleaseOwner == /\ phase = "closed" /\ workerDone = Lanes /\ ~ownerReleased
                 /\ ownerReleased' = TRUE
                 /\ UNCHANGED <<publicVars,transportGone,workerDone,freedInputs,slotGeneration,
                                queuedNew,runningNew,staleTouch>>
DispatchNew == /\ queuedNew # {} /\ runningNew = {}
               /\ (ownerReleased \/ (BuggyDispatch /\ workerDone = Lanes))
               /\ runningNew' = queuedNew /\ queuedNew' = {}
               /\ UNCHANGED <<publicVars,transportGone,workerDone,freedInputs,slotGeneration,
                              staleTouch,ownerReleased>>
ServingNext == ProviderStep \/ ReleaseOwner \/ DispatchNew \/
               (\E i \in Lanes: Disconnect(i) \/ WorkerDone(i) \/ FreeInputs(i) \/
                                  ReuseSlot(i) \/ WorkerVisit(i))
ServingSpec == ServingInit /\ [][ServingNext]_servingVars
ReleasedSafe == freedInputs \subseteq (requestClosed \cap workerDone \cap transportGone)
NoNativeBorrowFreed == freedInputs \cap occupied = {}
NoStaleWorker == ~staleTouch
NoOverlap == (runningNew # {} => ownerReleased /\ phase = "closed" /\ ~lease /\ allocations = 0 /\ ~inflight)
NoPeerProgressWitness == ~(freedInputs = {0} /\ slotGeneration[0] = 2 /\ queuedNew = {0} /\
                           attached = {1} /\ 1 \notin terminal /\ lease /\ ~ownerReleased)
NoOwnerLeaseWitness == ~(workerDone = Lanes /\ queuedNew # {} /\ lease /\ ~ownerReleased)
NoServingRecoveryWitness == ~(ownerReleased /\ slotGeneration[0] = 2 /\ failures > 0 /\
                              queuedNew = {0} /\ ~staleTouch)
======================================================================
