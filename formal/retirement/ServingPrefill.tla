------------------------ MODULE ServingPrefill ------------------------
\* Worker slice/decode policy refinement of ProviderPrefill. HTTP handoff/slot
\* ownership remains separately covered by ServingRefill. No wall-clock proof.
EXTENDS ProviderPrefill
CONSTANTS BuggySkipDecode, BuggyRoundRobin, BuggyShutdownAdmit
VARIABLES nextLane, debt, badTurn, draining, stopGeneration
servingSliceVars == <<providerSliceVars,nextLane,debt,badTurn,draining,stopGeneration>>
KeepPolicy == UNCHANGED <<nextLane,debt,badTurn,draining,stopGeneration>>
ServingSliceInit == /\ ProviderSliceInit /\ nextLane = 0 /\ debt = 0 /\ badTurn = FALSE
 /\ draining = FALSE /\ stopGeneration = [i \in Lanes |-> 0]
ExpectedLane == IF nextLane \in prefilling THEN nextLane ELSE 1-nextLane
ScheduledPrompt(i) == /\ (debt = 0 \/ BuggySkipDecode)
 /\ (i = ExpectedLane \/ BuggyRoundRobin) /\ PromptSlice(i) /\ KeepProvider
 /\ debt' = debt+1 /\ nextLane' = 1-i /\ badTurn' = (badTurn \/ i # ExpectedLane)
 /\ UNCHANGED <<draining,stopGeneration>>
ServiceDecode == /\ phase = "running" /\ synced /\ ~inflight
 /\ debt > 0 /\ debt' = 0 /\ UNCHANGED <<nextLane,badTurn,draining,stopGeneration>>
 /\ ((DecodeTick /\ KeepProvider) \/ UNCHANGED providerSliceVars)
OtherProgress == /\ ((ProviderSetup \/ DeferredBegin \/ ProviderClose \/ ProviderPublishFailure)
                       \/ ((PromptBoundary \/ SliceFailure \/ SliceCleanup \/ SliceFinishRun)
                           /\ KeepProvider)) /\ KeepPolicy
ScheduledLane(i) ==
 /\ ((/\ (~draining \/ BuggyShutdownAdmit) /\ ProviderEnqueue(i))
     \/ PublishPending(i) \/ ProviderRelease(i)
     \/ ((EnableDecode(i) \/ FinishLane(i) \/ CancelPending(i)
          \/ ((Cancel(i) \/ StaleAction(i)) /\ KeepRefill /\ KeepSlices))
         /\ KeepProvider))
 /\ KeepPolicy
\* Worker observes shutdown only at a synchronized boundary; a stop racing
\* an already-started provider call does not retroactively revoke that call.
ObserveShutdown == /\ ~draining /\ phase = "running" /\ rounds > 0
 /\ synced /\ ~inflight /\ draining' = TRUE /\ stopGeneration' = generation
 /\ UNCHANGED <<providerSliceVars,nextLane,debt,badTurn>>
ServingSliceNext == ObserveShutdown \/ OtherProgress \/ ServiceDecode
 \/ (\E i \in Lanes: ScheduledPrompt(i) \/ ScheduledLane(i))
ServingSliceSpec == ServingSliceInit /\ [][ServingSliceNext]_servingSliceVars
DecodeOpportunity == debt \in 0..1
RoundRobin == ~badTurn
NoAdmissionAfterDrain == draining => generation = stopGeneration
NoDrainPendingWitness == ~(draining /\ prefilling # {} /\ synced)
NoDrainRecoveryWitness == ~(draining /\ phase = "closed" /\ failures > 0)
NoDrainReuseWitness == ~(draining /\ generation[0] = 2 /\ 0 \in occupied /\ ~staleEffect)
=======================================================================
