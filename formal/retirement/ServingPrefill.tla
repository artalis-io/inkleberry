------------------------ MODULE ServingPrefill ------------------------
\* Worker slice/decode policy refinement of ProviderPrefill. HTTP handoff/slot
\* ownership remains separately covered by ServingRefill. No wall-clock proof.
EXTENDS ProviderPrefill
CONSTANTS BuggySkipDecode, BuggyRoundRobin
VARIABLES nextLane, debt, badTurn
servingSliceVars == <<providerSliceVars,nextLane,debt,badTurn>>
KeepPolicy == UNCHANGED <<nextLane,debt,badTurn>>
ServingSliceInit == /\ ProviderSliceInit /\ nextLane = 0 /\ debt = 0 /\ badTurn = FALSE
ExpectedLane == IF nextLane \in prefilling THEN nextLane ELSE 1-nextLane
ScheduledPrompt(i) == /\ (debt = 0 \/ BuggySkipDecode)
 /\ (i = ExpectedLane \/ BuggyRoundRobin) /\ PromptSlice(i) /\ KeepProvider
 /\ debt' = debt+1 /\ nextLane' = 1-i /\ badTurn' = (badTurn \/ i # ExpectedLane)
ServiceDecode == /\ phase = "running" /\ synced /\ ~inflight
 /\ debt > 0 /\ debt' = 0 /\ UNCHANGED <<nextLane,badTurn>>
 /\ ((DecodeTick /\ KeepProvider) \/ UNCHANGED providerSliceVars)
OtherProgress == /\ ((ProviderSetup \/ DeferredBegin \/ ProviderClose \/ ProviderPublishFailure)
                       \/ ((PromptBoundary \/ SliceFailure \/ SliceCleanup \/ SliceFinishRun)
                           /\ KeepProvider)) /\ KeepPolicy
ScheduledLane(i) == (ProviderEnqueue(i) \/ PublishPending(i) \/ ProviderRelease(i) \/ ((EnableDecode(i) \/ FinishLane(i) \/ CancelPending(i) \/ (Cancel(i) /\ KeepRefill /\ KeepSlices)) /\ KeepProvider)) /\ KeepPolicy
ServingSliceNext == OtherProgress \/ ServiceDecode
 \/ (\E i \in Lanes: ScheduledPrompt(i) \/ ScheduledLane(i))
ServingSliceSpec == ServingSliceInit /\ [][ServingSliceNext]_servingSliceVars
DecodeOpportunity == debt \in 0..1
RoundRobin == ~badTurn
=======================================================================
