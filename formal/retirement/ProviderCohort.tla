----------------------- MODULE ProviderCohort -----------------------
EXTENDS Cohort
CONSTANTS Compatible, BuggyDetach, BuggyAdmission
VARIABLES attached, admitted
providerVars == <<vars, attached, admitted>>
ProviderInit == Init /\ attached = {} /\ admitted = FALSE
Admit == /\ ~admitted /\ phase = "new"
         /\ (Compatible \/ BuggyAdmission)
         /\ attached' = Lanes /\ admitted' = TRUE /\ UNCHANGED vars
NativeStep == /\ admitted /\ attached = Lanes /\ Next
              /\ UNCHANGED <<attached, admitted>>
Detach == /\ admitted /\ attached = Lanes
          /\ (phase = "closed" \/ phase = "new" \/
              (BuggyDetach /\ terminal = Lanes))
          /\ attached' = {} /\ UNCHANGED <<vars, admitted>>
ProviderIdle == /\ attached = {} /\ UNCHANGED providerVars
ProviderNext == Admit \/ NativeStep \/ Detach \/ ProviderIdle
ProviderSpec == ProviderInit /\ [][ProviderNext]_providerVars
ProfileExplicit == admitted => Compatible
AttachmentsRetained == (admitted /\ phase \notin {"new", "closed"}) => attached = Lanes
DetachedRetired == (admitted /\ attached = {}) =>
                   (~lease /\ allocations = 0 /\ ~inflight)
NoDetachedRecoveryWitness == ~(phase = "closed" /\ failures > 0 /\ attached = {})
====================================================================
