------------------------ MODULE ServingCohort ------------------------
EXTENDS ProviderCohort
CONSTANT BuggyRelease
VARIABLES cancelled, disconnected, released
servingVars == <<providerVars, cancelled, disconnected, released>>
ServingInit == ProviderInit /\ cancelled = {} /\ disconnected = {} /\ released = {}
ProviderStep == ProviderNext /\ UNCHANGED <<cancelled, disconnected, released>>
CancelLane(i) == /\ admitted /\ i \notin cancelled /\ i \notin released
                 /\ cancelled' = cancelled \cup {i}
                 /\ UNCHANGED <<providerVars, disconnected, released>>
Disconnect(i) == /\ admitted /\ i \notin disconnected
                 /\ disconnected' = disconnected \cup {i}
                 /\ UNCHANGED <<providerVars, cancelled, released>>
ReleaseEnvelope(i) == /\ admitted /\ i \in disconnected /\ i \notin released
                      /\ ((attached = {} /\ phase \in {"new", "closed"}) \/
                          (BuggyRelease /\ i \in terminal))
                      /\ released' = released \cup {i}
                      /\ UNCHANGED <<providerVars, cancelled, disconnected>>
ServingNext == ProviderStep \/ (\E i \in Lanes: CancelLane(i) \/ Disconnect(i) \/ ReleaseEnvelope(i))
ServingSpec == ServingInit /\ [][ServingNext]_servingVars
ReleasedSafe == (released # {} => attached = {} /\ ~lease /\ allocations = 0 /\ ~inflight)
TransportDetachedFirst == released \subseteq disconnected
NoPeerProgressWitness == ~(cancelled = {0} /\ 1 \in terminal /\ failures = 0)
NoServingRecoveryWitness == ~(released = Lanes /\ failures > 0)
======================================================================
