------------------------ MODULE ServingRefill ------------------------
\* HTTP input-slot reuse and atomic loop/worker handoff refinement of ID6.
\* Jobs 1/3 and 2/4 share HTTP storage; provider slots are independent.
EXTENDS ProviderRefill
CONSTANTS BuggyDrop, BuggyVisit
VARIABLES owner, closing, handoff, job, ticket, released, queued, arrived,
          done, freed, claimed, staleVisit
Jobs == 1..4
HttpSlot(j) == IF j \in {1,3} THEN 0 ELSE 1
NoTicket == <<2,0>>
servingRefillVars == <<publicRefillVars,owner,closing,handoff,job,ticket,released,
                       queued,arrived,done,freed,claimed,staleVisit>>
KeepServing == UNCHANGED <<owner,closing,handoff,job,ticket,released,queued,
                           arrived,done,freed,claimed,staleVisit>>
ServingRefillInit == /\ PublicRefillInit /\ owner = TRUE /\ closing = FALSE
 /\ handoff = [i \in Lanes |-> 0] /\ job = [i \in Lanes |-> i+1]
 /\ ticket = [j \in Jobs |-> IF j <= 2 THEN <<j-1,1>> ELSE NoTicket]
 /\ released = {} /\ queued = {} /\ arrived = {1,2}
 /\ done = {} /\ freed = {} /\ claimed = {1,2} /\ staleVisit = FALSE
ProviderProgress == /\ (CreatePublic \/ PublicSetup \/ PublicBegin \/ Advance
                        \/ NativeAdmit \/ AdmissionFailure \/ PublishFailure
                        \/ Abort \/ PublicCleanup
                        \/ (\E i \in Lanes: Publish(i))
                        \/ (\E t \in Tickets: Detach(t) \/ RequestClose(t)))
                    /\ KeepServing
HttpComplete(i) == /\ owner /\ i \notin released /\ ticket[job[i]] \in requestClosed
 /\ done' = done \cup {job[i]} /\ released' = released \cup {i}
 /\ UNCHANGED <<publicRefillVars,owner,closing,handoff,job,ticket,queued,arrived,
                freed,claimed,staleVisit>>
HttpFree(j) == /\ j \in done \ freed /\ freed' = freed \cup {j}
 /\ UNCHANGED <<publicRefillVars,owner,closing,handoff,job,ticket,released,
                queued,arrived,done,claimed,staleVisit>>
Arrive(j) == /\ j \in 3..4 /\ j-2 \in freed /\ j \notin arrived
 /\ queued' = queued \cup {j} /\ arrived' = arrived \cup {j}
 /\ UNCHANGED <<publicRefillVars,owner,closing,handoff,job,ticket,released,
                done,freed,claimed,staleVisit>>
Offer(i) == /\ owner /\ ~closing /\ started /\ i \in released /\ handoff[i] = 0
 /\ handoff' = [handoff EXCEPT ![i] = 1]
 /\ UNCHANGED <<publicRefillVars,owner,closing,job,ticket,released,queued,arrived,
                done,freed,claimed,staleVisit>>
Post(i,j) == /\ owner /\ handoff[i] = 1 /\ j \in queued
 /\ \A k \in queued: j <= k
 /\ handoff' = [handoff EXCEPT ![i] = j+2] /\ queued' = queued \ {j}
 /\ UNCHANGED <<publicRefillVars,owner,closing,job,ticket,released,arrived,
                done,freed,claimed,staleVisit>>
Claim(i) == /\ owner /\ i \in released /\ handoff[i] >= 5
 /\ job' = [job EXCEPT ![i] = handoff[i]-2]
 /\ claimed' = claimed \cup {handoff[i]-2} /\ released' = released \ {i}
 /\ handoff' = [handoff EXCEPT ![i] = 0]
 /\ UNCHANGED <<publicRefillVars,owner,closing,ticket,queued,arrived,done,freed,staleVisit>>
Bind(i) == /\ owner /\ ~closing /\ i \notin released /\ ticket[job[i]] = NoTicket
 /\ AttachNew(i) /\ ticket' = [ticket EXCEPT ![job[i]] = <<i,publicGeneration[i]+1>>]
 /\ UNCHANGED <<owner,closing,handoff,job,released,queued,arrived,done,freed,claimed,staleVisit>>
StartClosing == /\ owner /\ ~closing
 /\ (phase \in {"failed","closed"} \/ released = Lanes)
 /\ closing' = TRUE
 /\ UNCHANGED <<publicRefillVars,owner,handoff,job,ticket,released,queued,
                arrived,done,freed,claimed,staleVisit>>
CloseGate(i) == /\ owner /\ closing /\ i \in released /\ handoff[i] # 0
 /\ (handoff[i] = 1 \/ BuggyDrop)
 /\ handoff' = [handoff EXCEPT ![i] = 0]
 /\ UNCHANGED <<publicRefillVars,owner,closing,job,ticket,released,queued,
                arrived,done,freed,claimed,staleVisit>>
RejectUnbound(i) == /\ owner /\ closing /\ i \notin released /\ ticket[job[i]] = NoTicket
 /\ done' = done \cup {job[i]} /\ released' = released \cup {i}
 /\ UNCHANGED <<publicRefillVars,owner,closing,handoff,job,ticket,queued,
                arrived,freed,claimed,staleVisit>>
CloseNative == /\ closing /\ \A i \in Lanes: handoff[i] = 0
 /\ PublicClose /\ KeepServing
ReleaseOwner == /\ owner /\ closing /\ phase = "closed" /\ released = Lanes
 /\ \A i \in Lanes: handoff[i] = 0
 /\ owner' = FALSE
 /\ UNCHANGED <<publicRefillVars,closing,handoff,job,ticket,released,queued,
                arrived,done,freed,claimed,staleVisit>>
Visit(i) == /\ owner /\ (i \notin released \/ BuggyVisit)
 /\ staleVisit' = (staleVisit \/ job[i] \in freed)
 /\ UNCHANGED <<publicRefillVars,owner,closing,handoff,job,ticket,released,
                queued,arrived,done,freed,claimed>>
ServingRefillNext == ProviderProgress \/ StartClosing \/ CloseNative \/ ReleaseOwner
 \/ (\E i \in Lanes: HttpComplete(i) \/ Offer(i) \/ Claim(i) \/ Bind(i) \/ CloseGate(i)
                       \/ RejectUnbound(i) \/ Visit(i))
 \/ (\E j \in Jobs: HttpFree(j) \/ Arrive(j) \/ (\E i \in Lanes: Post(i,j)))
ServingRefillSpec == ServingRefillInit /\ [][ServingRefillNext]_servingRefillVars
NoLostHandoff == arrived \subseteq queued \cup claimed \cup {handoff[i]-2: i \in Lanes}
NoStaleInput == ~staleVisit
NoLiveInputFree == \A i \in Lanes: i \notin released => job[i] \notin freed
NativeInputRetained == \A i \in Lanes: Current(i) \in attached => i \notin released
NoServingRefillWitness == ~(refillCount > 0 /\ ticket[3] = Current(0) /\ 1 \in freed
                            /\ 0 \in occupied /\ 1 \in occupied /\ 1 \notin terminal)
NoServingCloseWitness == ~(~owner /\ 3 \in done /\ 1 \in freed)
=======================================================================
