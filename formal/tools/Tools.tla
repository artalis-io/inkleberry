----------------------- MODULE Tools -----------------------
\* Serialized adapter calls plus caller drain obligations; no network or GPU.
EXTENDS Naturals, Sequences
CONSTANTS Mode, Cut, Valid, NativeLimit, Capacity, History, Fault
VARIABLES phase, calls, sections, pending, emitted, ids, ended, failed, finished, delivered, pushProbe, finishProbe, pushViolation, finishViolation, event
vars == <<phase,calls,sections,pending,emitted,ids,ended,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation,event>>
Init == phase="idle" /\ calls=0 /\ sections=0 /\ pending=0 /\ emitted= <<>> /\ ids= <<>> /\ ended=FALSE /\ failed=FALSE /\ finished=FALSE /\ delivered=FALSE /\ pushProbe=FALSE /\ finishProbe=FALSE /\ pushViolation=FALSE /\ finishViolation=FALSE /\ event="Started"
Begin == /\ phase="idle" /\ pending=0 /\ ~ended /\ ~failed /\ calls<2
 /\ phase' = ("header")
 /\ event' = ("HeaderOpened")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,ended,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
Body == /\ phase="header" /\ Cut#1
 /\ phase' = ("body")
 /\ event' = ("BodyOpened")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,ended,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
CallEnd == /\ phase="body" /\ Mode="tool" /\ Cut#2
 /\ phase' = (IF Valid /\ calls<Capacity THEN "idle" ELSE "error")
 /\ calls' = (IF Valid /\ calls<Capacity THEN calls+1 ELSE calls)
 /\ sections' = (sections+1)
 /\ pending' = (IF Valid /\ calls<Capacity THEN 2 ELSE 0)
 /\ failed' = (~Valid \/ calls>=Capacity)
 /\ event' = ("CallValidated")
 /\ UNCHANGED <<emitted,ids,ended,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
TextEnd == /\ phase="body" /\ Mode="text" /\ ~NativeLimit /\ Cut#2
 /\ phase' = ("sealed")
 /\ sections' = (sections+1)
 /\ pending' = (2)
 /\ event' = ("TextValidated")
 /\ UNCHANGED <<calls,emitted,ids,ended,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
Drain == /\ pending>0 /\ ~failed
 /\ pending' = (IF Fault="drop" THEN 0 ELSE pending-1)
 /\ emitted' = (Append(emitted,<<IF Mode="tool" THEN calls ELSE 1,3-pending>>))
 /\ ids' = (IF Mode="tool" /\ pending=2 THEN Append(ids,IF Fault="id" THEN 0 ELSE History+Len(ids)) ELSE ids)
 /\ event' = ("FragmentDrained")
 /\ UNCHANGED <<phase,calls,sections,ended,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
PendingPush == /\ pending>0 /\ ~pushProbe
 /\ pushProbe' = (TRUE)
 /\ pushViolation' = (Fault="push")
 /\ event' = ("PendingPushRejected")
 /\ UNCHANGED <<phase,calls,sections,pending,emitted,ids,ended,failed,finished,delivered,finishProbe,finishViolation>>
PendingFinish == /\ pending>0 /\ ~finishProbe
 /\ finishProbe' = (TRUE)
 /\ finishViolation' = (Fault="finish")
 /\ event' = ("PendingFinishRejected")
 /\ UNCHANGED <<phase,calls,sections,pending,emitted,ids,ended,failed,finished,delivered,pushProbe,pushViolation>>
EOS == /\ pending=0 /\ ~ended /\ ~failed /\ ((Mode="tool" /\ phase="idle" /\ calls=2) \/ (Mode="text" /\ phase="sealed")) /\ ~NativeLimit
 /\ ended' = (TRUE)
 /\ phase' = ("finish")
 /\ event' = ("EOSAccepted")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,failed,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
LimitText == /\ Mode="text" /\ phase="body" /\ NativeLimit /\ Cut#1 /\ pending=0
 /\ ended' = (TRUE)
 /\ finished' = (TRUE)
 /\ phase' = ("final")
 /\ sections' = (sections+1)
 /\ pending' = (2)
 /\ event' = ("LimitTextFinished")
 /\ UNCHANGED <<calls,emitted,ids,failed,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
FinishEOS == /\ phase="finish" /\ ended /\ pending=0 /\ ~failed
 /\ finished' = (TRUE)
 /\ phase' = ("final")
 /\ event' = ("FinishAccepted")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,ended,failed,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
Reject == /\ phase="error" \/ (Cut=1 /\ phase="header") \/ (Cut=2 /\ phase="body" /\ Mode="tool") \/ (NativeLimit /\ Mode="tool" /\ phase="idle" /\ calls=2 /\ pending=0)
 /\ phase' = ("done")
 /\ failed' = (TRUE)
 /\ event' = ("IncompleteRejected")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,ended,finished,delivered,pushProbe,finishProbe,pushViolation,finishViolation>>
Deliver == /\ phase="final" /\ (pending=0 \/ Fault="final")
 /\ phase' = ("done")
 /\ delivered' = (TRUE)
 /\ event' = ("FinalDelivered")
 /\ UNCHANGED <<calls,sections,pending,emitted,ids,ended,failed,finished,pushProbe,finishProbe,pushViolation,finishViolation>>
Next == Begin \/ Body \/ CallEnd \/ TextEnd \/ Drain \/ PendingPush \/ PendingFinish \/ EOS \/ LimitText \/ FinishEOS \/ Reject \/ Deliver
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Next)
PushGate == ~pushViolation
FinishGate == ~finishViolation
FinalDrained == delivered => pending=0
FinalValid == delivered => finished /\ ended /\ ~failed /\ sections>0
Lossless == delivered => Len(emitted)=2*(IF Mode="tool" THEN calls ELSE 1)
Ordered == \A i \in 1..Len(emitted): emitted[i]= <<1+((i-1)\div 2),1+((i-1)%2)>>
IDs == \A i \in 1..Len(ids): ids[i]=History+i-1
CapacityBound == calls<=Capacity
Progress == <>(phase="done")
SeenTool == ~delivered
SeenReject == ~(phase="done" /\ failed)
SeenLimitDrain == ~(delivered /\ NativeLimit /\ Len(emitted)=2)
SeenCollision == ~(Len(ids)>0 /\ History>0)
SeenPending == ~(pushProbe /\ finishProbe)
=============================================================================
