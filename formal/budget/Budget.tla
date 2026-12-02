----------------------- MODULE Budget -----------------------
\* Models infer.c local_budget_allocate/release: each CAS is atomic, upstream
\* calls can block/fail, and a nested allocator reserves its own private header.
EXTENDS Naturals, FiniteSets
CONSTANTS Actors, Depth, Limit, Header, Payload, BugCAS, BugHeader, BugRollback, BugEarly
VARIABLES live, reserved, phase, level, snapshot, spurious, physical, event
levels == 1..Depth
vars == <<live,reserved,phase,level,snapshot,spurious,physical,event>>
Cost(l) == Payload+l*Header
Charge(l) == IF BugHeader THEN Payload ELSE Cost(l)
Init == /\ live=[l \in levels |-> 0] /\ reserved=[a \in Actors |-> {}]
 /\ phase=[a \in Actors |-> "read"] /\ level=[a \in Actors |-> 1]
 /\ snapshot=[a \in Actors |-> 0] /\ spurious=[a \in Actors |-> 0]
 /\ physical=[a \in Actors |-> FALSE] /\ event="Initialized"
Read(a) == /\ phase[a]="read"
 /\ snapshot'=[snapshot EXCEPT ![a]=live[level[a]]]
 /\ phase'=[phase EXCEPT ![a]="cas"] /\ event'="SnapshotRead"
 /\ UNCHANGED <<live,reserved,level,spurious,physical>>
Reject(a) == /\ phase[a]="cas" /\ snapshot[a]+Charge(level[a])>Limit
 /\ phase'=[phase EXCEPT ![a]=(IF level[a]=1 THEN "done" ELSE "refund")]
 /\ level'=[level EXCEPT ![a]=@-1] /\ event'="CapacityRejected"
 /\ UNCHANGED <<live,reserved,snapshot,spurious,physical>>
Spurious(a) == /\ phase[a]="cas" /\ snapshot[a]+Charge(level[a])<=Limit /\ spurious[a]=0
 /\ spurious'=[spurious EXCEPT ![a]=1] /\ event'="SpuriousCAS"
 /\ UNCHANGED <<live,reserved,phase,level,snapshot,physical>>
Retry(a) == /\ phase[a]="cas" /\ snapshot[a]+Charge(level[a])<=Limit
 /\ snapshot[a]#live[level[a]]
 /\ snapshot'=[snapshot EXCEPT ![a]=live[level[a]]] /\ event'="CASRetry"
 /\ UNCHANGED <<live,reserved,phase,level,spurious,physical>>
Reserve(a) == /\ phase[a]="cas" /\ snapshot[a]+Charge(level[a])<=Limit
 /\ (snapshot[a]=live[level[a]] \/ BugCAS)
 /\ live'=[live EXCEPT ![level[a]]=snapshot[a]+Charge(level[a])]
 /\ reserved'=[reserved EXCEPT ![a]=@ \cup {level[a]}]
 /\ phase'=[phase EXCEPT ![a]=(IF level[a]=Depth THEN "upstream" ELSE "read")]
 /\ level'=[level EXCEPT ![a]=(IF @=Depth THEN @ ELSE @+1)]
 /\ event'="Reserved" /\ UNCHANGED <<snapshot,spurious,physical>>
Allocate(a) == /\ phase[a]="upstream"
 /\ physical'=[physical EXCEPT ![a]=TRUE] /\ phase'=[phase EXCEPT ![a]="owned"]
 /\ event'="UpstreamAllocated" /\ UNCHANGED <<live,reserved,level,snapshot,spurious>>
Fail(a) == /\ phase[a]="upstream" /\ phase'=[phase EXCEPT ![a]="refund"]
 /\ event'="UpstreamFailed" /\ UNCHANGED <<live,reserved,level,snapshot,spurious,physical>>
Release(a) == /\ phase[a]="owned"
 /\ phase'=[phase EXCEPT ![a]=(IF BugEarly THEN "refund" ELSE "free")]
 /\ event'="ReleaseCalled" /\ UNCHANGED <<live,reserved,level,snapshot,spurious,physical>>
PhysicalFree(a) == /\ phase[a]="free"
 /\ physical'=[physical EXCEPT ![a]=FALSE] /\ phase'=[phase EXCEPT ![a]="refund"]
 /\ event'="UpstreamFreed" /\ UNCHANGED <<live,reserved,level,snapshot,spurious>>
Refund(a) == /\ phase[a]="refund" /\ level[a] \in reserved[a]
 /\ live'=[live EXCEPT ![level[a]]=(IF BugRollback THEN @ ELSE @-Charge(level[a]))]
 /\ reserved'=[reserved EXCEPT ![a]=@ \ {level[a]}]
 /\ phase'=[phase EXCEPT ![a]=(IF level[a]=1 THEN "done" ELSE "refund")]
 /\ level'=[level EXCEPT ![a]=@-1] /\ event'="Refunded"
 /\ UNCHANGED <<snapshot,spurious,physical>>
Next == \E a \in Actors: Read(a) \/ Reject(a) \/ Spurious(a) \/ Retry(a) \/ Reserve(a) \/ Allocate(a) \/ Fail(a) \/ Release(a) \/ PhysicalFree(a) \/ Refund(a)
Accounting == \A l \in levels: live[l]=Cardinality({a \in Actors:l \in reserved[a]})*Cost(l)
WithinBudget == \A l \in levels: live[l]<=Limit
PhysicalCovered == \A a \in Actors: physical[a] => reserved[a]=levels
DoneClean == \A a \in Actors: phase[a]="done" => reserved[a]={} /\ ~physical[a]
SeenPending == ~\E a \in Actors: phase[a]="upstream" /\ reserved[a]=levels /\ ~physical[a]
SeenRetry == event#"CASRetry"
SeenRollback == ~(event="Refunded" /\ (\E a \in Actors:phase[a]="refund"))
SeenRelease == event#"UpstreamFreed"
Spec == Init /\ [][Next]_vars
Fair == Spec /\ (\A a \in Actors: WF_vars(Read(a)) /\ WF_vars(Reject(a)) /\ WF_vars(Retry(a)) /\ WF_vars(Reserve(a)) /\ WF_vars(Allocate(a) \/ Fail(a)) /\ WF_vars(Release(a)) /\ WF_vars(PhysicalFree(a)) /\ WF_vars(Refund(a)))
Progress == <>(\A a \in Actors:phase[a]="done")
==============================================================
