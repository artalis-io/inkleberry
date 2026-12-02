----------------------- MODULE Prefix -----------------------
\* Models: infer_request.c scope_begin/run/seal/reset; infer_session.c clear.
\* Session busy lease serializes requests and explicit clear. Native cache
\* operations are returning boundary contracts, not kernel semantics.
EXTENDS Naturals
CONSTANTS Requests, Failure, BugScope, BugReset, BugLease
VARIABLES owner, cached, enabled, ready, poisoned, lease, step, req, count, cancelled, sealed, failed, badCross, badLease, reused, event
vars == <<owner,cached,enabled,ready,poisoned,lease,step,req,count,cancelled,sealed,failed,badCross,badLease,reused,event>>
Init == owner = 0 /\ cached = 0 /\ enabled = FALSE /\ ready = TRUE /\ poisoned = FALSE /\ lease = FALSE /\ step = "idle" /\ req = 0 /\ count = 0 /\ cancelled = FALSE /\ sealed = FALSE /\ failed = FALSE /\ badCross = FALSE /\ badLease = FALSE /\ reused = FALSE /\ event = "Init"
Acquire(p) == /\ ~lease /\ ready /\ count < Requests
 /\ lease' = (TRUE)
 /\ step' = ("scope")
 /\ req' = (p)
 /\ count' = (count+1)
 /\ cancelled' = (FALSE)
 /\ sealed' = (FALSE)
 /\ failed' = (FALSE)
 /\ event' = ("Acquired")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,badCross,badLease,reused>>
Cancel == /\ lease /\ ~sealed /\ ~cancelled
 /\ cancelled' = (TRUE)
 /\ event' = ("Cancelled")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,lease,step,req,count,sealed,failed,badCross,badLease,reused>>
Scope == /\ step = "scope"
 /\ step' = (IF cancelled THEN "seal" ELSE IF req # 0 /\ req = owner THEN "generate" ELSE "disable")
 /\ reused' = (reused \/ (req # 0 /\ req = owner /\ cached # 0 /\ ~cancelled))
 /\ event' = ("ScopeChecked")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,lease,req,count,cancelled,sealed,failed,badCross,badLease>>
Disable == /\ step = "disable"
 /\ owner' = (IF (BugScope /\ cached # 0) THEN req ELSE 0)
 /\ cached' = (IF (BugScope /\ cached # 0) \/ Failure = 1 THEN cached ELSE 0)
 /\ enabled' = (IF (BugScope /\ cached # 0) \/ Failure = 1 THEN enabled ELSE FALSE)
 /\ failed' = (~(BugScope /\ cached # 0) /\ Failure = 1)
 /\ step' = (IF (BugScope /\ cached # 0) THEN "generate" ELSE IF Failure = 1 THEN "seal" ELSE IF req = 0 THEN "generate" ELSE "enable")
 /\ event' = ("DisableReturned")
 /\ UNCHANGED <<ready,poisoned,lease,req,count,cancelled,sealed,badCross,badLease,reused>>
Enable == /\ step = "enable"
 /\ owner' = (IF Failure = 2 THEN 0 ELSE req)
 /\ enabled' = (Failure # 2)
 /\ failed' = (Failure = 2)
 /\ step' = (IF Failure = 2 THEN "seal" ELSE "generate")
 /\ event' = ("EnableReturned")
 /\ UNCHANGED <<cached,ready,poisoned,lease,req,count,cancelled,sealed,badCross,badLease,reused>>
Generate == /\ step = "generate"
 /\ badCross' = (badCross \/ (~cancelled /\ enabled /\ cached # 0 /\ cached # req))
 /\ step' = (IF cancelled THEN "seal" ELSE "native")
 /\ event' = ("Generate")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,lease,req,count,cancelled,sealed,failed,badLease,reused>>
NativeFinish == /\ step = "native"
 /\ cached' = (IF enabled THEN req ELSE 0)
 /\ ready' = (Failure # 3)
 /\ poisoned' = (Failure = 3)
 /\ failed' = (Failure = 3)
 /\ step' = ("seal")
 /\ event' = ("NativeFinished")
 /\ UNCHANGED <<owner,enabled,lease,req,count,cancelled,sealed,badCross,badLease,reused>>
Seal == /\ step = "seal"
 /\ sealed' = (TRUE)
 /\ step' = (IF (cancelled \/ failed) /\ ready THEN "reset" ELSE "release")
 /\ event' = ("Sealed")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,lease,req,count,cancelled,failed,badCross,badLease,reused>>
Reset == /\ step = "reset"
 /\ owner' = (0)
 /\ cached' = (IF Failure = 4 THEN cached ELSE 0)
 /\ ready' = (Failure # 4 \/ BugReset)
 /\ poisoned' = (Failure = 4)
 /\ step' = ("release")
 /\ event' = ("ResetReturned")
 /\ UNCHANGED <<enabled,lease,req,count,cancelled,sealed,failed,badCross,badLease,reused>>
Release == /\ step = "release"
 /\ lease' = (FALSE)
 /\ step' = ("idle")
 /\ event' = ("Released")
 /\ UNCHANGED <<owner,cached,enabled,ready,poisoned,req,count,cancelled,sealed,failed,badCross,badLease,reused>>
Clear == /\ ~lease /\ ready
 /\ owner' = (IF Failure = 1 THEN owner ELSE 0)
 /\ cached' = (IF Failure = 1 THEN cached ELSE 0)
 /\ enabled' = (IF Failure = 1 THEN enabled ELSE FALSE)
 /\ event' = ("ExplicitClear")
 /\ UNCHANGED <<ready,poisoned,lease,step,req,count,cancelled,sealed,failed,badCross,badLease,reused>>
ConcurrentClear == /\ lease /\ BugLease
 /\ owner' = (0)
 /\ cached' = (0)
 /\ enabled' = (FALSE)
 /\ badLease' = (TRUE)
 /\ event' = ("ConcurrentClear")
 /\ UNCHANGED <<ready,poisoned,lease,step,req,count,cancelled,sealed,failed,badCross,reused>>
Next == (\E p \in 0..2 : Acquire(p)) \/ (Cancel) \/ (Scope) \/ (Disable) \/ (Enable) \/ (Generate) \/ (NativeFinish) \/ (Seal) \/ (Reset) \/ (Release) \/ (Clear) \/ (ConcurrentClear)
NoCrossScope == ~badCross
NoConcurrentClear == ~badLease
PoisonedFenced == ~lease => ~(poisoned /\ ready)
ReadyOwner == ready /\ ~lease /\ cached # 0 => cached = owner
SeenReuse == ~reused
SeenPoison == ~poisoned
SeenCancel == ~cancelled
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Scope) /\ WF_vars(Disable) /\ WF_vars(Enable) /\ WF_vars(Generate) /\ WF_vars(NativeFinish) /\ WF_vars(Seal) /\ WF_vars(Reset) /\ WF_vars(Release)
Progress == lease ~> ~lease
==============================================================
