----------------------- MODULE Deadlines -----------------------
\* One serialized loop, one worker; gate pins native cancel against close.
\* Clock is relative to admission; queue cutoff 1 and total cutoff 2.
\* Native seal/cancellation semantics are the earlier cancellation contract.
EXTENDS Naturals
CONSTANTS Cause, CloseFails, Emit, Detach, Fault
VARIABLES phase, clock, reason, first, late, lostRace, nativeCancelled, nativeSealed, nativeResult, started, handle, published, sealed, terminal, done, detached, released, failures, terminals, gate, lpc, prior, callback, cancelledAccepted, settled, queuedEnded, event
vars == <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded,event>>
Init == phase="queued" /\ clock=0 /\ reason=0 /\ first=0 /\ late=0 /\ lostRace=FALSE /\ nativeCancelled=FALSE /\ nativeSealed=FALSE /\ nativeResult=0 /\ started=FALSE /\ handle=FALSE /\ published=FALSE /\ sealed=FALSE /\ terminal=FALSE /\ done=FALSE /\ detached=FALSE /\ released=FALSE /\ failures=0 /\ terminals=0 /\ gate="free" /\ lpc="idle" /\ prior=0 /\ callback=FALSE /\ cancelledAccepted=FALSE /\ settled=0 /\ queuedEnded=FALSE /\ event="Started"
Stop(old,new) == IF old=0 \/ Fault="overwrite" THEN new ELSE old
First(old,new) == IF old=0 THEN new ELSE old
Clock == /\ clock<3
 /\ clock' = (clock+1)
 /\ event' = ("ClockAdvanced")
 /\ UNCHANGED <<phase,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
QueueEnd == /\ phase="queued" /\ (clock>=1 \/ Cause=1)
 /\ phase' = ("terminal")
 /\ reason' = (IF clock>=1 THEN 2 ELSE 1)
 /\ first' = (IF clock>=1 THEN 2 ELSE 1)
 /\ terminal' = (TRUE)
 /\ done' = (TRUE)
 /\ terminals' = (1)
 /\ sealed' = (TRUE)
 /\ lpc' = ("done")
 /\ queuedEnded' = (TRUE)
 /\ event' = ("QueuedEnded")
 /\ UNCHANGED <<clock,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,detached,released,failures,gate,prior,callback,cancelledAccepted,settled>>
Dispatch == /\ phase="queued" /\ clock<1
 /\ phase' = ("check-create")
 /\ event' = ("Dispatched")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
CheckCreate == /\ phase="check-create"
 /\ phase' = (IF reason#0 \/ clock>=2 THEN "unrun" ELSE "create")
 /\ reason' = (IF clock>=2 THEN Stop(reason,2) ELSE reason)
 /\ first' = (IF clock>=2 THEN First(first,2) ELSE first)
 /\ event' = ("CreateChecked")
 /\ UNCHANGED <<clock,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Create == /\ phase="create"
 /\ handle' = (TRUE)
 /\ phase' = ("publish")
 /\ event' = ("NativeCreated")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Publish == /\ phase="publish" /\ gate="free"
 /\ published' = (TRUE)
 /\ phase' = ("check-run")
 /\ event' = ("NativePublished")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
CheckRun == /\ phase="check-run"
 /\ phase' = (IF reason#0 \/ clock>=2 THEN "unrun" ELSE "run")
 /\ reason' = (IF clock>=2 THEN Stop(reason,2) ELSE reason)
 /\ first' = (IF clock>=2 THEN First(first,2) ELSE first)
 /\ event' = ("RunChecked")
 /\ UNCHANGED <<clock,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
NativeStart == /\ phase="run"
 /\ started' = (TRUE)
 /\ phase' = ("running")
 /\ event' = ("NativeStarted")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Callback == /\ phase="running" /\ ~nativeSealed /\ ~callback /\ Emit /\ (reason#0 \/ clock>=2)
 /\ reason' = (IF clock>=2 THEN Stop(reason,2) ELSE reason)
 /\ first' = (IF clock>=2 THEN First(first,2) ELSE first)
 /\ nativeCancelled' = (TRUE)
 /\ callback' = (TRUE)
 /\ event' = ("CallbackCancelled")
 /\ UNCHANGED <<phase,clock,late,lostRace,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,cancelledAccepted,settled,queuedEnded>>
NativeSeal == /\ phase="running" /\ ~nativeSealed
 /\ nativeSealed' = (TRUE)
 /\ nativeResult' = (IF nativeCancelled THEN 2 ELSE 1)
 /\ event' = ("NativeSealed")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
NativeReturn == /\ phase="running" /\ nativeSealed
 /\ phase' = ("result")
 /\ event' = ("NativeReturned")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
LoopLock == /\ phase#"queued" /\ ~terminal /\ lpc="idle" /\ gate="free" /\ (Cause=1 \/ clock>=2)
 /\ gate' = ("loop")
 /\ lpc' = ("read")
 /\ event' = ("CancelLocked")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,prior,callback,cancelledAccepted,settled,queuedEnded>>
LoopRead == /\ lpc="read"
 /\ prior' = (reason)
 /\ lpc' = ("stop")
 /\ event' = ("PriorObserved")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,callback,cancelledAccepted,settled,queuedEnded>>
LoopStop == /\ lpc="stop"
 /\ reason' = (IF sealed THEN reason ELSE Stop(reason,Cause))
 /\ first' = (IF sealed THEN first ELSE First(first,Cause))
 /\ lpc' = ("reply")
 /\ event' = ("StopRequested")
 /\ UNCHANGED <<phase,clock,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,prior,callback,cancelledAccepted,settled,queuedEnded>>
LoopReply == /\ lpc="reply"
 /\ nativeCancelled' = (nativeCancelled \/ (~sealed /\ published /\ ~nativeSealed))
 /\ cancelledAccepted' = (~sealed /\ published /\ ~nativeSealed)
 /\ late' = (IF ~sealed /\ published /\ nativeSealed /\ prior=0 /\ Fault#"lost-late" THEN Cause ELSE late)
 /\ lostRace' = (lostRace \/ (~sealed /\ published /\ nativeSealed /\ prior=0))
 /\ lpc' = ("unlock")
 /\ event' = ("CancelReplied")
 /\ UNCHANGED <<phase,clock,reason,first,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,prior,callback,settled,queuedEnded>>
LoopUnlock == /\ lpc="unlock"
 /\ gate' = ("free")
 /\ lpc' = ("done")
 /\ event' = ("CancelUnlocked")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,prior,callback,cancelledAccepted,settled,queuedEnded>>
SealUnrun == /\ phase="unrun" /\ gate="free"
 /\ sealed' = (TRUE)
 /\ published' = (FALSE)
 /\ nativeResult' = (1)
 /\ settled' = (reason)
 /\ phase' = ("close")
 /\ event' = ("UnrunSealed")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,started,handle,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,queuedEnded>>
ClearReason == IF late#0 /\ (nativeResult=1 \/ Fault="clear-cancelled") /\ reason=late THEN 0 ELSE reason
SettledReason == IF nativeResult=2 /\ ClearReason=0 THEN 3 ELSE ClearReason
SealResult == /\ phase="result" /\ gate="free"
 /\ sealed' = (TRUE)
 /\ published' = (FALSE)
 /\ reason' = (SettledReason)
 /\ settled' = (SettledReason)
 /\ phase' = ("close")
 /\ event' = ("CompletionSettled")
 /\ UNCHANGED <<clock,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,queuedEnded>>
Close == /\ phase="close"
 /\ handle' = (IF handle /\ failures<CloseFails THEN TRUE ELSE FALSE)
 /\ failures' = (IF handle /\ failures<CloseFails THEN failures+1 ELSE failures)
 /\ reason' = (IF handle /\ failures<CloseFails THEN Stop(reason,3) ELSE reason)
 /\ phase' = ("publish-terminal")
 /\ event' = ("CloseAttempted")
 /\ UNCHANGED <<clock,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,published,sealed,terminal,done,detached,released,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Terminal == /\ phase="publish-terminal"
 /\ terminal' = (TRUE)
 /\ terminals' = (terminals+1)
 /\ phase' = ("terminal")
 /\ event' = ("TerminalPublished")
 /\ UNCHANGED <<clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,done,detached,released,failures,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
RetryClose == /\ phase="terminal" /\ handle
 /\ handle' = (FALSE)
 /\ event' = ("CleanupRetried")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,published,sealed,terminal,done,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Finish == /\ phase="terminal" /\ ~handle /\ ~done
 /\ done' = (TRUE)
 /\ event' = ("CleanupCompleted")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,detached,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
DetachClient == /\ ~detached /\ Detach /\ lpc="done"
 /\ detached' = (TRUE)
 /\ event' = ("ClientDetached")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,released,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
Release == /\ detached /\ ~released /\ (IF Fault="early-release" THEN terminal ELSE done)
 /\ released' = (TRUE)
 /\ event' = ("EnvelopeReleased")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,failures,terminals,gate,lpc,prior,callback,cancelledAccepted,settled,queuedEnded>>
NoStop == /\ terminal /\ lpc="idle"
 /\ lpc' = ("done")
 /\ event' = ("StopNotNeeded")
 /\ UNCHANGED <<phase,clock,reason,first,late,lostRace,nativeCancelled,nativeSealed,nativeResult,started,handle,published,sealed,terminal,done,detached,released,failures,terminals,gate,prior,callback,cancelledAccepted,settled,queuedEnded>>
Next == Clock \/ QueueEnd \/ Dispatch \/ CheckCreate \/ Create \/ Publish \/ CheckRun \/ NativeStart \/ Callback \/ NativeSeal \/ NativeReturn \/ LoopLock \/ LoopRead \/ LoopStop \/ LoopReply \/ LoopUnlock \/ SealUnrun \/ SealResult \/ Close \/ Terminal \/ RetryClose \/ Finish \/ DetachClient \/ Release \/ NoStop
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Next)
FirstCause == ~sealed => reason=first
CancelledCause == sealed /\ nativeResult=2 => reason=first
SettlementValid == sealed /\ started => settled=(IF lostRace /\ nativeResult=1 THEN 0 ELSE first)
CleanupOwnership == released => done /\ ~handle /\ terminal
OneTerminal == terminals<=1
NoQueuedRun == queuedEnded => ~started /\ ~handle /\ terminal /\ done
NativeContract == nativeSealed /\ cancelledAccepted => nativeResult=2
Progress == <>(done /\ (Detach => released))
SeenLateSuccess == ~(terminal /\ lostRace /\ nativeResult=1 /\ reason=0)
SeenCallbackLate == ~(terminal /\ callback /\ lostRace /\ nativeResult=2)
SeenCloseRetention == ~(terminal /\ handle /\ detached /\ ~done)
SeenQueuedExpiry == ~(terminal /\ ~started /\ first=2)
SeenAcceptedDeadline == ~(terminal /\ cancelledAccepted /\ first=2 /\ nativeResult=2)
=============================================================================
