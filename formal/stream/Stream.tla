----------------------- MODULE Stream -----------------------
\* Models single-owner stream_finish/reset/flush and synchronous callback reentry.
\* UTF-8/stop decoding is abstracted by a retained prefix and partial-codepoint flag;
\* actual partition bytes are checked separately against C and independent oracles.
EXTENDS Naturals
CONSTANTS Strict, Partial, Prefix, Stop, BugReentry, BugReset, BugSeal, BugCount
VARIABLES phase, reason, carry, pending, batch, count, sent, epoch, attempt, cbEpoch, callbackSeen, reentered, event
vars == <<phase,reason,carry,pending,batch,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered,event>>
Init == phase="idle" /\ reason="RUN" /\ carry=Partial /\ pending=Prefix /\ batch=0 /\ count=0 /\ sent=0 /\ epoch=1 /\ attempt=0 /\ cbEpoch=0 /\ callbackSeen=FALSE /\ reentered=FALSE /\ event="Created"
Begin == /\ phase="idle" /\ epoch=1 /\ attempt<2
 /\ phase' = ("unicode")
 /\ attempt' = (attempt+1)
 /\ event' = ("FinishCalled")
 /\ UNCHANGED <<reason,carry,pending,batch,count,sent,epoch,cbEpoch,callbackSeen,reentered>>
Unicode == /\ phase="unicode"
 /\ reason' = (IF reason="RUN" /\ carry /\ Strict THEN "ERROR" ELSE reason)
 /\ pending' = (IF reason="RUN" /\ carry /\ ~Strict THEN pending+3 ELSE pending)
 /\ carry' = (FALSE)
 /\ phase' = ("filter")
 /\ event' = ("UnicodeFinished")
 /\ UNCHANGED <<batch,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Filter == /\ phase="filter"
 /\ batch' = (IF reason="RUN" THEN pending ELSE 0)
 /\ pending' = (IF reason="RUN" THEN 0 ELSE pending)
 /\ phase' = ("publish")
 /\ event' = ("PrefixFiltered")
 /\ UNCHANGED <<reason,carry,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Publish == /\ phase="publish"
 /\ count' = (IF reason="RUN" /\ ~BugCount THEN count+batch ELSE count)
 /\ cbEpoch' = (epoch)
 /\ phase' = (IF reason="RUN" /\ batch>0 THEN "callback" ELSE "seal")
 /\ event' = ("CounterPublished")
 /\ UNCHANGED <<reason,carry,pending,batch,sent,epoch,attempt,callbackSeen,reentered>>
Callback == /\ phase="callback"
 /\ sent' = (sent+batch)
 /\ batch' = (0)
 /\ callbackSeen' = (TRUE)
 /\ phase' = ("return")
 /\ event' = ("CallbackEntered")
 /\ UNCHANGED <<reason,carry,pending,count,epoch,attempt,cbEpoch,reentered>>
Reentry == /\ phase="return" /\ ~reentered
 /\ reentered' = (TRUE)
 /\ epoch' = (IF BugReentry THEN epoch+1 ELSE epoch)
 /\ event' = (IF BugReentry THEN "ReentryMutated" ELSE "ReentryRefused")
 /\ UNCHANGED <<phase,reason,carry,pending,batch,count,sent,attempt,cbEpoch,callbackSeen>>
Return == /\ phase="return"
 /\ reason' = (IF Stop THEN "CALLBACK" ELSE reason)
 /\ phase' = ("seal")
 /\ event' = ("CallbackReturned")
 /\ UNCHANGED <<carry,pending,batch,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Seal == /\ phase="seal"
 /\ reason' = (IF reason="RUN" \/ BugSeal THEN "LENGTH" ELSE reason)
 /\ phase' = ("idle")
 /\ event' = ("Finished")
 /\ UNCHANGED <<carry,pending,batch,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Reset == /\ phase="idle" /\ epoch=1 /\ attempt=2
 /\ epoch' = (2)
 /\ reason' = ("RUN")
 /\ carry' = (IF BugReset THEN carry ELSE FALSE)
 /\ pending' = (IF BugReset THEN pending ELSE 0)
 /\ batch' = (0)
 /\ count' = (0)
 /\ sent' = (0)
 /\ reentered' = (FALSE)
 /\ phase' = ("probe")
 /\ event' = ("Reset")
 /\ UNCHANGED <<attempt,cbEpoch,callbackSeen>>
Probe == /\ phase="probe"
 /\ batch' = (pending+1)
 /\ pending' = (0)
 /\ phase' = ("publish")
 /\ event' = ("NewGenerationProbe")
 /\ UNCHANGED <<reason,carry,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Done == /\ phase="idle" /\ epoch=2
 /\ phase' = ("done")
 /\ event' = ("Completed")
 /\ UNCHANGED <<reason,carry,pending,batch,count,sent,epoch,attempt,cbEpoch,callbackSeen,reentered>>
Next == Begin \/ Unicode \/ Filter \/ Publish \/ Callback \/ Reentry \/ Return \/ Seal \/ Reset \/ Probe \/ Done
CallbackOwner == phase="return" => cbEpoch=epoch
CountMatches == phase \in {"idle","return","done"} => count=sent
StopDisposition == epoch=1 /\ phase="idle" /\ callbackSeen /\ Stop => reason="CALLBACK"
ErrorSticky == epoch=1 /\ phase="idle" /\ attempt>0 /\ Strict /\ Partial => reason="ERROR"
FreshGeneration == epoch=2 => pending=0 /\ ~carry /\ count<=1 /\ sent<=1
SeenCallback == ~callbackSeen
SeenError == reason#"ERROR"
SeenReentry == ~reentered
SeenReset == epoch=1
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Next)
Progress == <>(phase="done")
==============================================================
