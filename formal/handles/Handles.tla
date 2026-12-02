----------------------- MODULE Handles -----------------------
\* Models: infer_model/session/request.c constructor commit/publication and close.
\* API callers coordinate pointer lifetime; no arbitrary freed aliases enter.
EXTENDS Naturals
CONSTANTS Requests, PrepareFault, Failures, BugParent, BugFailure, BugCount
VARIABLES mlive, weights, mready, slive, nativeS, scharge, spub, sphase, rlive, rcharge, rpub, running, ran, mbusy, sbusy, mc, sc, sb, rb, ms, ss, prep, spawned, attempts, allocs, frees, sf, mf, stop, event
vars == <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,sb,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop,event>>
Init == mlive = TRUE /\ weights = TRUE /\ mready = TRUE /\ slive = FALSE /\ nativeS = FALSE /\ scharge = FALSE /\ spub = FALSE /\ sphase = "none" /\ rlive = FALSE /\ rcharge = FALSE /\ rpub = FALSE /\ running = FALSE /\ ran = FALSE /\ mbusy = FALSE /\ sbusy = FALSE /\ mc = 0 /\ sc = 0 /\ sb = "idle" /\ rb = "idle" /\ ms = "idle" /\ ss = "idle" /\ prep = 0 /\ spawned = FALSE /\ attempts = 0 /\ allocs = 0 /\ frees = 0 /\ sf = 0 /\ mf = 0 /\ stop = FALSE /\ event = "Init"
BeginS == /\ ~stop /\ mlive /\ mready /\ ~mbusy /\ ~spawned
 /\ mbusy' = (TRUE)
 /\ spawned' = (TRUE)
 /\ sb' = ("alloc")
 /\ event' = ("SessionBegin")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,rb,ms,ss,prep,attempts,allocs,frees,sf,mf,stop>>
SAlloc == /\ sb = "alloc"
 /\ slive' = (TRUE)
 /\ sb' = ("commit")
 /\ event' = ("SessionAllocated")
 /\ UNCHANGED <<mlive,weights,mready,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SAbort == /\ sb = "alloc"
 /\ mbusy' = (FALSE)
 /\ sb' = ("idle")
 /\ event' = ("SessionAllocationFailed")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SCommit == /\ sb = "commit"
 /\ scharge' = (TRUE)
 /\ mc' = (mc+1)
 /\ sphase' = ("created")
 /\ sb' = ("unlock")
 /\ event' = ("SessionCharged")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,spub,rlive,rcharge,rpub,running,ran,mbusy,sbusy,sc,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SUnlock == /\ sb = "unlock"
 /\ mbusy' = (FALSE)
 /\ sb' = ("publish")
 /\ event' = ("ParentUnlocked")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SPublish == /\ sb = "publish"
 /\ spub' = (TRUE)
 /\ sb' = ("idle")
 /\ event' = ("SessionPublished")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
Prepare == /\ ~stop /\ spub /\ sphase = "created" /\ ~sbusy /\ prep < 2
 /\ sbusy' = (TRUE)
 /\ prep' = (prep+1)
 /\ sphase' = ("preparing")
 /\ event' = ("Preparing")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,rb,ms,ss,spawned,attempts,allocs,frees,sf,mf,stop>>
Prepared == /\ sphase = "preparing"
 /\ nativeS' = ((PrepareFault \in {0,3} \/ (PrepareFault = 1 /\ prep = 2)))
 /\ sphase' = (IF (PrepareFault = 0 \/ (PrepareFault = 1 /\ prep = 2)) THEN "ready" ELSE IF PrepareFault = 1 THEN "created" ELSE "failed")
 /\ sbusy' = (FALSE)
 /\ event' = ("PreparationReturned")
 /\ UNCHANGED <<mlive,weights,mready,slive,scharge,spub,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
BeginR == /\ ~stop /\ spub /\ sphase = "ready" /\ ~sbusy /\ ~rlive /\ rb = "idle" /\ attempts < Requests
 /\ sbusy' = (TRUE)
 /\ rb' = ("alloc")
 /\ attempts' = (attempts+1)
 /\ event' = ("RequestBegin")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,allocs,frees,sf,mf,stop>>
RAlloc == /\ rb = "alloc"
 /\ rlive' = (TRUE)
 /\ allocs' = (allocs+1)
 /\ rb' = ("commit")
 /\ ran' = (FALSE)
 /\ event' = ("RequestAllocated")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rcharge,rpub,running,mbusy,sbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,frees,sf,mf,stop>>
RAbort == /\ rb = "alloc"
 /\ sbusy' = (FALSE)
 /\ rb' = ("idle")
 /\ event' = ("RequestAllocationFailed")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RReject == /\ rb = "commit"
 /\ rlive' = (FALSE)
 /\ frees' = (frees+1)
 /\ rb' = ("idle")
 /\ sbusy' = (FALSE)
 /\ event' = ("ValidationRejected")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,sf,mf,stop>>
RCommit == /\ rb = "commit"
 /\ rcharge' = (TRUE)
 /\ sc' = (sc+1)
 /\ rb' = ("publish")
 /\ event' = ("RequestCharged")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rpub,running,ran,mbusy,sbusy,mc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RPublish == /\ rb = "publish"
 /\ rpub' = (TRUE)
 /\ rb' = ("unlock")
 /\ event' = ("RequestPublished")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,running,ran,mbusy,sbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RUnlock == /\ rb = "unlock"
 /\ sbusy' = (FALSE)
 /\ rb' = ("idle")
 /\ event' = ("SessionUnlocked")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
Run == /\ ~stop /\ rpub /\ ~ran /\ sphase = "ready" /\ ~sbusy
 /\ running' = (TRUE)
 /\ ran' = (TRUE)
 /\ sbusy' = (TRUE)
 /\ event' = ("RunStarted")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,mbusy,mc,sc,sb,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RunDone == /\ running
 /\ running' = (FALSE)
 /\ sbusy' = (FALSE)
 /\ event' = ("RunReturned")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,ran,mbusy,mc,sc,sb,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
CloseR == /\ rpub /\ ~sbusy /\ ~running /\ rb = "idle"
 /\ sbusy' = (TRUE)
 /\ rb' = ("uncharge")
 /\ event' = ("RequestClose")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RUncharge == /\ rb = "uncharge"
 /\ rcharge' = (FALSE)
 /\ sc' = (IF BugCount THEN sc ELSE sc-1)
 /\ rb' = ("free")
 /\ event' = ("RequestUncharged")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rpub,running,ran,mbusy,sbusy,mc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
RFree == /\ rb = "free"
 /\ rlive' = (FALSE)
 /\ rpub' = (FALSE)
 /\ frees' = (frees+1)
 /\ rb' = ("finish")
 /\ event' = ("RequestFreed")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rcharge,running,ran,mbusy,sbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,sf,mf,stop>>
RFinish == /\ rb = "finish"
 /\ sbusy' = (FALSE)
 /\ rb' = ("idle")
 /\ event' = ("RequestCloseReturned")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,mc,sc,sb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
CloseS == /\ spub /\ ~sbusy /\ ~mbusy /\ sc = 0 /\ ss = "idle"
 /\ sbusy' = (TRUE)
 /\ mbusy' = (TRUE)
 /\ sphase' = ("closing")
 /\ ss' = ("destroy")
 /\ event' = ("SessionClose")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,rlive,rcharge,rpub,running,ran,mc,sc,sb,rb,ms,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SDestroyFail == /\ ss = "destroy" /\ nativeS /\ sf < Failures
 /\ sf' = (sf+1)
 /\ ss' = (IF BugFailure THEN "uncharge" ELSE "idle")
 /\ sbusy' = (BugFailure)
 /\ mbusy' = (BugFailure)
 /\ event' = ("SessionDestroyFailed")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mc,sc,sb,rb,ms,prep,spawned,attempts,allocs,frees,mf,stop>>
SDestroy == /\ ss = "destroy" /\ (~nativeS \/ sf = Failures)
 /\ nativeS' = (FALSE)
 /\ ss' = ("uncharge")
 /\ event' = ("SessionDestroyed")
 /\ UNCHANGED <<mlive,weights,mready,slive,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,sb,rb,ms,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SUncharge == /\ ss = "uncharge"
 /\ scharge' = (FALSE)
 /\ mc' = (mc-1)
 /\ ss' = ("free")
 /\ event' = ("SessionUncharged")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,sc,sb,rb,ms,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
SFree == /\ ss = "free"
 /\ slive' = (FALSE)
 /\ spub' = (FALSE)
 /\ sbusy' = (FALSE)
 /\ mbusy' = (FALSE)
 /\ sphase' = ("closed")
 /\ ss' = ("idle")
 /\ event' = ("SessionFreed")
 /\ UNCHANGED <<mlive,weights,mready,nativeS,scharge,rlive,rcharge,rpub,running,ran,mc,sc,sb,rb,ms,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
CloseM == /\ mlive /\ ~mbusy /\ ms = "idle" /\ (mc = 0 \/ BugParent)
 /\ mbusy' = (TRUE)
 /\ mready' = (FALSE)
 /\ ms' = ("destroy")
 /\ event' = ("ModelClose")
 /\ UNCHANGED <<mlive,weights,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,sb,rb,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
MDestroyFail == /\ ms = "destroy" /\ weights /\ mf < Failures
 /\ mf' = (mf+1)
 /\ mbusy' = (FALSE)
 /\ ms' = ("idle")
 /\ event' = ("ModelDestroyFailed")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,sb,rb,ss,prep,spawned,attempts,allocs,frees,sf,stop>>
MDestroy == /\ ms = "destroy" /\ (~weights \/ mf = Failures)
 /\ weights' = (FALSE)
 /\ ms' = ("free")
 /\ event' = ("ModelWeightsDestroyed")
 /\ UNCHANGED <<mlive,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,sb,rb,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
MFree == /\ ms = "free"
 /\ mlive' = (FALSE)
 /\ mbusy' = (FALSE)
 /\ ms' = ("idle")
 /\ event' = ("ModelFreed")
 /\ UNCHANGED <<weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,sbusy,mc,sc,sb,rb,ss,prep,spawned,attempts,allocs,frees,sf,mf,stop>>
Stop == /\ ~stop
 /\ stop' = (TRUE)
 /\ event' = ("StopRequested")
 /\ UNCHANGED <<mlive,weights,mready,slive,nativeS,scharge,spub,sphase,rlive,rcharge,rpub,running,ran,mbusy,sbusy,mc,sc,sb,rb,ms,ss,prep,spawned,attempts,allocs,frees,sf,mf>>
Next == BeginS \/ SAlloc \/ SAbort \/ SCommit \/ SUnlock \/ SPublish \/ Prepare \/ Prepared \/ BeginR \/ RAlloc \/ RAbort \/ RReject \/ RCommit \/ RPublish \/ RUnlock \/ Run \/ RunDone \/ CloseR \/ RUncharge \/ RFree \/ RFinish \/ CloseS \/ SDestroyFail \/ SDestroy \/ SUncharge \/ SFree \/ CloseM \/ MDestroyFail \/ MDestroy \/ MFree \/ Stop
ParentLifetime == slive => mlive /\ weights
NativeLifetime == nativeS => slive
RequestLifetime == rlive => slive
ChildConservation == mc = (IF scharge THEN 1 ELSE 0) /\ sc = (IF rcharge THEN 1 ELSE 0)
PublishedLive == (spub => slive) /\ (rpub => rlive)
RunLive == running => rlive /\ slive /\ nativeS /\ sbusy
AllocationBalance == allocs = frees + (IF rlive THEN 1 ELSE 0)
SeenRun == ~running
SeenRetained == sf = 0
SeenUnpublished == ~(scharge /\ ~spub /\ ~mbusy)
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(SAlloc) /\ WF_vars(SAbort) /\ WF_vars(SCommit) /\ WF_vars(SUnlock) /\ WF_vars(SPublish) /\ WF_vars(Prepared) /\ WF_vars(RAlloc) /\ WF_vars(RAbort) /\ WF_vars(RReject) /\ WF_vars(RCommit) /\ WF_vars(RPublish) /\ WF_vars(RUnlock) /\ WF_vars(RunDone) /\ WF_vars(CloseR) /\ WF_vars(RUncharge) /\ WF_vars(RFree) /\ WF_vars(RFinish) /\ WF_vars(CloseS) /\ WF_vars(SDestroyFail) /\ WF_vars(SDestroy) /\ WF_vars(SUncharge) /\ WF_vars(SFree) /\ WF_vars(CloseM) /\ WF_vars(MDestroyFail) /\ WF_vars(MDestroy) /\ WF_vars(MFree)
Progress == stop ~> ~mlive
==============================================================
