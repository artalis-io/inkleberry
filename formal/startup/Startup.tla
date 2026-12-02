----------------------- MODULE Startup -----------------------
\* Models: apps/serve/serve.c ifn_serve_worker and main publication/join/dlclose;
\* src/serving/core.c worker_bind. Gates/call returns are action boundaries.
EXTENDS Naturals
CONSTANTS Failure, Hang, EarlyReady, UnsafeUnload, CloseAfterFailure
VARIABLES stage, model, session, failed, boot, published, stop, observedStop, handoff, bindingDone, bound, ready, closedSession, closedModel, exited, joined, moduleLive, event
vars == <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive,event>>
Init == stage = 0 /\ model = FALSE /\ session = FALSE /\ failed = FALSE /\ boot = FALSE /\ published = FALSE /\ stop = FALSE /\ observedStop = FALSE /\ handoff = FALSE /\ bindingDone = FALSE /\ bound = FALSE /\ ready = FALSE /\ closedSession = FALSE /\ closedModel = FALSE /\ exited = FALSE /\ joined = FALSE /\ moduleLive = TRUE /\ event = "Init"
Advance == /\ stage < 7 /\ ~failed /\ ~Hang
 /\ stage' = (stage+1)
 /\ model' = (model \/ (stage+1 = 4 /\ Failure # 4))
 /\ session' = (session \/ (stage+1 = 6 /\ Failure # 6))
 /\ failed' = (Failure = stage+1)
 /\ event' = (IF Failure = stage+1 THEN "StageFailed" ELSE "StageCompleted")
 /\ UNCHANGED <<boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
Boot == /\ ~boot /\ (stage = 7 \/ failed)
 /\ boot' = (TRUE)
 /\ event' = ("Booted")
 /\ UNCHANGED <<stage,model,session,failed,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
Stop == /\ ~stop /\ ~exited
 /\ stop' = (TRUE)
 /\ event' = ("StopRequested")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
Publish == /\ boot /\ ~failed /\ ~stop /\ ~published
 /\ published' = (TRUE)
 /\ event' = ("Published")
 /\ UNCHANGED <<stage,model,session,failed,boot,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
Handoff == /\ boot /\ ~handoff /\ (failed \/ published \/ stop)
 /\ handoff' = (TRUE)
 /\ observedStop' = (stop)
 /\ event' = ("StopSnapshot")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,bindingDone,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
SkipBind == /\ handoff /\ observedStop /\ ~bindingDone
 /\ bindingDone' = (TRUE)
 /\ event' = ("BindingSkipped")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bound,ready,closedSession,closedModel,exited,joined,moduleLive>>
Bind == /\ handoff /\ ~observedStop /\ ~failed /\ ~bindingDone
 /\ bindingDone' = (TRUE)
 /\ bound' = (Failure # 8)
 /\ failed' = (Failure = 8)
 /\ event' = (IF Failure = 8 THEN "BindFailed" ELSE "Bound")
 /\ UNCHANGED <<stage,model,session,boot,published,stop,observedStop,handoff,ready,closedSession,closedModel,exited,joined,moduleLive>>
Ready == /\ published /\ ~observedStop /\ ~failed /\ ~ready /\ (bound \/ EarlyReady)
 /\ ready' = (TRUE)
 /\ event' = ("Ready")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,closedSession,closedModel,exited,joined,moduleLive>>
Unbind == /\ stop /\ bound
 /\ bound' = (FALSE)
 /\ ready' = (FALSE)
 /\ event' = ("Unbound")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,closedSession,closedModel,exited,joined,moduleLive>>
CloseSession == /\ handoff /\ bindingDone /\ stop /\ ~bound /\ ~failed /\ session /\ ~closedSession
 /\ session' = (Failure = 9)
 /\ closedSession' = (Failure # 9)
 /\ failed' = (Failure = 9)
 /\ event' = (IF Failure = 9 THEN "SessionCloseFailed" ELSE "SessionClosed")
 /\ UNCHANGED <<stage,model,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedModel,exited,joined,moduleLive>>
CloseModel == /\ handoff /\ bindingDone /\ stop /\ ~bound /\ model /\ ~closedModel /\ ((~failed /\ ~session) \/ (CloseAfterFailure /\ Failure = 9 /\ failed))
 /\ model' = (Failure = 10)
 /\ closedModel' = (Failure # 10)
 /\ failed' = (failed \/ Failure = 10)
 /\ event' = (IF Failure = 10 THEN "ModelCloseFailed" ELSE "ModelClosed")
 /\ UNCHANGED <<stage,session,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,exited,joined,moduleLive>>
Exit == /\ handoff /\ ~bound /\ ~exited /\ (failed \/ (bindingDone /\ stop /\ ~model /\ ~session))
 /\ exited' = (TRUE)
 /\ ready' = (FALSE)
 /\ event' = ("WorkerExited")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,closedSession,closedModel,joined,moduleLive>>
Join == /\ exited /\ ~joined
 /\ joined' = (TRUE)
 /\ event' = ("Joined")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,moduleLive>>
Unload == /\ exited /\ moduleLive /\ ((joined /\ ~failed /\ ~model /\ ~session) \/ (joined /\ UnsafeUnload))
 /\ moduleLive' = (FALSE)
 /\ event' = ("ModuleUnloaded")
 /\ UNCHANGED <<stage,model,session,failed,boot,published,stop,observedStop,handoff,bindingDone,bound,ready,closedSession,closedModel,exited,joined>>
Next == Advance \/ Boot \/ Stop \/ Publish \/ Handoff \/ SkipBind \/ Bind \/ Ready \/ Unbind \/ CloseSession \/ CloseModel \/ Exit \/ Join \/ Unload
SafeReady == ready => (stage = 7 /\ boot /\ published /\ bound /\ ~failed /\ ~observedStop)
SafeUnload == ~moduleLive => (joined /\ exited /\ ~failed /\ ~model /\ ~session)
SafeClose == closedModel => (~session /\ closedSession)
Terminal == exited => ~ready /\ ~bound
SeenReady == ~ready
SeenFailure == ~failed
SeenStop == ~stop
SeenUnload == moduleLive
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Advance) /\ WF_vars(Boot) /\ WF_vars(Stop) /\ WF_vars(Publish) /\ WF_vars(Handoff) /\ WF_vars(SkipBind) /\ WF_vars(Bind) /\ WF_vars(Ready) /\ WF_vars(Unbind) /\ WF_vars(CloseSession) /\ WF_vars(CloseModel) /\ WF_vars(Exit) /\ WF_vars(Join) /\ WF_vars(Unload)
Progress == <>exited
CleanRelease == <>~moduleLive
==============================================================
