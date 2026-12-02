----------------------- MODULE Preparation -----------------------
\* Models: serving/core.c worker_step prepare/create/publish/run/close and poll.
\* Stop reads authorize later calls; cancellation does not undo an earlier read.
\* A provider error handle is cleanup-owned, never an executable publication.
EXTENDS Naturals
CONSTANTS PrepareFail, Outcome, CloseFailures, BugPrepare, BugStop, BugPublish, BugRelease
VARIABLES owner, phase, preparing, prepared, prepError, prepGo, createGo, createSawStop, called, native, createOK, published, runGo, ran, terminal, done, detached, releases, cancelled, expired, sealed, failures, event
vars == <<owner,phase,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures,event>>
Stopped == cancelled \/ expired
Init == owner = TRUE /\ phase = "check-prep" /\ preparing = FALSE /\ prepared = FALSE /\ prepError = FALSE /\ prepGo = FALSE /\ createGo = FALSE /\ createSawStop = FALSE /\ called = FALSE /\ native = FALSE /\ createOK = FALSE /\ published = FALSE /\ runGo = FALSE /\ ran = FALSE /\ terminal = FALSE /\ done = FALSE /\ detached = FALSE /\ releases = 0 /\ cancelled = FALSE /\ expired = FALSE /\ sealed = FALSE /\ failures = 0 /\ event = "Admitted"
CheckPrepare == /\ phase = "check-prep"
 /\ prepGo' = (~Stopped)
 /\ phase' = ("call-prep")
 /\ event' = ("PrepareChecked")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
CallPrepare == /\ phase = "call-prep"
 /\ preparing' = (prepGo)
 /\ phase' = (IF prepGo THEN "preparing" ELSE "check-create")
 /\ event' = ("PrepareCalled")
 /\ UNCHANGED <<owner,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
PrepareReturn == /\ phase = "preparing"
 /\ preparing' = (FALSE)
 /\ prepared' = (~PrepareFail)
 /\ prepError' = (PrepareFail)
 /\ phase' = ("check-create")
 /\ event' = (IF PrepareFail THEN "PrepareFailed" ELSE "PrepareReturned")
 /\ UNCHANGED <<owner,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
CheckCreate == /\ phase = "check-create"
 /\ createGo' = ((~prepError \/ BugPrepare) /\ (~Stopped \/ BugStop))
 /\ createSawStop' = (Stopped)
 /\ phase' = ("call-create")
 /\ event' = (IF Stopped THEN "StoppedCreateChecked" ELSE "CreateChecked")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
CallCreate == /\ phase = "call-create"
 /\ called' = (createGo)
 /\ phase' = (IF createGo THEN "creating" ELSE "seal")
 /\ event' = (IF createGo THEN "CreateCalled" ELSE "CreateSkipped")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
CreateReturn == /\ phase = "creating"
 /\ native' = (Outcome \in {0,3})
 /\ createOK' = (Outcome = 0)
 /\ phase' = ("publish")
 /\ event' = ("CreateReturned")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
Publish == /\ phase = "publish"
 /\ published' = (native /\ (createOK \/ BugPublish))
 /\ phase' = ("check-run")
 /\ event' = (IF native /\ (createOK \/ BugPublish) THEN "Published" ELSE "PublicationRefused")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
CheckRun == /\ phase = "check-run"
 /\ runGo' = (published /\ ~Stopped)
 /\ phase' = ("run")
 /\ event' = ("RunChecked")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
Run == /\ phase = "run"
 /\ ran' = (runGo)
 /\ phase' = ("seal")
 /\ event' = (IF runGo THEN "RunReturned" ELSE "RunSkipped")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
Seal == /\ phase = "seal"
 /\ sealed' = (TRUE)
 /\ published' = (FALSE)
 /\ phase' = ("close")
 /\ event' = ("Sealed")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,runGo,ran,terminal,done,detached,releases,cancelled,expired,failures>>
CloseFailed == /\ phase = "close" /\ native /\ failures < CloseFailures
 /\ failures' = (failures+1)
 /\ terminal' = (TRUE)
 /\ phase' = ("retry")
 /\ event' = ("CloseFailed")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,done,detached,releases,cancelled,expired,sealed>>
CloseSuccess == /\ phase = "close" /\ native /\ failures = CloseFailures
 /\ native' = (FALSE)
 /\ phase' = ("finish")
 /\ event' = ("RequestClosed")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
NoHandle == /\ phase = "close" /\ ~native
 /\ phase' = ("finish")
 /\ event' = ("NoHandle")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
Retry == /\ phase = "retry"
 /\ phase' = ("close")
 /\ event' = ("CloseRetried")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,expired,sealed,failures>>
Finish == /\ phase = "finish"
 /\ terminal' = (TRUE)
 /\ done' = (TRUE)
 /\ phase' = ("done")
 /\ event' = ("CleanupComplete")
 /\ UNCHANGED <<owner,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,detached,releases,cancelled,expired,sealed,failures>>
Retire == /\ ~detached
 /\ detached' = (TRUE)
 /\ cancelled' = (cancelled \/ (~terminal /\ ~sealed))
 /\ event' = ("Retired")
 /\ UNCHANGED <<owner,phase,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,releases,expired,sealed,failures>>
Release == /\ owner /\ detached /\ (done \/ (BugRelease /\ terminal))
 /\ owner' = (FALSE)
 /\ releases' = (releases+1)
 /\ event' = ("OwnerReleased")
 /\ UNCHANGED <<phase,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,cancelled,expired,sealed,failures>>
Cancel == /\ ~cancelled /\ ~sealed /\ ~terminal
 /\ cancelled' = (TRUE)
 /\ event' = ("Cancelled")
 /\ UNCHANGED <<owner,phase,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,expired,sealed,failures>>
Expire == /\ ~expired /\ ~sealed /\ ~terminal
 /\ expired' = (TRUE)
 /\ event' = ("DeadlineObserved")
 /\ UNCHANGED <<owner,phase,preparing,prepared,prepError,prepGo,createGo,createSawStop,called,native,createOK,published,runGo,ran,terminal,done,detached,releases,cancelled,sealed,failures>>
Next == CheckPrepare \/ CallPrepare \/ PrepareReturn \/ CheckCreate \/ CallCreate \/ CreateReturn \/ Publish \/ CheckRun \/ Run \/ Seal \/ CloseFailed \/ CloseSuccess \/ NoHandle \/ Retry \/ Finish \/ Retire \/ Release \/ Cancel \/ Expire
StoppedCreate == called => ~createSawStop
PreparedCreate == called => prepared /\ ~prepError
ValidPublication == published => native /\ prepared /\ createOK
ValidRun == ran => prepared /\ createOK
NativeOwner == native => owner
PreparationOwner == preparing => owner
ReleaseOnce == releases <= 1 /\ (~owner => done)
DoneClean == done => terminal /\ ~native /\ ~published /\ ~preparing
SeenRun == ~ran
SeenPartial == ~(native /\ ~createOK)
SeenRetention == ~(terminal /\ ~done /\ detached /\ native)
SeenRelease == releases = 0
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(CheckPrepare) /\ WF_vars(CallPrepare) /\ WF_vars(PrepareReturn) /\ WF_vars(CheckCreate) /\ WF_vars(CallCreate) /\ WF_vars(CreateReturn) /\ WF_vars(Publish) /\ WF_vars(CheckRun) /\ WF_vars(Run) /\ WF_vars(Seal) /\ WF_vars(CloseFailed) /\ WF_vars(CloseSuccess) /\ WF_vars(NoHandle) /\ WF_vars(Retry) /\ WF_vars(Finish) /\ WF_vars(Release)
Progress == <>done
RetirementProgress == detached ~> (releases = 1)
==============================================================
