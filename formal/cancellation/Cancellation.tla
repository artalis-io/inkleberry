------------------------ MODULE Cancellation ------------------------
\* Models: src/infer/infer_request.c ifn_infer_request_run / _cancel;
\* src/infer/infer_internal.h control bits; include/ifn_infer.h dispositions.
\* One alive, one-shot request. Caller coordinates lifetime; close is excluded.
\* Read, CAS, reply, native return, atomic seal, cleanup and publication are
\* separate steps. Only the single atomic control word has a total modification
\* order; this is NOT an SC assumption for the rest of the C implementation.
EXTENDS Naturals, FiniteSets, CancelData
CONSTANTS Callers, SpuriousMax, Buggy
VARIABLES control, pc, seen, decision, retries, stage, native, cancelAtSeal,
          cleanupFailed, terminal, publications, accepted, event, history
vars == <<control,pc,seen,decision,retries,stage,native,cancelAtSeal,
          cleanupFailed,terminal,publications,accepted,event,history>>
HasCancel(x) == x % 2 = 1
HasSeal(x) == x >= 2
SetCancel(x) == IF HasCancel(x) THEN x ELSE x+1
SetSeal(x) == IF HasSeal(x) THEN x ELSE x+2
Init == /\ control = 0
        /\ pc = [c \in Callers |-> "read"]
        /\ seen = [c \in Callers |-> 0]
        /\ decision = [c \in Callers |-> 0]
        /\ retries = [c \in Callers |-> 0]
        /\ stage = "ready" /\ native = "ok" /\ cancelAtSeal = FALSE
        /\ cleanupFailed = FALSE /\ terminal = "none" /\ publications = 0
        /\ accepted = FALSE /\ event = "Init" /\ history = {0}
Read(c) == /\ pc[c] = "read"
           /\ \E old \in history : seen' = [seen EXCEPT ![c] = old]
           /\ pc' = [pc EXCEPT ![c] = "decide"] /\ event' = "Read"
           /\ UNCHANGED <<control,decision,retries,stage,native,cancelAtSeal,
                          cleanupFailed,terminal,publications,accepted>>
    /\ UNCHANGED history
Decide(c) == /\ pc[c] = "decide"
             /\ IF Decision(seen[c]) = 1
                   THEN /\ pc' = [pc EXCEPT ![c] = "cas"] /\ UNCHANGED decision
                   ELSE /\ decision' = [decision EXCEPT ![c] = Decision(seen[c])]
                        /\ pc' = [pc EXCEPT ![c] = "reply"]
             /\ event' = "Decide"
             /\ UNCHANGED <<control,seen,retries,stage,native,cancelAtSeal,
                            cleanupFailed,terminal,publications,accepted>>
    /\ UNCHANGED history
TryAccept(c) == /\ pc[c] = "cas" /\ (control = seen[c] \/ Buggy)
               /\ control' = (IF Buggy THEN SetCancel(control) ELSE CancelNext(seen[c]))
               /\ decision' = [decision EXCEPT ![c] = 1]
               /\ pc' = [pc EXCEPT ![c] = "reply"]
               /\ accepted' = TRUE /\ event' = "CASAccepted" /\ history' = history \cup {control'}
               /\ UNCHANGED <<seen,retries,stage,native,cancelAtSeal,cleanupFailed,
                              terminal,publications>>
Retry(c) == /\ pc[c] = "cas"
            /\ (control # seen[c] \/ retries[c] < SpuriousMax)
            /\ seen' = [seen EXCEPT ![c] = control]
            /\ retries' = [retries EXCEPT ![c] = IF @ < SpuriousMax THEN @+1 ELSE @]
            /\ pc' = [pc EXCEPT ![c] = "decide"] /\ event' = "Retry"
            /\ UNCHANGED <<control,decision,stage,native,cancelAtSeal,cleanupFailed,
                           terminal,publications,accepted>>
    /\ UNCHANGED history
Reply(c) == /\ pc[c] = "reply" /\ pc' = [pc EXCEPT ![c] = "done"]
            /\ event' = "Reply"
            /\ UNCHANGED <<control,seen,decision,retries,stage,native,cancelAtSeal,
                           cleanupFailed,terminal,publications,accepted>>
    /\ UNCHANGED history
Cancel(c) == Read(c) \/ Decide(c) \/ TryAccept(c) \/ Retry(c) \/ Reply(c)
Start == /\ stage = "ready" /\ stage' = "running" /\ event' = "Start"
         /\ UNCHANGED <<control,pc,seen,decision,retries,native,cancelAtSeal,
                        cleanupFailed,terminal,publications,accepted>>
    /\ UNCHANGED history
NativeReturn == /\ stage = "running" /\ stage' = "returned"
                /\ native' \in {"ok","cancelled","failed"} /\ event' = "NativeReturn"
                /\ UNCHANGED <<control,pc,seen,decision,retries,cancelAtSeal,
                               cleanupFailed,terminal,publications,accepted>>
    /\ UNCHANGED history
Seal == /\ stage = "returned" /\ stage' = "sealed"
        /\ cancelAtSeal' = (HasCancel(control) \/ native = "cancelled")
        /\ control' = SetSeal(control) /\ event' = "Seal" /\ history' = history \cup {control'}
        /\ UNCHANGED <<pc,seen,decision,retries,native,cleanupFailed,terminal,
                       publications,accepted>>
Cleanup == /\ stage = "sealed" /\ stage' = "cleaned"
           /\ cleanupFailed' \in (IF cancelAtSeal \/ native = "failed"
                                      THEN BOOLEAN ELSE {FALSE})
           /\ event' = "Cleanup"
           /\ UNCHANGED <<control,pc,seen,decision,retries,native,cancelAtSeal,
                          terminal,publications,accepted>>
    /\ UNCHANGED history
Publish == /\ stage = "cleaned" /\ stage' = "published"
           /\ terminal' = (IF cleanupFailed \/ native = "failed" THEN "failed"
                             ELSE IF cancelAtSeal THEN "cancelled" ELSE "completed")
           /\ publications' = publications+1 /\ event' = "Publish"
           /\ UNCHANGED <<control,pc,seen,decision,retries,native,cancelAtSeal,
                          cleanupFailed,accepted>>
    /\ UNCHANGED history
Runner == Start \/ NativeReturn \/ Seal \/ Cleanup \/ Publish
Done == stage = "published" /\ \A c \in Callers : pc[c] = "done"
Next == Runner \/ (\E c \in Callers : Cancel(c)) \/ (Done /\ UNCHANGED vars)
Spec == Init /\ [][Next]_vars /\ WF_vars(Runner) /\ \A c \in Callers : WF_vars(Cancel(c))
TypeOK == /\ control \in 0..3 /\ history \subseteq 0..3 /\ control \in history /\ pc \in [Callers -> {"read","decide","cas","reply","done"}]
          /\ seen \in [Callers -> 0..3] /\ decision \in [Callers -> 0..3]
          /\ retries \in [Callers -> 0..SpuriousMax]
          /\ terminal \in {"none","cancelled","completed","failed"}
          /\ stage \in {"ready","running","returned","sealed","cleaned","published"}
          /\ native \in {"ok","cancelled","failed"}
          /\ cancelAtSeal \in BOOLEAN /\ cleanupFailed \in BOOLEAN
          /\ accepted \in BOOLEAN /\ publications \in Nat
AcceptedNeverSuccess == accepted => terminal # "completed"
AtMostOneAccepted == Cardinality({c \in Callers : decision[c] = 1}) <= 1
PublishedOnce == publications <= 1
TerminalRequiresSeal == terminal # "none" => HasSeal(control)
EventuallyDone == <>Done
NoRetryWitness == ~((\E c \in Callers : retries[c] > 0) /\ Done)
NoAcceptedWitness == ~(accepted /\ terminal = "cancelled" /\ Done)
NoLateWitness == ~(terminal = "completed" /\ (\E c \in Callers : decision[c] = 3) /\ Done)
=====================================================================
