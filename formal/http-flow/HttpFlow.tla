------------------------ MODULE HttpFlow ------------------------
\* Models: HTTP pump bounded visits/write disposition, closed callback, retirement.
\* Loop callbacks serialize; cleanup may complete between loop visits.
EXTENDS Naturals, Sequences, FlowData
CONSTANTS Clients, Frames, Errors, DropBlocked, ReplayError, EarlyRelease
VARIABLES cursor, issued, buffer, sent, drained, blocked, attempted, closed,
          finishing, retiring, done, released, partial, replayed, completed, aborting, event
vars == <<cursor,issued,buffer,sent,drained,blocked,attempted,closed,finishing,
          retiring,done,released,partial,replayed,completed,aborting,event>>
C == 1..Clients
Zero == [c \in C |-> 0]
FalseMap == [c \in C |-> FALSE]
Init == /\ cursor = 1 /\ issued = Zero /\ buffer = Zero /\ sent = [c \in C |-> <<>>]
        /\ drained = Zero /\ blocked = [c \in C |-> c = 1] /\ attempted = FalseMap
        /\ closed = FalseMap /\ finishing = FalseMap /\ retiring = FalseMap
        /\ done = FalseMap /\ released = Zero /\ partial = Zero /\ replayed = Zero
        /\ completed = FalseMap /\ aborting = FalseMap /\ event = "Init"
Current(c) == IF buffer[c] = 0 THEN issued[c] + 1 ELSE buffer[c]
Write(c,k) ==
 /\ ~closed[c] /\ ~finishing[c] /\ (buffer[c] > 0 \/ issued[c] < Frames)
 /\ k \in (IF blocked[c] THEN {1} ELSE IF Errors THEN {0,4} ELSE {0})
 /\ \E closeNow \in BOOLEAN: LET f == Current(c)
        idx == k*2 + (IF f = Frames THEN 1 ELSE 0)
        failed == AbortDecision(idx) = 1
    IN /\ issued' = [issued EXCEPT ![c] = f]
       /\ buffer' = [buffer EXCEPT ![c] =
             IF k = 1 /\ DropBlocked THEN 0 ELSE IF KeepDecision(idx) = 1 THEN f ELSE 0]
       /\ sent' = [sent EXCEPT ![c] = IF k = 0 THEN Append(@,f) ELSE @]
       /\ finishing' = [finishing EXCEPT ![c] =
             (FinishDecision(idx) = 1 \/ (failed /\ ~ReplayError))]
       /\ closed' = [closed EXCEPT ![c] = failed /\ ~ReplayError /\ closeNow]
       /\ aborting' = [aborting EXCEPT ![c] = failed /\ ~ReplayError]
       /\ partial' = [partial EXCEPT ![c] = IF k = 4 THEN f ELSE @]
       /\ replayed' = [replayed EXCEPT ![c] = IF partial[c] > 0 THEN @ + 1 ELSE @]
       /\ attempted' = [attempted EXCEPT ![c] = @ \/ k = 1]
       /\ event' = IF partial[c] > 0 THEN "Replay" ELSE IF k = 4 THEN "WriteError"
                     ELSE IF k = 1 THEN "Blocked" ELSE "Accepted"
 /\ UNCHANGED <<drained,blocked,retiring,done,released,completed>>
Retire(c) == /\ closed[c] /\ ~retiring[c] /\ retiring' = [retiring EXCEPT ![c] = TRUE]
             /\ event' = "Retire"
             /\ UNCHANGED <<issued,buffer,sent,drained,blocked,attempted,closed,finishing,done,
                            released,partial,replayed,completed,aborting>>
Reclaim(c) == /\ retiring[c] /\ released[c] = 0 /\ (done[c] \/ EarlyRelease)
              /\ released' = [released EXCEPT ![c] = @ + 1] /\ event' = "Reclaim"
              /\ UNCHANGED <<issued,buffer,sent,drained,blocked,attempted,closed,finishing,
                             retiring,done,partial,replayed,completed,aborting>>
Skip(c) == /\ ~(~closed[c] /\ ~finishing[c] /\ (buffer[c] > 0 \/ issued[c] < Frames))
           /\ ~(closed[c] /\ ~retiring[c])
           /\ ~(retiring[c] /\ released[c] = 0 /\ (done[c] \/ EarlyRelease))
           /\ event' = "Skip"
           /\ UNCHANGED <<issued,buffer,sent,drained,blocked,attempted,closed,finishing,
                          retiring,done,released,partial,replayed,completed,aborting>>
Visit == /\ \E k \in {0,1,4}: Write(cursor,k) \/ Retire(cursor) \/ Reclaim(cursor) \/ Skip(cursor)
         /\ cursor' = IF cursor = Clients THEN 1 ELSE cursor + 1
Cleanup(c) == /\ ~done[c] /\ done' = [done EXCEPT ![c] = TRUE] /\ event' = "Cleanup"
              /\ UNCHANGED <<cursor,issued,buffer,sent,drained,blocked,attempted,closed,
                             finishing,retiring,released,partial,replayed,completed,aborting>>
Unblock(c) == /\ blocked[c] /\ attempted[c]
              /\ blocked' = [blocked EXCEPT ![c] = FALSE] /\ event' = "Unblock"
              /\ UNCHANGED <<cursor,issued,buffer,sent,drained,attempted,closed,finishing,
                             retiring,done,released,partial,replayed,completed,aborting>>
Drain(c) == /\ drained[c] < Len(sent[c]) /\ ~closed[c]
            /\ drained' = [drained EXCEPT ![c] = @ + 1] /\ event' = "Drain"
            /\ UNCHANGED <<cursor,issued,buffer,sent,blocked,attempted,closed,finishing,
                           retiring,done,released,partial,replayed,completed,aborting>>
Close(c) == /\ ~closed[c] /\ finishing[c] /\ ~aborting[c] /\ drained[c] = Len(sent[c])
            /\ closed' = [closed EXCEPT ![c] = TRUE]
            /\ completed' = [completed EXCEPT ![c] = TRUE] /\ event' = "Complete"
            /\ UNCHANGED <<cursor,issued,buffer,sent,drained,blocked,attempted,finishing,
                           retiring,done,released,partial,replayed,aborting>>
AbortClose(c) == /\ aborting[c] /\ ~closed[c]
                 /\ closed' = [closed EXCEPT ![c] = TRUE] /\ event' = "AbortClosed"
                 /\ UNCHANGED <<cursor,issued,buffer,sent,drained,blocked,attempted,finishing,
                                retiring,done,released,partial,replayed,completed,aborting>>
Disconnect(c) == /\ ~closed[c] /\ closed' = [closed EXCEPT ![c] = TRUE]
                 /\ event' = "Disconnect"
                 /\ UNCHANGED <<cursor,issued,buffer,sent,drained,blocked,attempted,finishing,
                                retiring,done,released,partial,replayed,completed,aborting>>
Next == Visit \/ (\E c \in C: Cleanup(c) \/ Unblock(c) \/ Drain(c) \/ Close(c) \/ AbortClose(c) \/ Disconnect(c))
Spec == Init /\ [][Next]_vars /\ WF_vars(Visit)
        /\ \A c \in C: WF_vars(Cleanup(c)) /\ WF_vars(Unblock(c)) /\ WF_vars(Drain(c)) /\ WF_vars(Close(c)) /\ WF_vars(AbortClose(c))
NoLoss == \A c \in C: (~closed[c] /\ partial[c] = 0) =>
           issued[c] = Len(sent[c]) + (IF buffer[c] > 0 THEN 1 ELSE 0)
NoReplay == \A c \in C: replayed[c] = 0 /\
              (\A i,j \in 1..Len(sent[c]): i # j => sent[c][i] # sent[c][j])
NoReordering == \A c \in C: sent[c] = [i \in 1..Len(sent[c]) |-> i]
CleanupBeforeRelease == \A c \in C: released[c] <= 1 /\
                         (released[c] > 0 => done[c] /\ retiring[c] /\ closed[c])
NoFalseSuccess == \A c \in C: completed[c] =>
                   Len(sent[c]) = Frames /\ drained[c] = Frames /\ partial[c] = 0
EventuallyReleased == <> (\A c \in C: released[c] = 1)
NoBlockedWitness == ~(attempted[1] /\ ~blocked[1] /\ Len(sent[1]) = Frames)
NoOtherClientWitness == Clients < 2 \/ ~(~closed[1] /\ attempted[1] /\ blocked[1] /\ Len(sent[2]) > 0)
NoDeferredAbortWitness == ~(\E c \in C: aborting[c] /\ ~closed[c] /\ partial[c] > 0)
NoCleanupWitness == ~(retiring[1] /\ ~done[1] /\ released[1] = 0)
==================================================================
