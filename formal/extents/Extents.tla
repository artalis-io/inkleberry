----------------------- MODULE Extents -----------------------
\* Models safetensors open/map, local_create/parse, out publication and close.
\* Scalar/prefix-product arithmetic is proved in Lean; this bounded pipeline
\* keeps extent validation, aggregate coverage and resource ownership separate.
EXTENDS Naturals
CONSTANTS Mapped, FailAt, HeaderValid, Payload, O1, O2, B1, B2, WordMax, BugRange, BugPublish, BugOverlap, BugOwner
VARIABLES phase, file, table, mapping, header, checked, index, total, published, accessed, error, event
vars == <<phase,file,table,mapping,header,checked,index,total,published,accessed,error,event>>
Init == phase=(IF Mapped THEN "map" ELSE "file") /\ file=FALSE /\ table=FALSE /\ mapping=FALSE /\ header=FALSE /\ checked={} /\ index=1 /\ total=0 /\ published=FALSE /\ accessed=FALSE /\ error=FALSE /\ event="Started"
Offsets == <<O1,O2>>
Bytes == <<B1,B2>>
Range(i) == Bytes[i]<=WordMax /\ Offsets[i]<=Payload /\ Bytes[i]<=Payload-Offsets[i]
Overlap == Bytes[1]>0 /\ Bytes[2]>0 /\ Offsets[1]<Offsets[2]+Bytes[2] /\ Offsets[2]<Offsets[1]+Bytes[1]
Map == /\ phase="map"
 /\ mapping' = (FailAt#3)
 /\ error' = (FailAt=3)
 /\ phase' = (IF FailAt=3 THEN "done" ELSE "file")
 /\ event' = ("Mapped")
 /\ UNCHANGED <<file,table,header,checked,index,total,published,accessed>>
File == /\ phase="file"
 /\ file' = (FailAt#1)
 /\ error' = (FailAt=1)
 /\ phase' = (IF FailAt=1 THEN (IF Mapped THEN "unmap-empty" ELSE "done") ELSE "table")
 /\ event' = ("FileAllocated")
 /\ UNCHANGED <<table,mapping,header,checked,index,total,published,accessed>>
Table == /\ phase="table"
 /\ table' = (FailAt#2)
 /\ error' = (FailAt=2)
 /\ phase' = (IF FailAt=2 THEN "free-file" ELSE "header")
 /\ event' = ("DirectoryAllocated")
 /\ UNCHANGED <<file,mapping,header,checked,index,total,published,accessed>>
Header == /\ phase="header"
 /\ header' = (HeaderValid)
 /\ error' = (~HeaderValid)
 /\ phase' = (IF HeaderValid THEN "validate" ELSE (IF Mapped THEN "unmap-owned" ELSE "free-table"))
 /\ event' = ("HeaderChecked")
 /\ UNCHANGED <<file,table,mapping,checked,index,total,published,accessed>>
Validate == /\ phase="validate"
 /\ checked' = (IF Range(index) \/ BugRange THEN checked \cup {index} ELSE checked)
 /\ index' = (IF index=1 /\ (Range(index) \/ BugRange) THEN 2 ELSE 1)
 /\ error' = (~(Range(index) \/ BugRange))
 /\ phase' = (IF ~(Range(index) \/ BugRange) THEN (IF Mapped THEN "unmap-owned" ELSE "free-table") ELSE IF index=1 THEN "validate" ELSE "account")
 /\ event' = ("ExtentChecked")
 /\ UNCHANGED <<file,table,mapping,header,total,published,accessed>>
Account == /\ phase="account"
 /\ total' = (IF Bytes[index]<=Payload-total THEN total+Bytes[index] ELSE total)
 /\ error' = (Bytes[index]>Payload-total \/ (index=2 /\ Overlap /\ ~BugOverlap))
 /\ index' = (IF index=1 THEN 2 ELSE 1)
 /\ phase' = (IF Bytes[index]>Payload-total \/ (index=2 /\ Overlap /\ ~BugOverlap) THEN (IF Mapped THEN "unmap-owned" ELSE "free-table") ELSE IF index=1 THEN "account" ELSE "coverage")
 /\ event' = ("PayloadAccounted")
 /\ UNCHANGED <<file,table,mapping,header,checked,published,accessed>>
Coverage == /\ phase="coverage"
 /\ error' = (total#Payload)
 /\ phase' = (IF total=Payload THEN "publish" ELSE (IF Mapped THEN "unmap-owned" ELSE "free-table"))
 /\ event' = ("CoverageChecked")
 /\ UNCHANGED <<file,table,mapping,header,checked,index,total,published,accessed>>
Publish == /\ phase="publish" \/ (BugPublish /\ phase="header")
 /\ published' = (TRUE)
 /\ phase' = ("ready")
 /\ event' = ("Published")
 /\ UNCHANGED <<file,table,mapping,header,checked,index,total,accessed,error>>
Read == /\ phase="ready" /\ ~accessed
 /\ accessed' = (TRUE)
 /\ event' = ("SpanRead")
 /\ UNCHANGED <<phase,file,table,mapping,header,checked,index,total,published,error>>
Close == /\ phase="ready"
 /\ published' = (FALSE)
 /\ accessed' = (FALSE)
 /\ phase' = (IF Mapped THEN "unmap-owned" ELSE "free-table")
 /\ event' = ("CloseRequested")
 /\ UNCHANGED <<file,table,mapping,header,checked,index,total,error>>
FreeTable == /\ phase="free-table" /\ ~BugOwner
 /\ table' = (FALSE)
 /\ phase' = ("free-file")
 /\ event' = ("DirectoryFreed")
 /\ UNCHANGED <<file,mapping,header,checked,index,total,published,accessed,error>>
BadFree == /\ phase="free-table" /\ BugOwner
 /\ file' = (FALSE)
 /\ phase' = ("free-file")
 /\ event' = ("OwnerFreedEarly")
 /\ UNCHANGED <<table,mapping,header,checked,index,total,published,accessed,error>>
FreeFile == /\ phase="free-file"
 /\ file' = (FALSE)
 /\ phase' = (IF mapping THEN "unmap-empty" ELSE "done")
 /\ event' = ("FileFreed")
 /\ UNCHANGED <<table,mapping,header,checked,index,total,published,accessed,error>>
Unmap == /\ phase="unmap-empty"
 /\ mapping' = (FALSE)
 /\ phase' = ("done")
 /\ event' = ("Unmapped")
 /\ UNCHANGED <<file,table,header,checked,index,total,published,accessed,error>>
UnmapOwned == /\ phase="unmap-owned"
 /\ mapping' = (FALSE)
 /\ phase' = ("free-table")
 /\ event' = ("UnmappedOwned")
 /\ UNCHANGED <<file,table,header,checked,index,total,published,accessed,error>>
Next == Map \/ File \/ Table \/ Header \/ Validate \/ Account \/ Coverage \/ Publish \/ Read \/ Close \/ FreeTable \/ BadFree \/ FreeFile \/ Unmap \/ UnmapOwned
TableOwner == table => file
MapOwner == Mapped /\ phase \in {"header","validate","account","coverage","publish","ready"} => mapping
ValidatedRange == \A i \in checked: Range(i)
PublicationValid == published => header /\ checked={1,2} /\ total=Payload /\ ~Overlap /\ ~error
AccountBound == total<=Payload
DoneClean == phase="done" => ~file /\ ~table /\ ~mapping /\ ~published
SeenPublication == ~published
SeenPartial == ~(file /\ ~table)
SeenFailure == ~error
SeenUnmap == event#"UnmappedOwned"
Spec == Init /\ [][Next]_vars
Fair == Spec /\ WF_vars(Next)
Progress == <>(phase="done")
==============================================================
