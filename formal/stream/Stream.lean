import StreamData
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000
namespace InkleberryStream
def act (k : Nat) := k % 5
def kind (k : Nat) := k / 5 % 3
def err (k : Nat) := k / 15 % 2
def busy (k : Nat) := k / 30 % 2
def reason (k : Nat) := k / 60
def status (k : Nat) : Nat :=
  if act k = 2 then 2 else if busy k = 1 then 1 else
  if act k = 3 ∨ act k = 4 then 0 else
  if act k = 0 ∧ kind k = 2 then 2 else if err k = 1 then 3 else 0
def cleared (k : Nat) : Bool := act k == 3 && busy k == 0
theorem fullCoverage : domain = List.range 420 ∧ rows.map (fun r => r[0]!) = domain ∧
  cases.map (fun r => r[0]!) = List.range 72 := by decide
theorem guardStatus : ∀ r ∈ rows, r[1]! = status r[0]! := by decide
theorem terminalReason : ∀ r ∈ rows, r[2]! =
  (if cleared r[0]! then 0 else if act r[0]! = 1 ∧ busy r[0]! = 0 ∧ reason r[0]! = 0 then 3 else reason r[0]!) := by decide
theorem resetState : ∀ r ∈ rows,
  r[3]! = (if cleared r[0]! then 0 else err r[0]!) ∧
  r[4]! = (if cleared r[0]! then 0 else if act r[0]! = 0 ∧ status r[0]! = 0 ∧ reason r[0]! = 0 then 1 else kind r[0]!) ∧
  r[5]! = (if cleared r[0]! then 1 else 0) := by decide
def output (f : Nat) : List Nat := if f = 0 ∨ f = 1 then [97] else if f = 2 then [97,98]
  else if f = 4 then [239,191,189] else if f = 5 then [195,169,81] else if f ≥ 7 then [90] else []
theorem partitionBytes : ∀ r ∈ cases, r.drop 4 = output (r[0]! / 8) := by decide
theorem finishOnce : ∀ r ∈ cases, r[1]! =
  (if r[0]! / 8 == 0 || r[0]! / 8 == 1 || r[0]! / 8 == 3 || r[0]! / 8 == 6 then 1 else if r[0]! % 2 = 0 then 3 else 5) ∧
  r[2]! = (if r[0]! / 8 = 4 then 1 else 0) ∧ r[3]! = 1 := by decide
#print axioms fullCoverage
#print axioms guardStatus
#print axioms terminalReason
#print axioms resetState
#print axioms partitionBytes
#print axioms finishOnce
end InkleberryStream
