import ToolsData
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace InkleberryTools
def action (k : Nat) := k%4
def state (k : Nat) := k/4%3
def part (k : Nat) := k/12%3
def failed (k : Nat) := k/36%2
def ended (k : Nat) := k/72%2
def pending (k : Nat) := k/144%2
def calls (k : Nat) := k/288%2
def parts (k : Nat) := k/576
def result (k : Nat) : Nat :=
  if action k=0 then
    if failed k=1 ∨ ended k=1 ∨ pending k=1 then 1
    else if state k≠0 ∨ parts k=0 then 1 else 0
  else if failed k=1 ∨ pending k=1 then 1
  else if action k=2 then
    if calls k>0 ∨ state k=1 ∨ (state k=2 ∧ (part k=2 ∨ ended k=1)) then 2 else 0
  else if action k=1 ∧ ended k=1 then 0 else 1
theorem fullCoverage : domain=(List.range 18).map (fun i=>(List.range 64).map (fun j=>64*i+j)) ∧
  batches.map (fun b=>b.map (fun r=>r[0]!))=domain ∧ fragments.map (fun r=>r[0]!)=List.range 63 ∧
  identities.map (fun r=>r[0]!)=List.range 48 := by decide
theorem pushGate : ∀ b∈batches, ∀ r∈b, action r[0]! = 0 → r[1]! = result r[0]! := by decide
theorem finishGate : ∀ b∈batches, ∀ r∈b, action r[0]!≠0 → r[1]! = result r[0]! := by decide
def textClosed (k : Nat) : Bool := action k==2 && result k==0 && state k==2
theorem postState : ∀ b∈batches, ∀ r∈b,
  r[2]! = (if failed r[0]! = 1 ∨ (action r[0]! = 0 ∧ ended r[0]! = 0 ∧ pending r[0]! = 0 ∧ (state r[0]!≠0 ∨ parts r[0]! = 0)) then 1 else 0) ∧
  r[3]! = (if result r[0]! = 0 ∧ (action r[0]! = 0 ∨ action r[0]! = 2) then 1 else ended r[0]!) ∧
  r[4]! = (if textClosed r[0]! then 0 else state r[0]!) ∧
  r[5]! = (if textClosed r[0]! && part r[0]! == 0 then 1 else pending r[0]!) ∧
  r[6]! = calls r[0]! ∧ r[7]! = parts r[0]!+(if textClosed r[0]! then 1 else 0) := by decide
def total (k : Nat) : Nat := [8,511,512,513,516,8191,8192][k/9]!
def start (k : Nat) : Nat := if k/3%3=0 then 0 else if k/3%3=1 then total k/2 else total k
def advance (k : Nat) : Nat := start k + min 512 (total k-start k)
theorem fragmentAdvance : ∀ r∈fragments,
  r[1]! = 0 ∧ r[2]! = advance r[0]! ∧ r[3]! = (if advance r[0]! = total r[0]! then 0 else r[0]!%3+1) ∧
  r[4]! = (if r[0]!%3=2 ∧ advance r[0]! = total r[0]! then 1 else 0) ∧ r[5]! = 1 := by decide
def history (k : Nat) : Nat := [0,1,64][k/8%3]!
theorem identitySelection : ∀ r∈identities,
  r[1]! = 0 ∧ r[2]! = history r[0]!+r[0]!%8 ∧ r[3]! = 1 ∧ r[4]! = 0 ∧ r[5]! = r[0]!%8+1 := by decide
theorem candidateCapacity (h i : Nat) (hh:h<=64) (hi:i<8) : h+i<72 := by omega
theorem fragmentBound (off size : Nat) (ho:off<=size) : off+min 512 (size-off)<=size := by
  have h := Nat.min_le_right 512 (size-off)
  omega
theorem frameBound (n : Nat) (h:n<=512) : 6*n+256+16<=65536 := by omega
#print axioms fullCoverage
#print axioms pushGate
#print axioms finishGate
#print axioms postState
#print axioms fragmentAdvance
#print axioms identitySelection
#print axioms candidateCapacity
#print axioms fragmentBound
#print axioms frameBound
end InkleberryTools
