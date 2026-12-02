import PreparationData
set_option maxRecDepth 8192
namespace InkleberryPreparation
def bit (n b : Nat) : Bool := n / b % 2 == 1
def eligible (n : Nat) : Bool := n % 8 == 0
def reason (n : Nat) : Nat := if bit n 1 then 1 else if bit n 4 then 2 else
  if bit n 2 then 3 else if n / 8 = 0 then 0 else if n / 8 = 1 then 3 else 4
theorem fullCoverage : domain = List.range 32 ∧
  (∀ s : Fin 32, (rows.filter (fun r => r.1 == s.val)).length = 1) := by decide
theorem preparationCalls : ∀ r ∈ rows, r.2.1 = (if bit r.1 1 then 0 else 1) := by decide
theorem creationGate : ∀ r ∈ rows, r.2.2.1 = (if eligible r.1 then 1 else 0) := by decide
theorem publicationGate : ∀ r ∈ rows,
  r.2.2.2.1 = (if eligible r.1 && r.1 / 8 == 0 then 1 else 0) ∧ r.2.2.2.2.2.1 = 0 := by decide
theorem cleanup : ∀ r ∈ rows,
  r.2.2.2.2.1 = (if eligible r.1 && (r.1 / 8 == 0 || r.1 / 8 == 3) then 1 else 0) := by decide
theorem reasonPriority : ∀ r ∈ rows, r.2.2.2.2.2.2.1 = reason r.1 := by decide
theorem readinessDisposition : ∀ r ∈ rows,
  r.2.2.2.2.2.2.2 = (if eligible r.1 && r.1 / 8 >= 2 then 0 else 1) := by decide
#print axioms fullCoverage
#print axioms preparationCalls
#print axioms creationGate
#print axioms publicationGate
#print axioms cleanup
#print axioms reasonPriority
#print axioms readinessDisposition
end InkleberryPreparation
