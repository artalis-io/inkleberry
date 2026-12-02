import CancelData
namespace InkleberryCancellation
-- Independent full reachable domain: two monotone flags, four states.
theorem fullDomain : domain = [0, 1, 2, 3] := by decide
def rowsFor (s : Fin 4) := rows.filter (fun r => r.1 == s.val)
def lookup (s : Fin 4) : Nat × Nat :=
  match rowsFor s with
  | [(_, n, d)] => (n, d)
  | _ => (0, 0)
theorem complete : ∀ s : Fin 4, (rowsFor s).length = 1 := by decide
theorem decisionPriority : ∀ s : Fin 4,
  (lookup s).2 = (if s.val ≥ 2 then 3 else if s.val % 2 = 1 then 2 else 1) := by decide
theorem preservesFlags : ∀ s : Fin 4,
  (lookup s).1 = (if s.val = 0 then 1 else s.val) := by decide
theorem acceptedUnsealed : ∀ s : Fin 4,
  (lookup s).2 = 1 → (lookup s).1 % 2 = 1 ∧ (lookup s).1 < 2 := by decide
theorem sealedTooLate : ∀ s : Fin 4,
  s.val ≥ 2 → lookup s = (s.val, 3) := by decide
#print axioms fullDomain
#print axioms complete
#print axioms decisionPriority
#print axioms preservesFlags
#print axioms acceptedUnsealed
#print axioms sealedTooLate
end InkleberryCancellation
