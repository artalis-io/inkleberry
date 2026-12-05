import LaneGuards
namespace InkleberryLanes
-- Rows come from the production C predicates, enumerated over independent full domains.
theorem retireComplete : ∀ s : Fin 8,
  (retireRows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem lookupComplete : ∀ s : Fin 8,
  (lookupRows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem retireSafe : ∀ row ∈ retireRows,
  row.2 = (if row.1 = 3 then 1 else 0) := by decide
theorem lookupSafe : ∀ row ∈ lookupRows,
  row.2 = (if row.1 = 7 then 1 else 0) := by decide
theorem admitComplete : ∀ s : Fin 8,
  (admitRows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem admitSafe : ∀ row ∈ admitRows,
  row.2 = (if row.1 = 2 then 1 else 0) := by decide
#print axioms admitComplete
#print axioms admitSafe
-- Unbounded arithmetic statement; C admission separately checks the uint64 bound.
theorem nextGenerationNonzero (n : Nat) : n + 1 ≠ 0 := fun h => Nat.noConfusion h
theorem previousGenerationRejected (n : Nat) : n ≠ n + 1 := Nat.ne_of_lt (Nat.lt_succ_self n)
#print axioms retireComplete
#print axioms lookupComplete
#print axioms retireSafe
#print axioms lookupSafe
#print axioms nextGenerationNonzero
#print axioms previousGenerationRejected
end InkleberryLanes
