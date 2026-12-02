import StartupData
namespace InkleberryStartup
theorem fullCoverage : failureDomain = List.range 11 ∧ stopDomain = List.range 9 ∧
  (∀ f : Fin 11, ∀ s : Fin 9,
  (rows.filter (fun r => r.1 == f.val && r.2.1 == s.val)).length = 1) := by decide
theorem stageChain : ∀ r ∈ rows,
  r.2.2.1 = (if 1 ≤ r.1 ∧ r.1 ≤ 7 then 2^r.1-1 else 127) := by decide
theorem readinessGate : ∀ r ∈ rows,
  r.2.2.2.1 = (if r.2.1 = 0 ∧ (r.1 = 0 ∨ r.1 ≥ 9) then 1 else 0) := by decide
theorem closeOrdering : ∀ r ∈ rows,
  r.2.2.2.2.1 = (if 1 ≤ r.1 ∧ r.1 ≤ 7 ∨ r.1 = 8 ∧ r.2.1 = 0 then 0
    else if r.1 = 9 then 1 else 12) := by decide
theorem disposition : ∀ r ∈ rows,
  r.2.2.2.2.2 = (if r.1 = 0 ∨ r.1 = 8 ∧ r.2.1 ≠ 0 then 0 else 1) := by decide
#print axioms fullCoverage
#print axioms stageChain
#print axioms readinessGate
#print axioms closeOrdering
#print axioms disposition
end InkleberryStartup
