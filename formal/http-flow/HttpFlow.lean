import FlowData
namespace InkleberryHttpFlow
theorem fullDomains : domain = List.range 14 ∧ statuses = [0,1,2,3,4,5,99] := by decide
theorem complete : ∀ s : Fin 14, (rows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem blockedRetains : ∀ r ∈ rows, r.1 / 2 = 1 →
  r.2.1 = 1 ∧ r.2.2.1 = 0 ∧ r.2.2.2.1 = 0 := by decide
theorem fatalAborts : ∀ r ∈ rows, r.1 ≥ 4 →
  r.2.2.2.1 = 1 ∧ r.2.2.1 = 0 := by decide
theorem successFinishesOnlyTerminal : ∀ r ∈ rows, r.1 < 2 →
  r.2.1 = 0 ∧ r.2.2.2.1 = 0 ∧ r.2.2.1 = r.1 := by decide
theorem singleAttempt : ∀ r ∈ rows, r.2.2.2.2 = 1 := by decide
#print axioms fullDomains
#print axioms complete
#print axioms blockedRetains
#print axioms fatalAborts
#print axioms successFinishesOnlyTerminal
#print axioms singleAttempt
end InkleberryHttpFlow
