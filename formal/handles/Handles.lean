import HandlesData
set_option maxRecDepth 8192
namespace InkleberryHandles
theorem fullDomains : modelDomain = List.range 8 ∧ sessionDomain = List.range 16 ∧
  requestDomain = List.range 4 ∧ prepareDomain = List.range 40 := by decide
theorem completeAll : (∀ s : Fin 8, (model.filter (fun r => r.1 == s.val)).length = 1) ∧
 (∀ s : Fin 16, (session.filter (fun r => r.1 == s.val)).length = 1) ∧
 (∀ s : Fin 4, (request.filter (fun r => r.1 == s.val)).length = 1) ∧
 (∀ s : Fin 40, (prepare.filter (fun r => r.1 == s.val)).length = 1) := by decide
theorem modelClose : ∀ r ∈ model, r.2.1 = (if r.1 % 4 ≠ 0 then 1 else if r.1 ≥ 4 then 2 else 0) ∧
 r.2.2 = (if r.1 = 0 then 0 else 1) := by decide
theorem sessionClose : ∀ r ∈ session, r.2.1 = (if r.1 % 8 ≠ 0 then 1 else if r.1 ≥ 8 then 2 else 0) := by decide
theorem requestClose : ∀ r ∈ request, r.2.1 = (if r.1 = 0 then 0 else 1) := by decide
theorem childConservation : (∀ r ∈ session, r.2.2.1 = r.2.2.2 ∧ r.2.2.1 = (if r.1 = 0 then 0 else 1)) ∧
 (∀ r ∈ request, r.2.2.1 = r.2.2.2 ∧ r.2.2.1 = (if r.1 = 0 then 0 else 1)) := by decide
theorem preparation : ∀ r ∈ prepare,
 r.2.1 = (if r.1 / 4 % 2 = 1 then 1 else if r.1 / 8 ≠ 0 then 3 else if r.1 % 4 = 0 then 0 else if r.1 % 4 = 1 then 1 else 2) ∧
 r.2.2.1 = (if r.1 / 4 % 2 = 1 ∨ r.1 / 8 ≠ 0 then r.1 / 8 else if r.1 % 4 = 0 then 1 else if r.1 % 4 = 1 then 0 else 2) ∧
 r.2.2.2.1 = (if r.1 / 8 = 0 ∧ r.1 / 4 % 2 = 0 ∧ (r.1 % 4 = 0 ∨ r.1 % 4 = 3) then 1 else 0) ∧
 r.2.2.2.2 = 1 := by decide
#print axioms fullDomains
#print axioms completeAll
#print axioms modelClose
#print axioms sessionClose
#print axioms requestClose
#print axioms childConservation
#print axioms preparation
end InkleberryHandles
