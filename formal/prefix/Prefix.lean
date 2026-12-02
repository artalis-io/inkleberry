import PrefixData
set_option maxRecDepth 8192
namespace InkleberryPrefix
def same (a b : Nat) : Bool := b != 0 && a == b
theorem fullCoverage : scopeDomain = List.range 4 ∧ faultDomain = List.range 3 ∧
  (∀ a : Fin 4, ∀ b : Fin 4, ∀ f : Fin 3,
    (rows.filter (fun r => r.1 == a.val && r.2.1 == b.val && r.2.2.1 == f.val)).length = 1) := by decide
theorem disableBeforeChange : ∀ r ∈ rows, r.2.2.2.2.1 = (if same r.1 r.2.1 then 0 else 1) := by decide
theorem enableAfterDisable : ∀ r ∈ rows,
  r.2.2.2.2.2.1 = (if !same r.1 r.2.1 && r.2.1 != 0 && r.2.2.1 != 1 then 1 else 0) := by decide
theorem failureDisposition : ∀ r ∈ rows,
  r.2.2.2.1 = (if !same r.1 r.2.1 && (r.2.2.1 == 1 || r.2.1 != 0 && r.2.2.1 == 2) then 1 else 0) := by decide
theorem scopePublication : ∀ r ∈ rows,
  r.2.2.2.2.2.2 = (if same r.1 r.2.1 then r.1 else if r.2.2.1 = 0 then r.2.1 else 0) := by decide
#print axioms fullCoverage
#print axioms disableBeforeChange
#print axioms enableAfterDisable
#print axioms failureDisposition
#print axioms scopePublication
end InkleberryPrefix
