import ProviderRefillGuards
namespace InkleberryProviderRefill
-- Complete independent C truth table: attached, generation match, nonzero ticket.
theorem lookupComplete : ∀ s : Fin 8,
  (lookupRows.filter (fun r => r.1 == s.val)).length = 1 := by decide
theorem lookupSafe : ∀ row ∈ lookupRows,
  row.2 = (if row.1 = 7 then 1 else 0) := by decide
#print axioms lookupComplete
#print axioms lookupSafe
end InkleberryProviderRefill
