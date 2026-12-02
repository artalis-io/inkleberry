import BudgetData
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
namespace InkleberryBudget
def inputs : List (List Nat) := (List.range 7).flatMap fun p =>
  (List.range 4).flatMap fun c => (List.range 5).map fun l => [p,c,l]
def maximum : Nat := 18446744073709551615
def payload (h p : Nat) : Nat := [0,1,h-1,h,maximum-h,maximum-h+1,maximum][p]!
def current (h c : Nat) : Nat := [0,h,h+1,maximum][c]!
def limit (h l : Nat) : Nat := [0,h,h+1,2*h,maximum][l]!
def admitBudget (h : Nat) (r : List Nat) : Bool :=
  let total := h + payload h r[0]!
  total <= maximum && current h r[1]! <= limit h r[2]! &&
    total <= limit h r[2]! - current h r[1]!
theorem fullCoverage : domain = inputs ∧ rows.map (List.take 3) = domain ∧
  released.map (fun r => r[0]!) = [0,1] := by decide
-- The normalized relation must agree for each reviewed 64-bit header extent.
-- Actual numeric extents are checked by the independent Python/C oracle.
theorem admission : ∀ h ∈ [8,16,32], ∀ r ∈ rows,
  r[3]! = (if admitBudget h r then 1 else 0) := by decide
theorem reservedBeforeUpstream : ∀ r ∈ rows, r[4]! = 1 := by decide
theorem failedUpstreamRefunds : ∀ r ∈ rows, r[5]! = 1 ∧ r[6]! = 1 := by decide
theorem releaseOrdering : ∀ r ∈ released,
  r[1]! = 1 ∧ r[2]! = 1 ∧ r[3]! = 1 ∧ r[4]! = 1 := by decide
theorem reservationBound (old total cap : Nat) (h : old <= cap)
  (space : total <= cap-old) : old+total <= cap := by omega
theorem exactRefund (old total : Nat) : old+total-total = old := Nat.add_sub_cancel old total
#print axioms fullCoverage
#print axioms admission
#print axioms reservedBeforeUpstream
#print axioms failedUpstreamRefunds
#print axioms releaseOrdering
#print axioms reservationBound
#print axioms exactRefund
end InkleberryBudget
