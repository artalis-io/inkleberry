import ExtentsData
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000
namespace InkleberryExtents
def maximum : Nat := 18446744073709551615
def values : List Nat := [0,1,2,maximum/2,maximum/2+1,maximum-1,maximum]
def shape (n : Nat) : List Nat := [[],[0],[1],[2,3],[maximum],[maximum,2],
  [maximum/2+1,2],[0,maximum],[maximum,0],[maximum,2,0],[1,1,1,1,1,1,1,1,1],[maximum/2+1]][n]!
def layouts : List (List Nat) := [[0,0,0,0],[0,0,1,1],[0,0,2,2],[0,0,6,6],
  [1,1,7,7],[8,8,32,32],[1,0,1,2],[0,1,2,1],[0,2,3,1],[0,1,0,0],
  [0,maximum,maximum,0],[0,0,maximum,0],[0,0,0,1],[0,0,1,2],[1,1,1,1],[0,0,4,4]]
def checkedProduct (cap acc : Nat) : List Nat → Option Nat
  | [] => some acc
  | x::xs => if acc*x <= cap then checkedProduct cap (acc*x) xs else none
def admitted (k : Nat) : Bool := Id.run do
  let dtype := k/192
  let dims := shape (k/16%12)
  let l := layouts[k%16]!
  if dtype >= 4 || dims.length > 8 then return false
  let some elements := checkedProduct maximum 1 dims | return false
  let width := if dtype == 2 then 4 else if dtype == 1 then 2 else 1
  let expected := elements*width
  let pad := l[0]!; let offset := l[1]!; let last := l[2]!; let payload := l[3]!
  return expected <= maximum && last >= offset && expected == last-offset &&
    pad <= payload && offset <= payload && expected <= payload-offset &&
    pad+expected == payload && !(pad>0 && expected>0 && offset<pad)
theorem fullCoverage : domain = (List.range 15).map (fun i => (List.range 64).map (fun j => 64*i+j)) ∧
  batches.map (fun batch => batch.map (fun r=>r[0]!))=domain ∧
  mathDomain=List.range 98 ∧ arithmetic.map (fun r=>r[0]!)=mathDomain ∧
  headers.map (fun r=>r[0]!)=List.range 15 := by decide
def operation (k : Nat) : Nat := if k%2=0 then values[k/14]!+values[k/2%7]! else values[k/14]!*values[k/2%7]!
theorem arithmeticAdmission : ∀ r ∈ arithmetic,
  r[1]! = (if operation r[0]! <= maximum then 1 else 0) ∧
  r[2]! = (if operation r[0]! <= maximum then operation r[0]! else 17) := by decide
theorem artifactAdmission : ∀ batch ∈ batches, ∀ r ∈ batch, r[1]! = (if admitted r[0]! then 0 else 1) := by decide
theorem boundedPublication : ∀ batch ∈ batches, ∀ r ∈ batch, r[2]! = 1 ∧ r[3]! = 1 ∧ r[4]! = 1 := by decide
theorem headerAdmission : ∀ r ∈ headers, r[1]! = (if r[0]! = 10 then 0 else 1) ∧ r[2]! = 1 ∧ r[3]! = 1 := by decide
theorem spanBound (size base offset bytes : Nat) (hb : base<=size)
  (ho : offset<=size-base) (hn : bytes<=size-base-offset) : base+offset+bytes<=size := by omega
theorem headerBound (size header : Nat) (hs : 8<=size) (hh : header<=size-8) : 8+header<=size := by omega
theorem multiplyBound (a b cap : Nat) (hb : 0<b) (h : a<=cap/b) : a*b<=cap :=
  (Nat.le_div_iff_mul_le hb).mp h
theorem productBound (cap acc out : Nat) (xs : List Nat) (ha : acc<=cap)
  (h : checkedProduct cap acc xs=some out) : out<=cap := by
  induction xs generalizing acc with
  | nil => simp [checkedProduct] at h; omega
  | cons x xs ih =>
    simp only [checkedProduct] at h
    split at h
    next bound => exact ih (acc*x) bound h
    next bound => simp at h
#print axioms fullCoverage
#print axioms arithmeticAdmission
#print axioms artifactAdmission
#print axioms boundedPublication
#print axioms headerAdmission
#print axioms spanBound
#print axioms headerBound
#print axioms multiplyBound
#print axioms productBound
end InkleberryExtents
