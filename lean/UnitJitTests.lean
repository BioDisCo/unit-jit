import UnitJit
import UnitJitSource

/-! Regression examples checked by the Lean kernel during the default build. -/

namespace UnitJit.Scalar.Examples

-- The dimension is the exponent of length in the canonical unit.
private def lengths : String → Kind Int := fun _ => .quantity 1

private def source : Source := .bin .mul (.lit 2) (.cast (.bin .add (.var "a") (.var "b")))
private def grouped : Target := .bin .mul (.lit 2) (.bin .add (.var "a") (.var "b"))
private def regrouped : Target := .bin .add (.bin .mul (.lit 2) (.var "a")) (.var "b")

example : validate lengths source grouped = some (.quantity 1) := by decide
example : validate lengths source regrouped = none := by decide

private def arithmetic : Arithmetic Int where
  literal := Int.ofNat
  apply
    | .add => (· + ·)
    | .mul => (· * ·)

private def inputs (x : String) : Int := if x = "a" then 2 else 3

example : grouped.eval arithmetic inputs = 10 := by decide
example : regrouped.eval arithmetic inputs = 7 := by decide

private def square : Source := .bin .mul (.var "a") (.var "a")
example : validate lengths square square.erase = some (.quantity 2) := by decide

private def badSum : Source := .bin .add (.var "a") (.var "area")
example : validate (fun x => if x = "area" then .quantity (2 : Int) else .quantity 1)
    badSum badSum.erase = none := by decide

private def metre : StorageUnit Int := .quantity 1 ⟨1, by decide +kernel⟩
private def centimetre : StorageUnit Int := .quantity 1 ⟨1/100, by decide +kernel⟩
private def mixed (x : String) : StoredValue Int :=
  if x = "m" then ⟨metre, 1⟩ else ⟨centimetre, 25⟩

private def metresFirst : Source := .bin .add (.var "m") (.var "cm")
private def centimetresFirst : Source := .bin .add (.var "cm") (.var "m")

-- The order selects a different storage unit, but both sums normalize to 5/4 metres.
example : (metresFirst.evalStored mixed).map StoredValue.magnitude = some (5/4) := by decide +kernel
example : (centimetresFirst.evalStored mixed).map StoredValue.magnitude = some 125 := by decide +kernel
example : (centimetresFirst.evalStored mixed).map StoredValue.normalize =
    some ⟨.quantity 1, 5/4⟩ := by decide +kernel

private def area : Source := .bin .mul metresFirst centimetresFirst
example : (area.evalStored mixed).map StoredValue.normalize =
    some ⟨.quantity 2, 25/16⟩ := by decide +kernel
example : ((Source.bin .add area metresFirst).evalStored mixed).isNone := by decide +kernel

-- Reading the sum in centimetres must divide the entire canonical sum by 1/100.
private def inCm : MagnitudeRead Int := .inUnit 1 ⟨1/100, by decide +kernel⟩
private def sumTarget := MagnitudeTarget.ofScalar metresFirst.erase

example : (metresFirst.evalStored mixed).bind inCm.read = some 125 := by decide +kernel
example : validateMagnitude lengths metresFirst inCm (.divBy sumTarget (1/100)) := by decide +kernel
example : validateMagnitude lengths metresFirst inCm (.divBy sumTarget 100) = false := by decide +kernel
example : validateMagnitude lengths metresFirst inCm
    (.bin .add (.var "m") (.divBy (.var "cm") (1/100))) = false := by decide +kernel
example : validateMagnitude lengths area inCm (.divBy (.ofScalar area.erase) (1/100)) = false := by
  decide +kernel
example : validateMagnitude lengths metresFirst .base sumTarget := by decide
example : validateMagnitude lengths metresFirst .bare sumTarget = false := by decide

-- At a gap equal to the combined radii the approximations can coincide.
example : Rounding.Within 1 0 1 ∧ Rounding.Within 1 2 1 ∧
    (0 : Rat) < 2 ∧ ¬ (1 : Rat) < 1 := by unfold Rounding.Within; decide +kernel

-- Lean's binary64 model checks the evaluation orders from the centimetre example.
-- The literals 1, 6, and 7 are exact. The conversion factor 0.01 is rounded.
example : ((1 : Float) + 6 == 7) = true := by decide +kernel
example : ((1 : Float) * 0.01 + 6 * 0.01 == 7 * 0.01) = false := by decide +kernel

section CountedLoops

open Loop

private def sumBody : List (Assignment Source) := [⟨"m", metresFirst⟩]
private def eraseBody (body : List (Assignment Source)) : List (Assignment Target) :=
  body.map (fun s => ⟨s.name, s.rhs.erase⟩)

example : validateLoop lengths sumBody (eraseBody sumBody) := by decide
example : validateLoop lengths sumBody [⟨"m", .var "cm"⟩] = false := by decide
example : validateLoop lengths sumBody [⟨"cm", metresFirst.erase⟩] = false := by decide
example : validateLoop lengths sumBody [] = false := by decide

-- The zero case keeps the initial metre. Four quarter-metre increments give two metres.
example : ((runSource sumBody mixed 0).map fun ρ => (ρ "m").normalize) =
    some ⟨.quantity 1, 1⟩ := by decide +kernel
example : ((runSource sumBody mixed 4).map fun ρ => (ρ "m").normalize) =
    some ⟨.quantity 1, 2⟩ := by decide +kernel
example : runTarget (eraseBody sumBody) (fun x => (mixed x).normalize.magnitude) 4 "m" = 2 := by
  decide +kernel

-- The second RHS reads the updated area. The last assignment restores m to length.
private def temporaryArea : List (Assignment Source) :=
  [⟨"m", .bin .mul (.var "m") (.var "cm")⟩, ⟨"area", .var "m"⟩, ⟨"m", .var "cm"⟩]
private def loopKinds (x : String) : Kind Int := .quantity (if x = "area" then 2 else 1)

example : validateLoop loopKinds temporaryArea (eraseBody temporaryArea) := by decide
example : validateLoop loopKinds (temporaryArea.take 2) (eraseBody (temporaryArea.take 2)) =
    false := by decide
example : runTarget (eraseBody temporaryArea) (fun x => if x = "m" then 4 else 3) 2 "area" = 9 := by
  decide +kernel

end CountedLoops

section CachedReads

open CachedConversion

private def shortStride : Destination Int := ⟨1, "meter", 2, by decide +kernel⟩
private def longStride : Destination Int := ⟨1, "meter", 3, by decide +kernel⟩

example : canReuse shortStride (some longStride) = false := by decide +kernel
example : canReuse longStride (some shortStride) = false := by decide +kernel
example : canReuse shortStride (some {shortStride with baseUnit := "centimeter"}) = false := by
  decide +kernel
example : canReuse shortStride none = false := by decide +kernel

-- On six metres an unguarded divisor of two gives three after the unit has changed to three metres.
example : evalCurrent (.var "x") (fun _ => ⟨metre, 6⟩) (some longStride) = some 2 ∧
    (MagnitudeTarget.divBy (.var "x") shortStride.scale.val).eval (fun _ => 6) = 3 := by
  decide +kernel

end CachedReads

section DirectPlanErrors

open DirectPlan

private def speedRead : Read :=
  ⟨"speed", .binary .div (.unit ⟨"reg", "km"⟩) (.unit ⟨"reg", "hour"⟩)⟩
private def speedPlan : Plan := ⟨speedRead, .var "speed", speedRead.dest.refs⟩

example : DirectPlan.validate speedRead speedPlan = true := by decide
example : DirectPlan.validate speedRead {speedPlan with guarded := [⟨"reg", "km"⟩]} = false := by
  decide

private def lookupError : Backend Nat Nat Nat Nat String where
  lookup _ name := .error name
  literal _ := 1
  unary _ x := .ok x
  binary _ _ _ := .error "unit arithmetic"
  convert _ _ := .error "conversion"

-- Both symbols would fail. The first lookup error is the observable one.
example : speedRead.eval lookupError (fun _ => 0) (fun _ => 1) = .error "km" := rfl
example : speedRead.eval {lookupError with lookup := fun _ _ => .ok 1}
    (fun _ => 0) (fun _ => 1) = .error "unit arithmetic" := rfl
example : speedRead.eval
    { lookupError with
      lookup := fun _ _ => .ok 1
      binary := fun _ _ _ => .ok 1 }
    (fun _ => 0) (fun _ => 1) = .error "conversion" := rfl

end DirectPlanErrors

end UnitJit.Scalar.Examples
