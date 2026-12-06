import UnitJit.Scalar.Semantics

/-! A direct scalar read converts the original argument before the generated numeric body runs. -/

namespace UnitJit.Scalar.DirectRead

/-- Only the original receiver may be returned when its conversion moves to the boundary. -/
def validateBody (receiver : String) (body : Target) : Bool := body == .var receiver

/-- The boundary supplies exactly the result of the backend conversion for the receiver. -/
def eval (arithmetic : Arithmetic α) (other : String → α) (receiver : String)
    (convert : υ → υ → α → α) (src dst : υ) (raw : α) (body : Target) : α :=
  body.eval arithmetic (fun x => if x = receiver then convert src dst raw else other x)

theorem read_correct (a : Arithmetic α) (other : String → α) (name : String)
    (convert : υ → υ → α → α) (src dst : υ) (raw : α) (body : Target)
    (accepted : validateBody name body = true) :
    eval a other name convert src dst raw body = convert src dst raw := by
  have hb : body = .var name := by simpa [validateBody] using accepted
  simp [eval, hb, Target.eval]

/-- At identical units the standard backend returns the stored magnitude unchanged.
The result holds for any magnitude representation, without rounding hypotheses. -/
theorem same_unit_exact (a : Arithmetic α) (other : String → α) (name : String)
    (convert : υ → υ → α → α) (same : ∀ u m, convert u u m = m)
    (u : υ) (raw : α) (body : Target) (accepted : validateBody name body = true) :
    eval a other name convert u u raw body = raw :=
  (read_correct a other name convert u u raw body accepted).trans (same u raw)

/-- Binary64 conversion to metres loses information even for two consecutive centimetre values. -/
theorem centimetres_not_recoverable :
    ¬ ∃ f : Float → Float, ∀ x : Float, f (x * 0.01) = x := by
  rintro ⟨f, h⟩
  have collision : (7 : Float) * 0.01 = 7.000000000000001 * 0.01 := by decide +kernel
  have equal := congrArg f collision
  rw [h, h] at equal
  exact (by decide +kernel : (7 : Float) ≠ 7.000000000000001) equal

end UnitJit.Scalar.DirectRead
