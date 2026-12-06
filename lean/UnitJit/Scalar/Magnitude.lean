import UnitJit.Scalar.Normalization

/-! Validation of a final scalar magnitude read from a quantity expression. -/

namespace UnitJit.Scalar

/-- An explicit destination is a statically resolved multiplicative unit. -/
inductive MagnitudeRead (δ : Type) where
  | base
  | inUnit (dimension : δ) (scale : {s : Rat // 0 < s})
  | bare

/-- Target arithmetic with division by a constant, including proposed incorrect trees. -/
inductive MagnitudeTarget where
  | lit (n : Nat)
  | var (name : String)
  | bin (op : BinOp) (left right : MagnitudeTarget)
  | divBy (arg : MagnitudeTarget) (divisor : Rat)
  deriving DecidableEq, Repr

def MagnitudeTarget.ofScalar : Target → MagnitudeTarget
  | .lit n => .lit n
  | .var x => .var x
  | .bin op l r => .bin op (ofScalar l) (ofScalar r)

def MagnitudeTarget.eval (ρ : String → Rat) : MagnitudeTarget → Rat
  | .lit n => n
  | .var x => ρ x
  | .bin op l r => rationalArithmetic.apply op (l.eval ρ) (r.eval ρ)
  | .divBy e t => e.eval ρ / t

private theorem eval_ofScalar (ρ : String → Rat) (e : Target) :
    (MagnitudeTarget.ofScalar e).eval ρ = e.eval rationalArithmetic ρ := by
  induction e with
  | lit | var => rfl
  | bin _ _ _ hl hr => simp [MagnitudeTarget.ofScalar, MagnitudeTarget.eval, Target.eval, hl, hr]

/-- Pint-style read on the stored value. Convert from the source unit into the destination. -/
def MagnitudeRead.read [DecidableEq δ] (r : MagnitudeRead δ) (x : StoredValue δ) : Option Rat :=
  match x.unit, r with
  | .quantity _ _, .bare => some x.magnitude
  | .quantity _ s, .base => some (s.val * x.magnitude)
  | .quantity d s, .inUnit j t =>
    if d = j then some ((s.val / t.val) * x.magnitude) else none
  | .plain, _ => none

def validateMagnitude [DecidableEq δ] [Add δ] (Γ : String → Kind δ)
    (s : Source) (r : MagnitudeRead δ) (target : MagnitudeTarget) : Bool := Id.run do
  let some (.quantity d) := s.infer Γ | return false
  let e := MagnitudeTarget.ofScalar s.erase
  match r with
  | .base => return target == e
  | .inUnit j t => return d == j && target == .divBy e t.val
  | .bare => return false

/-- Every accepted target returns the same plain magnitude as the source read, for all
input storage scales. For an explicit unit the divisor applies to the whole receiver. -/
theorem validateMagnitude_sound [DecidableEq δ] [Add δ]
    (Γ : String → Kind δ) (ρ : String → StoredValue δ)
    (matchesKinds : ∀ x, (ρ x).unit.kind = Γ x) (s : Source) (r : MagnitudeRead δ)
    (t : MagnitudeTarget) (h : validateMagnitude Γ s r t = true) :
    (s.evalStored ρ).bind r.read = some (t.eval (fun x => (ρ x).normalize.magnitude)) := by
  cases hi : s.infer Γ with
  | none => simp [validateMagnitude, hi] at h
  | some k =>
    cases k with
    | plain => simp [validateMagnitude, hi] at h
    | quantity d =>
      have hn := validate_normalized_sound Γ ρ matchesKinds s s.erase (.quantity d)
        ((validate_eq_some_iff ..).2 ⟨rfl, hi⟩)
      cases he : s.evalStored ρ with
      | none => simp [he] at hn
      | some x =>
        obtain ⟨u, m⟩ := x
        cases u with
        | plain => simp [he, StoredValue.normalize, StorageUnit.kind] at hn
        | quantity j a =>
          simp [he, StoredValue.normalize, StorageUnit.kind, StorageUnit.scale] at hn
          obtain ⟨rfl, hm⟩ := hn
          change a.val * m = s.erase.eval rationalArithmetic (fun x => (ρ x).normalize.magnitude) at hm
          cases r with
          | bare => simp [validateMagnitude, hi] at h
          | base =>
            simp [validateMagnitude, hi] at h
            subst t
            simpa [MagnitudeRead.read, eval_ofScalar] using hm
          | inUnit k b =>
            simp [validateMagnitude, hi] at h
            obtain ⟨rfl, rfl⟩ := h
            simp [MagnitudeRead.read, MagnitudeTarget.eval, eval_ofScalar, ← hm]
            rw [Rat.div_def, Rat.div_def, Rat.mul_assoc, Rat.mul_assoc, Rat.mul_comm b.val⁻¹ m]

/-- Even for a fixed dimension, canonical magnitude alone cannot recover a bare magnitude. -/
theorem bare_not_recoverable (d : δ) :
    ¬ ∃ f : Rat → Rat, ∀ (s : {s : Rat // 0 < s}) (m : Rat),
      f (StoredValue.normalize (⟨.quantity d s, m⟩ : StoredValue δ)).magnitude = m := by
  rintro ⟨f, h⟩
  have metre := h ⟨1, by decide +kernel⟩ 1
  have cm := h ⟨1/100, by decide +kernel⟩ 100
  change f (1 * 1) = 1 at metre
  change f ((1/100) * 100) = 100 at cm
  rw [show (1/100 : Rat) * 100 = 1 * 1 by decide +kernel, metre] at cm
  exact (by decide +kernel : (1 : Rat) ≠ 100) cm

end UnitJit.Scalar
