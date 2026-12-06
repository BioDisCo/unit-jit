import UnitJit.Scalar.Semantics

/-! Translation validation for a supplied target tree. -/

namespace UnitJit.Scalar

variable {δ α : Type} [DecidableEq δ] [Add δ]

/-- Accept a target exactly when its tree is the source erasure and the source has a kind. -/
def validate (Γ : String → Kind δ) (s : Source) (t : Target) : Option (Kind δ) :=
  if s.erase = t then s.infer Γ else none

theorem validate_eq_some_iff (Γ : String → Kind δ) (s : Source) (t : Target) (k : Kind δ) :
    validate Γ s t = some k ↔ s.erase = t ∧ s.infer Γ = some k := by
  by_cases h : s.erase = t <;> simp [validate, h]

/-- Inference supplies the kind of the tagged evaluation and erasure supplies its magnitude.
This identity also covers rejection of incompatible operands. -/
theorem eval_erase (a : Arithmetic α) (Γ : String → Kind δ) (ρ : String → Value δ α)
    (matchesKinds : ∀ x, (ρ x).kind = Γ x) (s : Source) :
    s.eval a ρ = (s.infer Γ).map (fun k => ⟨k, s.erase.eval a (fun x => (ρ x).magnitude)⟩) := by
  induction s with
  | lit => rfl
  | var x => simp [Source.eval, Source.infer, Source.erase, Target.eval, ← matchesKinds x]
  | cast e ih => exact ih
  | bin op l r ihl ihr =>
    -- Substitute the two child results before checking the operator on their kinds.
    simp only [Source.eval, Source.infer, Source.erase, Target.eval, ihl, ihr]
    cases l.infer Γ with
    | none => rfl
    | some kl =>
      cases r.infer Γ with
      | none => rfl
      | some kr =>
        cases h : op.resultKind kl kr <;> simp [h]

/-- Every accepted target computes the source magnitude, and the checker returns the source
kind, for every input environment satisfying the declared variable kinds. -/
theorem validate_sound (a : Arithmetic α) (Γ : String → Kind δ) (ρ : String → Value δ α)
    (matchesKinds : ∀ x, (ρ x).kind = Γ x) (s : Source) (t : Target) (k : Kind δ)
    (accepted : validate Γ s t = some k) :
    s.eval a ρ = some ⟨k, t.eval a (fun x => (ρ x).magnitude)⟩ := by
  obtain ⟨rfl, inferred⟩ := (validate_eq_some_iff Γ s t k).mp accepted
  rw [eval_erase a Γ ρ matchesKinds s, inferred]
  rfl

end UnitJit.Scalar
