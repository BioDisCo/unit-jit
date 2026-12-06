import UnitJit.Scalar.Validation

namespace UnitJit.Scalar

/-- Interpret a literal or binary operation by constructing its syntax tree. -/
private def symbolic : Arithmetic Target := ⟨Target.lit, Target.bin⟩

private theorem eval_symbolic (t : Target) : t.eval symbolic Target.var = t := by
  induction t with
  | lit | var => rfl
  | bin op l r ihl ihr =>
    change Target.bin op (l.eval symbolic Target.var) (r.eval symbolic Target.var) = _
    rw [ihl, ihr]

/-- Acceptance characterizes preservation of kind and magnitude for all pure
interpretations of the literal and binary-operation symbols. -/
theorem validate_iff_universal {δ : Type} [DecidableEq δ] [Add δ]
    (Γ : String → Kind δ) (s : Source) (t : Target) (k : Kind δ) :
    validate Γ s t = some k ↔
      ∀ (α : Type) (a : Arithmetic α) (ρ : String → Value δ α),
        (∀ x, (ρ x).kind = Γ x) →
        s.eval a ρ = some ⟨k, t.eval a (fun x => (ρ x).magnitude)⟩ := by
  constructor
  · intro accepted α a ρ hρ
    exact validate_sound a Γ ρ hρ s t k accepted
  · intro preserves
    -- Give each variable its prescribed kind and its own name as a symbolic magnitude.
    let ρ : String → Value δ Target := fun x => ⟨Γ x, .var x⟩
    have same := preserves Target symbolic ρ (fun _ => rfl)
    rw [eval_erase symbolic Γ ρ (fun _ => rfl) s] at same
    change (s.infer Γ).map (fun d => Value.mk d (s.erase.eval symbolic Target.var)) =
      some ⟨k, t.eval symbolic Target.var⟩ at same
    simp only [eval_symbolic] at same
    -- A successful symbolic evaluation identifies both the inferred kind and the erased tree.
    apply (validate_eq_some_iff Γ s t k).mpr
    cases inferred : s.infer Γ with
    | none => simp [inferred] at same
    | some j =>
      simp only [inferred, Option.map_some, Option.some.injEq, Value.mk.injEq] at same
      exact ⟨same.2, congrArg some same.1⟩

end UnitJit.Scalar
