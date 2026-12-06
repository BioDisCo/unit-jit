import UnitJit.Scalar.Magnitude

/-! Reusing a validated explicit magnitude conversion across registry changes. -/

namespace UnitJit.Scalar.CachedConversion

/-- The canonical base unit names the basis in which this multiplicative scale is measured. -/
structure Destination (δ : Type) where
  dimension : δ
  baseUnit : String
  scale : {s : Rat // 0 < s}
  deriving DecidableEq

def Destination.asRead (u : Destination δ) : MagnitudeRead δ :=
  .inUnit u.dimension u.scale

/-- Preparation saves the resolved unit only after validating the emitted expression. -/
def prepare [DecidableEq δ] [Add δ] (Γ : String → Kind δ) (s : Source) (t : MagnitudeTarget)
    (resolved : Option (Destination δ)) : Option (Destination δ) :=
  resolved.filter (fun u => validateMagnitude Γ s u.asRead t)

/-- The current resolution is absent if a multiplicative conversion cannot be established. -/
def canReuse [DecidableEq δ] (saved : Destination δ) (current : Option (Destination δ)) : Bool :=
  current == some saved

/-- The original computation resolves the destination in the registry at call time. -/
def evalCurrent [DecidableEq δ] [Add δ] (s : Source) (ρ : String → StoredValue δ)
    (current : Option (Destination δ)) : Option Rat := do
  let u ← current
  let x ← s.evalStored ρ
  u.asRead.read x

/-- A cached target validated at preparation time computes the current source result
whenever the guard admits it, for any pair of preparation-time and call-time registries. -/
theorem reuse_sound [DecidableEq δ] [Add δ] (Γ : String → Kind δ)
    (ρ : String → StoredValue δ) (matchesKinds : ∀ x, (ρ x).unit.kind = Γ x)
    (s : Source) (t : MagnitudeTarget) (key : κ)
    (prepareRegistry callRegistry : κ → Option (Destination δ)) (saved : Destination δ)
    (prepared : prepare Γ s t (prepareRegistry key) = some saved)
    (admitted : canReuse saved (callRegistry key) = true) :
    evalCurrent s ρ (callRegistry key) = some (t.eval (fun x => (ρ x).normalize.magnitude)) := by
  have current : callRegistry key = some saved := by simpa [canReuse] using admitted
  rw [current]
  exact validateMagnitude_sound Γ ρ matchesKinds s saved.asRead t
    (Option.filter_eq_some_iff.mp prepared).2

/-- Execute the cached target only when the current lookup passes the guard. -/
def dispatch [DecidableEq δ] [Add δ] (ρ : String → StoredValue δ) (s : Source)
    (t : MagnitudeTarget) (saved : Destination δ) (current : Option (Destination δ)) : Option Rat :=
  if canReuse saved current then some (t.eval (fun x => (ρ x).normalize.magnitude))
  else evalCurrent s ρ current

/-- For every call-time registry, guarded dispatch has the source result, including
failure in the modeled source semantics. No stability hypothesis relates the two registries. -/
theorem dispatch_correct [DecidableEq δ] [Add δ] (Γ : String → Kind δ)
    (ρ : String → StoredValue δ) (matchesKinds : ∀ x, (ρ x).unit.kind = Γ x)
    (s : Source) (t : MagnitudeTarget) (key : κ)
    (prepareRegistry callRegistry : κ → Option (Destination δ)) (saved : Destination δ)
    (prepared : prepare Γ s t (prepareRegistry key) = some saved) :
    dispatch ρ s t saved (callRegistry key) = evalCurrent s ρ (callRegistry key) := by
  unfold dispatch
  split
  · exact (reuse_sound Γ ρ matchesKinds s t key prepareRegistry callRegistry saved prepared ‹_›).symm
  · rfl

/-- With positive scales, a cached divisor works for every canonical magnitude exactly
when it equals the current divisor. One input suffices to distinguish any unequal pair. -/
theorem divisor_correct_iff (saved current : {s : Rat // 0 < s}) :
    (∀ x : Rat, x / saved.val = x / current.val) ↔ saved = current := by
  constructor
  · intro h
    have hc := Rat.div_mul_cancel (a := saved.val) (Rat.ne_of_gt current.property)
    have one : saved.val / saved.val = 1 := by
      rw [Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt saved.property)]
    rw [← h saved.val, one, Rat.one_mul] at hc
    exact Subtype.ext hc.symm
  · rintro rfl x
    rfl

end UnitJit.Scalar.CachedConversion
