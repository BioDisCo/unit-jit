import UnitJit.Scalar.Normalization

/-! Straight-line assignments to scalar locals and iteration of a validated block. -/

namespace UnitJit.Scalar.Loop

/-- Augmented assignment to a scalar name is represented by reading that name in the RHS. -/
structure Assignment (expr : Type) where
  name : String
  rhs : expr

abbrev Env (α : Type) := String → α

private def write (ρ : Env α) (name : String) (value : α) : Env α :=
  fun x => if x = name then value else ρ x

/-- Check each RHS in the environment produced by all preceding assignments. -/
def checkBlock [DecidableEq δ] [Add δ] (Γ : Env (Kind δ)) :
    List (Assignment Source) → List (Assignment Target) → Option (Env (Kind δ))
  | [], [] => some Γ
  | s :: ss, t :: ts => do
    if s.name ≠ t.name then none else
      let k ← validate Γ s.rhs t.rhs
      checkBlock (write Γ s.name k) ss ts
  | _, _ => none

/-- Only written locals can have a different kind at the end of one iteration. -/
def validateLoop [DecidableEq δ] [Add δ] (Γ : Env (Kind δ))
    (ss : List (Assignment Source)) (ts : List (Assignment Target)) : Bool :=
  match checkBlock Γ ss ts with
  | none => false
  | some Δ => ss.all (fun s => Δ s.name == Γ s.name)

def evalSource [DecidableEq δ] [Add δ] (ρ : Env (StoredValue δ)) :
    List (Assignment Source) → Option (Env (StoredValue δ))
  | [] => some ρ
  | s :: ss => do
    let v ← s.rhs.evalStored ρ
    evalSource (write ρ s.name v) ss

def evalTarget (μ : Env Rat) : List (Assignment Target) → Env Rat
  | [] => μ
  | t :: ts => evalTarget (write μ t.name (t.rhs.eval rationalArithmetic μ)) ts

/-- Each source local has its declared kind and the corresponding target magnitude. -/
def Matches (Γ : Env (Kind δ)) (ρ : Env (StoredValue δ)) (μ : Env Rat) : Prop :=
  ∀ x, (ρ x).normalize = ⟨Γ x, μ x⟩

private theorem checkBlock_frame [DecidableEq δ] [Add δ]
    {ss : List (Assignment Source)} {ts : List (Assignment Target)}
    {Γ Δ : Env (Kind δ)} (h : checkBlock Γ ss ts = some Δ)
    (x : String) (unwritten : ∀ s ∈ ss, x ≠ s.name) : Δ x = Γ x := by
  induction ss generalizing Γ ts with
  | nil => cases ts <;> simp_all [checkBlock]
  | cons s ss ih =>
    cases ts with
    | nil => simp [checkBlock] at h
    | cons t ts =>
      by_cases names : s.name = t.name
      · cases hv : validate Γ s.rhs t.rhs with
        | none => simp [checkBlock, names, hv] at h
        | some k =>
          have next : checkBlock (write Γ s.name k) ss ts = some Δ := by
            simpa [checkBlock, names, hv] using h
          rw [ih next (fun a ha => unwritten a (List.mem_cons_of_mem _ ha))]
          simp [write, unwritten s (List.mem_cons_self ..)]
      · simp [checkBlock, names] at h

theorem checkBlock_sound [DecidableEq δ] [Add δ]
    {ss : List (Assignment Source)} {ts : List (Assignment Target)} {Γ Δ : Env (Kind δ)}
    {ρ : Env (StoredValue δ)} {μ : Env Rat} (h : checkBlock Γ ss ts = some Δ)
    (hm : Matches Γ ρ μ) :
    ∃ σ, evalSource ρ ss = some σ ∧ Matches Δ σ (evalTarget μ ts) := by
  induction ss generalizing Γ ts ρ μ with
  | nil =>
    cases ts with
    | nil => cases h; exact ⟨ρ, rfl, hm⟩
    | cons => simp [checkBlock] at h
  | cons s ss ih =>
    cases ts with
    | nil => simp [checkBlock] at h
    | cons t ts =>
      by_cases names : s.name = t.name
      · cases hv : validate Γ s.rhs t.rhs with
        | none => simp [checkBlock, names, hv] at h
        | some k =>
          have next : checkBlock (write Γ s.name k) ss ts = some Δ := by
            simpa [checkBlock, names, hv] using h
          have rhs := validate_normalized_sound Γ ρ
            (fun x => congrArg Value.kind (hm x)) s.rhs t.rhs k hv
          have mags : (fun x => (ρ x).normalize.magnitude) = μ :=
            funext (fun x => congrArg Value.magnitude (hm x))
          rw [mags] at rhs
          cases he : s.rhs.evalStored ρ with
          | none => simp [he] at rhs
          | some v =>
            simp [he] at rhs
            have step : Matches (write Γ s.name k) (write ρ s.name v)
                (write μ t.name (t.rhs.eval rationalArithmetic μ)) := by
              intro x
              by_cases hx : x = s.name <;> simp_all [write, Matches]
            obtain ⟨σ, hs, hσ⟩ := ih next step
            exact ⟨σ, by simpa [evalSource, he] using hs, hσ⟩
      · simp [checkBlock, names] at h

def runSource [DecidableEq δ] [Add δ] (ss : List (Assignment Source))
    (ρ : Env (StoredValue δ)) : Nat → Option (Env (StoredValue δ))
  | 0 => some ρ
  | n + 1 => (runSource ss ρ n).bind (fun σ => evalSource σ ss)

def runTarget (ts : List (Assignment Target)) (μ : Env Rat) : Nat → Env Rat
  | 0 => μ
  | n + 1 => evalTarget (runTarget ts μ n) ts

/-- After any number of iterations, the source succeeds and every scalar local agrees
with the target in canonical units, with the same kind as on entry to the loop. -/
theorem validateLoop_sound [DecidableEq δ] [Add δ]
    {Γ : Env (Kind δ)} {ss : List (Assignment Source)} {ts : List (Assignment Target)}
    {ρ : Env (StoredValue δ)} {μ : Env Rat} (h : validateLoop Γ ss ts = true)
    (hm : Matches Γ ρ μ) (n : Nat) :
    ∃ σ, runSource ss ρ n = some σ ∧ Matches Γ σ (runTarget ts μ n) := by
  cases hc : checkBlock Γ ss ts with
  | none => simp [validateLoop, hc] at h
  | some Δ =>
    have restored : Δ = Γ := by
      funext x
      by_cases hw : ∃ s ∈ ss, x = s.name
      · obtain ⟨s, hs, rfl⟩ := hw
        have writes : ∀ a ∈ ss, Δ a.name = Γ a.name := by simpa [validateLoop, hc] using h
        exact writes s hs
      · exact checkBlock_frame hc x (fun s hs hx => hw ⟨s, hs, hx⟩)
    subst Δ
    induction n with
    | zero => exact ⟨ρ, rfl, hm⟩
    | succ n ih =>
      obtain ⟨σ, hs, hσ⟩ := ih
      obtain ⟨τ, ht, hτ⟩ := checkBlock_sound hc hσ
      exact ⟨τ, by simpa [runSource, hs] using ht, hτ⟩

end UnitJit.Scalar.Loop
