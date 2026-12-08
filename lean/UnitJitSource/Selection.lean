import PythonFragment

namespace UnitJitSource.Selection
open PythonFragment

/-- If two candidates become indistinguishable after conversion but swapping
them changes the winning position, no selector on converted values can always
choose the original winner. This applies to either minimum or maximum. -/
theorem collision_prevents_selection (encode : α → β) (takeSecond : α → α → Bool)
    {x y : α} (collision : encode x = encode y) (different : takeSecond x y ≠ takeSecond y x) :
    ¬ ∃ choose : β → β → Bool, ∀ a b, choose (encode a) (encode b) = takeSecond a b := by
  rintro ⟨choose, correct⟩
  apply different
  rw [← correct x y, ← correct y x, collision]

/-- Python's two-operand max replaces the first candidate exactly when the
second is greater. Converting these centimetre magnitudes loses that decision. -/
theorem binary64_max_counterexample :
    ¬ ∃ choose : Float → Float → Bool, ∀ a b, choose (a * 0.01) (b * 0.01) = decide (b > a) :=
  collision_prevents_selection (fun a : Float => a * 0.01) (fun a b => decide (b > a))
    (x := 7) (y := 7.000000000000001) (by decide +kernel) (by decide +kernel)

theorem binary64_min_counterexample :
    ¬ ∃ choose : Float → Float → Bool, ∀ a b, choose (a * 0.01) (b * 0.01) = decide (b < a) :=
  collision_prevents_selection (fun a : Float => a * 0.01) (fun a b => decide (b < a))
    (x := 7) (y := 7.000000000000001) (by decide +kernel) (by decide +kernel)

private def rule := pythonFromFile% "../../src/unit_jit/_calls.py" "_select"
private abbrev V := Value String
private def env : Globals String where
  constants
    | "PLAIN" => some (.identity 1)
    | "_UNKNOWN" => some (.identity 0)
    | _ => none

/-- Candidate schemas are represented by arbitrary object identities, with
1 denoting PLAIN. A SequenceValue exposes its element schemas via units. -/
private def candidates (xs : List Nat) : V := .list (xs.map Value.identity)
private def sequence (xs : List Nat) : V := .object "SequenceValue" fun field =>
  if field = "units" then some (candidates xs) else none

def select (args : List V) := (call rule [.list args] env).map Prod.fst

private def body := match rule.body with
  | .seq _ (.seq _ (.loop _ _ b)) => b
  | _ => Stmt.skip

private def walk (xs : List Nat) (f : Frame String) := do
  let last ← (xs.map Value.identity).foldlM (fun st v => exec body (st.bind "operand" v)) f
  eval last rule.result

private theorem walk_correct (xs : List Nat) (f : Frame String) (result : Nat)
    (plain : f.locals "PLAIN" = some (.identity 1))
    (unknown : f.locals "_UNKNOWN" = some (.identity 0))
    (current : f.locals "result" = some (.identity result)) :
    walk xs f = some (.identity (if xs.all (· == 1) then result else 0)) := by
  induction xs generalizing f result with
  | nil => simpa [walk, rule, eval] using current
  | cons x xs ih =>
    have cons : walk (x :: xs) f = (exec body (f.bind "operand" (.identity x)) >>= walk xs) := by
      simp [walk, List.foldlM_cons, Option.bind_assoc]
      rfl
    rw [cons]
    by_cases h : x = 1
    · subst x
      have step : exec body (f.bind "operand" (.identity 1)) = some (f.bind "operand" (.identity 1)) := by
        simp [body, rule, exec, eval, Frame.bind, plain]
      rw [step]
      simpa using ih (f.bind "operand" (.identity 1)) result
        (by simpa [Frame.bind] using plain) (by simpa [Frame.bind] using unknown)
        (by simpa [Frame.bind] using current)
    · let next := (f.bind "operand" (.identity x)).bind "result" (.identity 0)
      have step : exec body (f.bind "operand" (.identity x)) = some next := by
        simp [body, rule, exec, eval, next, Frame.bind, plain, unknown, h]
      rw [step]
      simpa [h] using ih next 0 (by simpa [next, Frame.bind] using plain)
        (by simpa [next, Frame.bind] using unknown) (by rfl)

/-- In the single-iterable form, the extracted rule examines every modeled
element schema, including the empty sequence. -/
theorem iterable_correct (xs : List Nat) :
    select [sequence xs] = some (.identity (if xs.all (· == 1) then 1 else 0)) := by
  let f := ((initial rule [.list [sequence xs]] env).bind "us" (candidates xs)).bind "result" (.identity 1)
  have run : select [sequence xs] = walk xs f := by
    simp [select, walk, f, rule, body, call, initial, exec, eval, Frame.bind, guard, sequence,
      candidates, iterValues, env, scalar, Option.bind_assoc, Function.comp_def, Option.map_bind]
  rw [run]
  exact walk_correct xs f 1 rfl rfl rfl

/-- For any two or more positional candidates, one nonplain schema anywhere
in the argument list forces the extracted admission rule to return _UNKNOWN. -/
theorem positional_correct (x y : Nat) (rest : List Nat) :
    let xs := x :: y :: rest
    select (xs.map Value.identity) = some (.identity (if xs.all (· == 1) then 1 else 0)) := by
  let xs := x :: y :: rest
  let f := (initial rule [candidates xs] env).bind "result" (.identity 1)
  have size : ¬ (((rest.length : Int) : Rat) + 1 + 1 = 1) := by
    exact_mod_cast (show ¬ ((rest.length : Int) + 1 + 1 = 1) by omega)
  have run : select (xs.map Value.identity) = walk xs f := by
    simp [select, walk, f, xs, body, rule, call, initial, exec, eval, Frame.bind, guard,
      candidates, iterValues, env, scalar, size, Option.bind_assoc, Function.comp_def, Option.map_bind]
  exact run.trans (walk_correct xs f 1 rfl rfl rfl)

end UnitJitSource.Selection
