import PythonFragment

/-! Admission of comparison chains before quantity magnitudes are stripped. -/
namespace UnitJitSource.ComparisonAdmission
open PythonFragment

private def rule := pythonFromFile% "../../src/unit_jit/_inferrer.py" "_UnitInferrer._comparison_unit"
private abbrev V := Value String
private def inferrer : V := .object "_UnitInferrer" (fun _ => none)
private def part (expr : Nat) : V := .object "ComparisonTarget" fun field =>
  if field = "comparator" then some (.identity expr) else none
private def node (first : Nat) (rest : List Nat) : V := .object "Comparison" fun field =>
  if field = "left" then some (.identity first) else
  if field = "comparisons" then some (.list (rest.map part)) else none

/-- Expression and schema identities are arbitrary. Schema 1 denotes PLAIN and
0 denotes _UNKNOWN. A missing inference result cannot admit the comparison. -/
private def env (schema : Nat → Option Nat) : Globals String where
  constants
    | "PLAIN" => some (.identity 1)
    | "_UNKNOWN" => some (.identity 0)
    | _ => none
  functionCall
    | "_UnitInferrer._expr", [_, .identity expr] => (schema expr).map Value.identity
    | _, _ => none

def infer (schema : Nat → Option Nat) (first : Nat) (rest : List Nat) :=
  (call rule [inferrer, node first rest] (env schema)).map Prod.fst

private def body := match rule.body with
  | .seq _ (.loop _ _ b) => b
  | _ => Stmt.skip

private def walk (rest : List Nat) (f : Frame String) := do
  let last ← (rest.map part).foldlM (fun st v => exec body (st.bind "part" v)) f
  eval last rule.result

private structure Ready (schema : Nat → Option Nat) (f : Frame String) (ok : Bool) : Prop where
  globals : f.globals = env schema
  owner : f.locals "self" = some inferrer
  plain : f.locals "PLAIN" = some (.identity 1)
  unknown : f.locals "_UNKNOWN" = some (.identity 0)
  flag : f.locals "plain" = some (.boolean ok)

private theorem ready_next {schema f ok} (r : Ready schema f ok) (x : Nat) (b : Bool) :
    Ready schema ((f.bind "part" (part x)).bind "plain" (.boolean b)) b := by
  obtain ⟨g, owner, plain, unknown, _⟩ := r
  constructor <;> simp [Frame.bind, g, owner, plain, unknown]

private theorem walk_accepts (schema : Nat → Option Nat) (xs : List Nat)
    (f : Frame String) (ok : Bool) (r : Ready schema f ok) :
    walk xs f = some (.identity 1) ↔ ok = true ∧ ∀ x ∈ xs, schema x = some 1 := by
  induction xs generalizing f ok with
  | nil => cases ok <;> simp [walk, rule, eval, r.flag, r.plain, r.unknown]
  | cons x xs ih =>
    have cons : walk (x :: xs) f = (exec body (f.bind "part" (part x)) >>= walk xs) := by
      simp [walk, List.foldlM_cons, Option.bind_assoc]
      rfl
    rw [cons]
    cases ok with
    | false =>
      have step : exec body (f.bind "part" (part x)) =
          some ((f.bind "part" (part x)).bind "plain" (.boolean false)) := by
        simp [body, rule, exec, eval, Frame.bind, r.flag]
      simp [step, ih _ _ (ready_next r x false)]
    | true =>
      cases hx : schema x with
      | none =>
        simp [body, rule, exec, eval, Frame.bind, r.globals, r.owner, r.flag, inferrer, part, env, hx]
      | some u =>
        have step : exec body (f.bind "part" (part x)) =
            some ((f.bind "part" (part x)).bind "plain" (.boolean (u == 1))) := by
          simp [body, rule, exec, eval, Frame.bind, r.globals, r.owner, r.flag, r.plain,
            inferrer, part, env, hx]
        simp [step, ih _ _ (ready_next r x (u == 1)), hx]

/-- For every finite comparison chain and partial operand classifier, the
extracted Python method admits stripped execution exactly when inference
classifies the left operand and every subsequent comparator as PLAIN. -/
theorem infer_plain_iff (schema : Nat → Option Nat) (first : Nat) (rest : List Nat) :
    infer schema first rest = some (.identity 1) ↔
      ∀ x ∈ first :: rest, schema x = some 1 := by
  let f := initial rule [inferrer, node first rest] (env schema)
  cases h : schema first with
  | none =>
    simp [infer, rule, call, initial, exec, eval, guard, Frame.bind, node, inferrer, env, h]
  | some u =>
    let start := f.bind "plain" (.boolean (u == 1))
    have ready : Ready schema start (u == 1) := by constructor <;> rfl
    have ran : infer schema first rest = walk rest start := by
      simp [infer, walk, start, f, rule, body, call, initial, exec, eval, Frame.bind,
        guard, node, inferrer, env, h, iterValues, Option.bind_assoc, Function.comp_def,
        Option.map_bind]
    rw [ran, walk_accepts schema rest start _ ready]
    simp [h]

end UnitJitSource.ComparisonAdmission
