import PythonFragment

namespace UnitJitSource.QuotientAdmission
open PythonFragment

private def rule := pythonFromFile% "../../src/unit_jit/_values.py" "_floor_or_mod_unit"

/-- Inputs denote the identities of arbitrary abstract operands. PLAIN and
_UNKNOWN are distinct Python enum members, represented by 1 and 0. -/
private def env : Globals String where
  constants
    | "PLAIN" => some (.identity 1)
    | "_UNKNOWN" => some (.identity 0)
    | _ => none

def infer (left right : Nat) :=
  (call rule [.identity left, .identity right] env).map Prod.fst

theorem infer_correct (left right : Nat) :
    infer left right = some (.identity (if left = 1 ∧ right = 1 then 1 else 0)) := by
  by_cases hl : left = 1 <;> by_cases hr : right = 1 <;>
    simp [infer, rule, call, exec, initial, eval, Frame.bind, env, guard, hl, hr]

end UnitJitSource.QuotientAdmission
