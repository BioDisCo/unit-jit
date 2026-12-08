import PythonFragment

/-! Unit equality used by cached argument schemas and joins, and the result unit
of NumPy's inverse trigonometric and inverse hyperbolic functions. -/
namespace UnitJitSource.ResultUnits
open PythonFragment

private abbrev V := Value String
private def eqFn := pythonFromFile% "../../src/unit_jit/_values.py" "QuantityValue.__eq__"
private def angleFn := pythonFromFile% "../../src/unit_jit/_calls.py" "_numpy_angle"

/-- Registry identities and exact backend unit labels can vary independently. -/
private def quantity (registry : Nat) (unit : String) : V :=
  .object "QuantityValue" fun field =>
    if field = "registry" then some (.identity registry)
    else if field = "unit" then some (.string unit) else none

def same (r : Nat) (u : String) (s : Nat) (v : String) :=
  (call eqFn [quantity r u, quantity s v] {}).map Prod.fst

theorem same_iff (r s : Nat) (u v : String) :
    same r u s v = some (.boolean true) ↔ r = s ∧ u = v := by
  by_cases h : r = s <;>
    simp [same, eqFn, call, initial, eval, exec, quantity, Frame.bind, guard, h,
      BoolOp.stops, truthValue]

private def baseFn := pythonFromFile% "../../src/unit_jit/_values.py" "base_representation"

/-- The backend supplies the exact unit of its base conversion. The registry comes
from the actual quantity, since a unit object's registry accessor can return a proxy. -/
def baseKey (r : Nat) (base : String) :=
  let q : V := .object "Quantity" fun field => if field = "_REGISTRY" then some (.identity r) else none
  let env : Globals String := { functionCall := fun f args => match f, args with
    | "base_unit", [.object "Quantity" _] => some (.string base)
    | "QuantityValue", [.string u, .identity s] => some (quantity s u)
    | _, _ => none }
  (call baseFn [q] env).map Prod.fst

/-- Composition of the Python key constructor with the Python equality method
used by tuple comparison in the cache. Equal dimensions alone cannot pass it. -/
theorem base_keys_match_iff (r s : Nat) (u v : String) :
    (do let x ← baseKey r u
        let y ← baseKey s v
        (call eqFn [x, y] {}).map Prod.fst) = some (.boolean true) ↔ r = s ∧ u = v := by
  exact same_iff r s u v

/-- Every observation depending on the exact backend registry and unit is preserved
when two representations compare equal. Observations may themselves be partial. -/
theorem equal_preserves_observation {r s u v} (observe : Nat → String → α)
    (accepted : same r u s v = some (.boolean true)) : observe r u = observe s v := by
  obtain ⟨rfl, rfl⟩ := (same_iff ..).mp accepted
  rfl

private def retagFn := pythonFromFile% "../../src/unit_jit/_values.py" "QuantityValue.with_unit"
private def additionFn := pythonFromFile% "../../src/unit_jit/_values.py" "_plain_addition_unit"

private def registry (radian ratio : String) : V :=
  .object "Registry" fun field =>
    if field = "radian" then some (.string radian)
    else if field = "dimensionless" then some (.string ratio) else none

private def operand (r : V) (unit : String) : V :=
  .object "QuantityValue" fun field =>
    if field = "registry" then some r else if field = "unit" then some (.string unit) else none

private def constructor : Globals String where
  functionCall
    | "QuantityValue", [.string unit, r] => some (operand r unit)
    | _, _ => none

def retag (x : V) (u : String) :=
  (call retagFn [x, .string u] constructor).map Prod.fst

theorem retag_preserves_registry (r : V) (old newUnit : String) :
    retag (operand r old) newUnit = some (operand r newUnit) := by rfl

/-- Dimension validation can reject the operands. On success it returns PLAIN. -/
private def angleEnv (valid : Bool) : Globals String where
  functionCall
    | "_dimensionless_in", [.list _] => if valid then some (.identity 1) else none
    | "QuantityValue.with_unit", [x, .string unit] => retag x unit
    | _, _ => none

def angle (valid : Bool) (operands : List V) :=
  (call angleFn [.list operands] (angleEnv valid)).map Prod.fst

/-- For every registry's radian unit and any remaining arguments, a validated
quantity result carries that exact radian unit. A failed check yields no result. -/
theorem angle_quantity (valid : Bool) (radian ratio input : String) (rest : List V) :
    let r := registry radian ratio
    angle valid (operand r input :: rest) = if valid then some (operand r radian) else none := by
  cases valid <;> rfl

theorem angle_plain (tag : String) (h : tag ≠ "QuantityValue") (rest : List V) :
    angle true (.object tag (fun _ => none) :: rest) = some (.identity 1) := by
  simp [angle, angleFn, call, initial, exec, eval, Frame.bind, guard, angleEnv, h, BoolOp.stops]

private def additionEnv : Globals String where
  constants | "_UNKNOWN" => some (.identity 0) | "PLAIN" => some (.identity 1) | _ => none

/-- Across every possible plain addend, including zero, a single output unit is
admitted for a quantity only if it is already the registry's dimensionless unit. -/
theorem mixed_addition (radian ratio unit : String) :
    let q := operand (registry radian ratio) unit
    (call additionFn [q] additionEnv).map Prod.fst =
      some (if unit = ratio then q else .identity 0) := by
  by_cases h : unit = ratio <;>
    simp [additionFn, call, initial, exec, eval, Frame.bind, guard, operand, registry, additionEnv, h]

end UnitJitSource.ResultUnits
