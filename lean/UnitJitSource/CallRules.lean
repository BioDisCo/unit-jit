import PythonFragment

/-! Source proofs for unit inference on lists of abstract call arguments. -/
namespace UnitJitSource.CallRules
open PythonFragment

private def preserveFn : Function := pythonFromFile% "../../src/unit_jit/_calls.py" "_p"
private def productFn : Function := pythonFromFile% "../../src/unit_jit/_calls.py" "_mul2"

abbrev V := Value String

private def globals (plain : V) : Globals String where
  constants name := if name = "PLAIN" then some plain else none

def preserve (plain : V) (args : List V) :=
  (call preserveFn [.list args] (globals plain)).map Prod.fst

/-- For every list, the unit-preserving rule returns its first entry, defaulting to PLAIN. -/
theorem preserve_correct (plain : V) (args : List V) :
    preserve plain args = some (args.headD plain) := by
  cases args <;> rfl

/-- Link the fallback to the extracted body of _p. The caller supplies the
behavior of _unit_mul, including any failure. -/
private def productGlobals (plain : V) (mul : V → V → Option V) : Globals String :=
  { globals plain with functionCall := fun name args => match name, args with
    | "_p", [.list xs] => preserve plain xs
    | "_unit_mul", [a, b] => mul a b
    | _, _ => none }

def product (plain : V) (mul : V → V → Option V) (args : List V) :=
  (call productFn [.list args] (productGlobals plain mul)).map Prod.fst

/-- The rule used for dot and matrix products passes exactly the first two
units in argument order. With fewer operands it returns the sole unit or PLAIN. -/
theorem product_correct (plain : V) (mul : V → V → Option V) (args : List V) :
    product plain mul args = match args with
      | [] => some plain
      | [a] => some a
      | a :: b :: _ => mul a b := by
  cases args with
  | nil => rfl
  | cons a rest =>
    cases rest with
    | nil => rfl
    | cons b tail =>
      have enough : (1 : Rat) < ((tail.length : Int) : Rat) + 1 + 1 := by
        exact_mod_cast (show (1 : Int) < (tail.length : Int) + 1 + 1 by omega)
      cases result : mul a b <;>
        simp [product, productFn, call, initial, exec, eval, scalar, Frame.bind,
          productGlobals, globals, guard, listIndex, enough, result]

end UnitJitSource.CallRules
