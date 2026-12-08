import UnitJitSource.MultiplicativeAdmission

/-! A difference unit may have a multiplicative conversion and still have different
arithmetic from its base unit. Check each canonical component before stripping. -/
namespace UnitJitSource.DeltaUnits
open PythonFragment
open MultiplicativeAdmission (Backend)

abbrev Component := String × Rat
private def markerFn := pythonFromFile% "../../src/unit_jit/_admission.py" "_is_delta_component"
private def componentsFn := pythonProtectedFromFile% "../../src/unit_jit/_admission.py" "_unit_components"
private def guardFn := pythonProtectedFromFile% "../../src/unit_jit/_admission.py" "can_strip_quantity"

private def stringOps : Globals String where
  fromText := some
  functionCall
    | "operator.contains", [.string name, .string sub] => some (.boolean (name.contains sub))
    | _, _ => none

private def marker (c : Component) : Option Bool := do
  let (Value.boolean b, _) ← call markerFn [.pair (.string c.1) (.finiteFloat c.2)] stringOps
    | none
  return b

private theorem marker_correct (c : Component) : marker c = some (c.1.contains "delta_") := by
  rfl

/-- Python any consumes the mapped predicate lazily, stopping at its first true value. -/
private def anyMarked : List Component → Option Bool
  | [] => some false
  | c :: cs => do if ← marker c then return true else anyMarked cs

private theorem anyMarked_correct (cs : List Component) :
    anyMarked cs = some (cs.any fun c => c.1.contains "delta_") := by
  induction cs with
  | nil => rfl
  | cons c cs ih => simp [anyMarked, marker_correct, ih]; split <;> simp_all

private inductive Obj where
  | quantity | unit | pintModule | pintClass | checkClass
  | multiplicative | components | items | marker | mapFn | anyFn
  | sequence (cs : List Component) | mapped (cs : List Component) | boolean (b : Bool)

/-- The backend supplies canonical component names and exponents, or raises an
ordinary exception. Only the API belonging to the selected backend is available. -/
private def ops (backend : Backend) (cs : Option (List Component)) (linear : Bool) :
    Protected.Operations Obj where
  name
    | "pint" => .ok .pintModule
    | "isinstance" => .ok .checkClass
    | "is_multiplicative_quantity" => .ok .multiplicative
    | "_unit_components" => .ok .components
    | "_is_delta_component" => .ok .marker
    | "map" => .ok .mapFn
    | "any" => .ok .anyFn
    | _ => .error .unsupported
  attr
    | .pintModule, "Quantity" => .ok .pintClass
    | .quantity, "unit_items" => if backend = .pint then .ok .items else .error .unsupported
    | .quantity, "units" => .ok .unit
    | .unit, "_units_dict" => if backend = .pintrs then .ok .items else .error .unsupported
    | _, _ => .error .unsupported
  apply
    | .checkClass, [.quantity, .pintClass] => .ok (.boolean (backend == .pint))
    | .multiplicative, [.quantity] => .ok (.boolean linear)
    | .items, [] => cs.elim (.error .exception) (fun xs => .ok (.sequence xs))
    | .mapFn, [.marker, .sequence xs] => .ok (.mapped xs)
    | .anyFn, [.mapped xs] => (anyMarked xs).elim (.error .unsupported) (fun b => .ok (.boolean b))
    | _, _ => .error .unsupported
  boolean b := .ok (.boolean b)
  truth | .boolean b => .ok b | _ => .error .unsupported
  identical _ _ := .error .unsupported
  integer _ := .error .unsupported
  multiply _ _ := .error .unsupported
  divide _ _ := .error .unsupported

def admitted (backend : Backend) (cs : Option (List Component)) (linear : Bool) :=
  let base := ops backend cs linear
  let linked := { base with apply := fun f args => match f, args with
    | .components, [.quantity] => Protected.call base componentsFn [.quantity]
    | _, _ => base.apply f args }
  Protected.call linked guardFn [.quantity]

/-- For either backend and any finite unit expression, admission requires a
multiplicative classifier answer and successful enumeration, with no delta
marker anywhere. This includes aliases resolved by the backend, products,
quotients and exponents of either sign. -/
theorem admitted_iff (backend : Backend) (cs : Option (List Component)) (linear : Bool) :
    admitted backend cs linear = .ok (.boolean true) ↔
      linear = true ∧ ∃ xs, cs = some xs ∧ ∀ c ∈ xs, c.1.contains "delta_" = false := by
  have different : (Backend.pintrs == Backend.pint) = false := rfl
  cases linear <;> cases backend <;> cases cs
  all_goals simp [admitted, guardFn, componentsFn, Protected.call, Protected.run, Protected.eval,
    Protected.arguments, Protected.bind, ops, anyMarked_correct, BoolOp.stops,
    bind, pure, Except.pure, Except.bind, List.any_eq_false, different]

end UnitJitSource.DeltaUnits
