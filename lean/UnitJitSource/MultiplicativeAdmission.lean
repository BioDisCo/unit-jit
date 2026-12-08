import PythonFragment
import Init.Data.Rat.Lemmas

/-! The two unit backends use opposite conventions for classifying a unit.
The reflected Python guard must require the appropriate boolean singleton. -/
namespace UnitJitSource.MultiplicativeAdmission
open PythonFragment

inductive Backend where
  | pint | pintrs
  deriving DecidableEq

/-- All classifier outcomes distinguish Python booleans from other objects. -/
inductive Reply where
  | boolean (value : Bool) | other | raises | interrupts

/-- On the pintrs path, any one of these lookups can raise before the classifier
returns. If several would fail, only the first is observable. -/
inductive Missing where
  | none | registry | classifier | units | unitExpression
  deriving DecidableEq

inductive Object where
  | quantity | builtinsModule | stringConversion | pintModule | pintClass | instanceCheck
  | registry | classifier | units | unitExpression
  | boolean (value : Bool) | other
  deriving DecidableEq

private def lookup (missing site : Missing) (result : Object) : Protected.Result Object :=
  if missing = site then .error .exception else .ok result

private def answer : Reply → Protected.Result Object
  | .boolean b => .ok (.boolean b)
  | .other => .ok .other
  | .raises => .error .exception
  | .interrupts => .error .baseException

/-- Interpret the external API for the given quantity and its own registry and unit.
An unrecognized operation has no interpretation and cannot establish a theorem. -/
private def operations (backend : Backend) (reply : Reply) (missing : Missing) :
    Protected.Operations Object where
  name
    | "builtins" => .ok .builtinsModule
    | "pint" => .ok .pintModule
    | "isinstance" => .ok .instanceCheck
    | _ => .error .unsupported
  attr
    | .pintModule, "Quantity" => .ok .pintClass
    | .quantity, "_is_multiplicative" =>
      if backend = .pint then answer reply else .error .unsupported
    | .quantity, "_REGISTRY" => lookup missing .registry .registry
    | .registry, "_is_non_multiplicative" => lookup missing .classifier .classifier
    | .quantity, "units" => lookup missing .units .units
    | .builtinsModule, "str" => .ok .stringConversion
    | _, _ => .error .unsupported
  apply
    | .instanceCheck, [.quantity, .pintClass] => .ok (.boolean (backend == .pint))
    | .stringConversion, [.units] => lookup missing .unitExpression .unitExpression
    | .classifier, [.unitExpression] =>
      if backend = .pintrs then answer reply else .error .unsupported
    | _, _ => .error .unsupported
  boolean b := .ok (.boolean b)
  truth | .boolean b => .ok b | _ => .error .unsupported
  identical x y := .ok (x == y)
  integer _ := .error .unsupported
  multiply _ _ := .error .unsupported
  divide _ _ := .error .unsupported

private def guardFn :=
  pythonProtectedFromFile% "../../src/unit_jit/_admission.py" "is_multiplicative_quantity"

def run (backend : Backend) (reply : Reply) (missing : Missing) :=
  Protected.call (operations backend reply missing) guardFn [.quantity]

/-- Admission requires an affirmative backend classification for this quantity.
Missing information and ordinary exceptions cause fallback. A reached interrupt propagates. -/
theorem guard_correct (backend : Backend) (reply : Reply) (missing : Missing) :
    run backend reply missing =
      match backend, missing, reply with
      | .pint, _, .boolean true | .pintrs, .none, .boolean false => .ok (.boolean true)
      | .pint, _, .interrupts | .pintrs, .none, .interrupts => .error .baseException
      | _, _, _ => .ok (.boolean false) := by
  cases backend <;> cases missing <;> cases reply <;> first | rfl | (rename_i b; cases b <;> rfl)

/-- If a backend's affirmative classifier means that conversion acts by one scale
at every magnitude, every quantity admitted by the extracted guard has that property.
The scalar type can be any exact multiplicative domain. -/
theorem admitted_conversion {α : Type} [Mul α] (convert : α → α) (backend : Backend)
    (reply : Reply) (missing : Missing)
    (sound : reply = .boolean (backend == .pint) → ∃ s, ∀ x, convert x = s * x)
    (admitted : run backend reply missing = .ok (.boolean true)) :
    ∃ s, ∀ x, convert x = s * x := by
  apply sound
  rw [guard_correct] at admitted
  cases reply with
  | boolean b => cases b <;> cases backend <;> cases missing <;> first | rfl | cases admitted
  | _ => cases backend <;> cases missing <;> cases admitted

/-- In particular, an admitted exact rational affine conversion has zero offset. -/
theorem admitted_affine_zero_offset (scale offset : Rat) (backend : Backend)
    (reply : Reply) (missing : Missing)
    (sound : reply = .boolean (backend == .pint) →
      ∃ s : Rat, ∀ x : Rat, scale * x + offset = s * x)
    (admitted : run backend reply missing = .ok (.boolean true)) : offset = 0 := by
  obtain ⟨_, h⟩ :=
    admitted_conversion (fun x => scale * x + offset) backend reply missing sound admitted
  simpa [Rat.zero_add] using h 0

end UnitJitSource.MultiplicativeAdmission
