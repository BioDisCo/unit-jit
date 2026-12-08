import UnitJitSource.CallRules
import Init.Data.Rat.Lemmas

/-! Source-linked unit inference. The backend supplies unit and quantity operations.
An absent backend result represents an ordinary Python exception. -/
namespace UnitJitSource.UnitAlgebra
open PythonFragment

inductive Operand (U : Type) where
  | unknown | plain | quantity (unit : U)
  deriving Inhabited

/-- U, Q and R retain the backend's units, quantities and registries, respectively. -/
structure Backend (U Q R : Type) where
  mul : U → U → Option U
  div : U → U → Option U
  registry : U → Option R
  one : R → Option U → Option Q
  quotient : Q → Q → Option Q
  base : Q → Option Q
  units : Q → Option U

def reciprocal (b : Backend U Q R) (u : U) : Option U := do
  let r ← b.registry u
  let a ← b.one r none
  let z ← b.one r (some u)
  let q ← b.quotient a z
  b.units (← b.base q)

def inferred (result : Option U) : Operand U :=
  (result.map Operand.quantity).getD .unknown

def product (b : Backend U Q R) : Operand U → Operand U → Operand U
  | .unknown, _ | _, .unknown => .unknown
  | .plain, v | v, .plain => v
  | .quantity u, .quantity v => inferred (b.mul u v)

def quotient (b : Backend U Q R) : Operand U → Operand U → Operand U
  | .unknown, _ | _, .unknown => .unknown
  | u, .plain => u
  | .plain, .quantity v => inferred (reciprocal b v)
  | .quantity u, .quantity v => inferred (b.div u v)

inductive Object (U Q R : Type) where
  | operand (v : Operand U)
  | unit (u : U)
  | quantity (q : Q)
  | registry (r : R)
  | typeFn | quantityClass | atomClass | wrapper | makeOne (r : R) | toBase (q : Q)
  | integer (i : Int) | boolean (b : Bool)

/-- Missing interpretations and backend exceptions have distinct outcomes. -/
private def external (result : Option α) : Protected.Result α :=
  match result with | some x => .ok x | none => .error .exception

private def operations (b : Backend U Q R) : Protected.Operations (Object U Q R) where
  integer i := .ok (.integer i)
  boolean b := .ok (.boolean b)
  truth | .boolean x => .ok x | _ => .error .unsupported
  identical
    | .quantityClass, .quantityClass => .ok true
    | .atomClass, .quantityClass => .ok false
    | .operand .plain, .operand .plain | .operand .unknown, .operand .unknown => .ok true
    | .operand _, .operand .plain | .operand _, .operand .unknown => .ok false
    | _, _ => .error .unsupported
  name
    | "PLAIN" => .ok (.operand .plain)
    | "_UNKNOWN" => .ok (.operand .unknown)
    | "type" => .ok .typeFn
    | "QuantityValue" => .ok .quantityClass
    | _ => .error .unsupported
  attr
    | .operand (.quantity u), "unit" => .ok (.unit u)
    | .operand (.quantity _), "with_unit" => .ok .wrapper
    | .operand (.quantity u), "registry" => Object.registry <$> external (b.registry u)
    | .registry r, "Quantity" => .ok (.makeOne r)
    | .quantity q, "to_base_units" => .ok (.toBase q)
    | .quantity q, "units" => Object.unit <$> external (b.units q)
    | _, _ => .error .unsupported
  apply
    | .typeFn, [.operand (.quantity _)] => .ok .quantityClass
    | .typeFn, [.operand _] => .ok .atomClass
    | .wrapper, [.unit u] => .ok (.operand (.quantity u))
    | .makeOne r, [.integer 1] => Object.quantity <$> external (b.one r none)
    | .makeOne r, [.integer 1, .unit u] => Object.quantity <$> external (b.one r (some u))
    | .toBase q, [] => Object.quantity <$> external (b.base q)
    | _, _ => .error .unsupported
  multiply
    | .unit u, .unit v => Object.unit <$> external (b.mul u v)
    | _, _ => .error .unsupported
  divide
    | .unit u, .unit v => Object.unit <$> external (b.div u v)
    | .quantity a, .quantity z => Object.quantity <$> external (b.quotient a z)
    | _, _ => .error .unsupported

private def mulFn := pythonProtectedFromFile% "../../src/unit_jit/_values.py" "_unit_mul"
private def divFn := pythonProtectedFromFile% "../../src/unit_jit/_values.py" "_unit_div"

def runMul (b : Backend U Q R) (x y : Operand U) :=
  Protected.call (operations b) mulFn [.operand x, .operand y]

def runDiv (b : Backend U Q R) (x y : Operand U) :=
  Protected.call (operations b) divFn [.operand x, .operand y]

theorem mul_correct (b : Backend U Q R) (x y : Operand U) :
    runMul b x y = .ok (.operand (product b x y)) := by
  cases x <;> cases y <;> try rfl
  case quantity.quantity u v =>
    cases h : b.mul u v <;>
      simp [runMul, mulFn, Protected.call, Protected.run, Protected.eval, Protected.arguments, Protected.bind, operations,
        external, product, inferred, h, bind, pure, Functor.map, Except.map, Except.pure, Except.bind]

theorem div_correct (b : Backend U Q R) (x y : Operand U) :
    runDiv b x y = .ok (.operand (quotient b x y)) := by
  cases x <;> cases y <;> try rfl
  case quantity.quantity u v =>
    cases h : b.div u v <;>
      simp [runDiv, divFn, Protected.call, Protected.run, Protected.eval, Protected.arguments, Protected.bind, operations,
        external, quotient, inferred, h, bind, pure, Functor.map, Except.map, Except.pure, Except.bind]
  case plain.quantity u =>
    simp [runDiv, divFn, Protected.call, Protected.run, Protected.eval, Protected.arguments, Protected.bind, operations,
      external, quotient, inferred, reciprocal, bind, pure, Functor.map, Except.map, Except.pure, Except.bind]
    -- At each backend call an exception returns unknown; otherwise execution continues.
    cases hr : b.registry u <;> simp_all [Protected.bind]
    rename_i r
    cases ha : b.one r none <;> simp_all [Protected.bind]
    rename_i a
    cases hz : b.one r (some u) <;> simp_all [Protected.bind]
    rename_i z
    cases hq : b.quotient a z <;> simp_all [Protected.bind]
    rename_i q
    cases hc : b.base q <;> simp_all [Protected.bind]
    rename_i c
    cases hw : b.units c <;> simp_all [Protected.bind]

/-- The exponent of each base dimension. -/
abbrev Dimension := String → Rat

def dimension (unitDim : U → Dimension) : Operand U → Option Dimension
  | .unknown => none
  | .plain => some (fun _ => 0)
  | .quantity u => some (unitDim u)

/-- Only successful backend operations must satisfy these dimension laws. -/
structure DimensionLaws (b : Backend U Q R) (du : U → Dimension) (dq : Q → Dimension) : Prop where
  mul : ∀ u v w, b.mul u v = some w → ∀ k, du w k = du u k + du v k
  div : ∀ u v w, b.div u v = some w → ∀ k, du w k = du u k - du v k
  one : ∀ r u q, b.one r u = some q → ∀ k, dq q k = (u.map (fun v => du v k)).getD 0
  quotient : ∀ a z q, b.quotient a z = some q → ∀ k, dq q k = dq a k - dq z k
  base : ∀ q z, b.base q = some z → dq z = dq q
  units : ∀ q u, b.units q = some u → du u = dq q

private theorem reciprocal_dimension {b : Backend U Q R} {du dq} (laws : DimensionLaws b du dq)
    (h : reciprocal b u = some w) (k : String) : du w k = -du u k := by
  obtain ⟨r, _, a, ha, z, hz, q, hq, c, hc, hw⟩ := (by
    simpa only [reciprocal, Option.bind_eq_bind, Option.bind_eq_some_iff] using h)
  rw [laws.units _ _ hw, laws.base _ _ hc, laws.quotient _ _ _ hq,
      laws.one _ _ _ ha, laws.one _ _ _ hz]
  simp [Rat.sub_eq_add_neg, Rat.zero_add]

/-- On any known result of the actual Python call, each dimension exponent is
the sum of the input exponents. Backend exceptions return unknown by mul_correct. -/
theorem mul_dimension {b : Backend U Q R} {du dq} (laws : DimensionLaws b du dq)
    {x y z : Operand U} (ran : runMul b x y = .ok (.operand z))
    (hx : dimension du x = some a) (hy : dimension du y = some c)
    (hz : dimension du z = some d) (k : String) : d k = a k + c k := by
  rw [mul_correct] at ran
  cases ran
  cases x <;> cases y <;> simp [dimension] at hx hy <;> subst a <;> subst c
  all_goals try (simp [product, dimension] at hz; subst d; simp [Rat.zero_add, Rat.add_zero] <;> rfl)
  case quantity.quantity u v =>
    cases h : b.mul u v with
    | none => simp [product, inferred, h, dimension] at hz
    | some w =>
      simp [product, inferred, h, dimension] at hz
      simpa [← hz] using laws.mul u v w h k

/-- The operands stay in source order. A plain numerator contributes zero,
so dividing it by a quantity negates every exponent of the denominator. -/
theorem div_dimension {b : Backend U Q R} {du dq} (laws : DimensionLaws b du dq)
    {x y z : Operand U} (ran : runDiv b x y = .ok (.operand z))
    (hx : dimension du x = some a) (hy : dimension du y = some c)
    (hz : dimension du z = some d) (k : String) : d k = a k - c k := by
  rw [div_correct] at ran
  cases ran
  cases x <;> cases y <;> simp [dimension] at hx hy <;> subst a <;> subst c
  all_goals try (simp [quotient, dimension] at hz; subst d; simp [Rat.sub_eq_add_neg, Rat.add_zero] <;> rfl)
  case plain.quantity v =>
    cases h : reciprocal b v with
    | none => simp [quotient, inferred, h, dimension] at hz
    | some w =>
      simp [quotient, inferred, h, dimension] at hz
      simpa [← hz, Rat.sub_eq_add_neg, Rat.zero_add] using reciprocal_dimension laws h k
  case quantity.quantity u v =>
    cases h : b.div u v with
    | none => simp [quotient, inferred, h, dimension] at hz
    | some w =>
      simp [quotient, inferred, h, dimension] at hz
      simpa [← hz] using laws.div u v w h k

abbrev CallValue := Value String

def encodeOperand : Operand CallValue → CallValue
  | .unknown => .identity 0
  | .plain => .identity 1
  | .quantity u => .object "QuantityValue" (fun field => if field = "unit" then some u else none)

private def decode : CallValue → Option (Operand CallValue)
  | .identity 0 => some .unknown
  | .identity 1 => some .plain
  | .object "QuantityValue" field => Operand.quantity <$> field "unit"
  | _ => none

private theorem decode_encode (x : Operand CallValue) : decode (encodeOperand x) = some x := by cases x <;> rfl

/-- The callee invoked by the extracted _mul2 itself runs the extracted _unit_mul. -/
def callMul (b : Backend CallValue Q R) (a c : CallValue) : Option CallValue := do
  let .ok (.operand z) := runMul b (← decode a) (← decode c) | none
  return encodeOperand z

theorem mul2_correct (b : Backend CallValue Q R) (args : List (Operand CallValue)) :
    CallRules.product (encodeOperand .plain) (callMul b) (args.map encodeOperand) =
      some (encodeOperand (match args with
        | [] => .plain
        | [x] => x
        | x :: y :: _ => product b x y)) := by
  rw [CallRules.product_correct]
  cases args with
  | nil => rfl
  | cons x tail =>
    cases tail with
    | nil => rfl
    | cons y rest => simp [callMul, decode_encode, mul_correct]

end UnitJitSource.UnitAlgebra
