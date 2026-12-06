import UnitJit.Scalar.DirectRead

/-! Validation of the receiver, destination, registry dependencies, and body of a direct read. -/

namespace UnitJit.Scalar.DirectPlan

structure UnitRef where
  registry : String
  symbol : String
  deriving DecidableEq, Repr

inductive Literal where
  | integer (n : Nat)
  | binary64 (bits : UInt64)
  deriving DecidableEq, Repr

inductive Sign where | plus | minus deriving DecidableEq, Repr
inductive Op where | mul | div | pow deriving DecidableEq, Repr

inductive Expr where
  | unit (ref : UnitRef)
  | lit (n : Literal)
  | unary (sign : Sign) (arg : Expr)
  | binary (op : Op) (left right : Expr)
  deriving DecidableEq, Repr

def Expr.refs : Expr → List UnitRef
  | .unit ref => [ref]
  | .lit _ => []
  | .unary _ a => a.refs
  | .binary _ a b => a.refs ++ b.refs

/-- All operations have their call-time backend interpretation. A value may be a number,
unit, or quantity. Errors carry their payload, and binary operands are evaluated left to right. -/
structure Backend (registry value quantity magnitude error : Type) where
  lookup : registry → String → Except error value
  literal : Literal → value
  unary : Sign → value → Except error value
  binary : Op → value → value → Except error value
  convert : quantity → value → Except error magnitude

abbrev Env (α : Type) := String → α

def Expr.eval (b : Backend ι υ ρ α ε) (globals : Env ι) : Expr → Except ε υ
  | .unit ref => b.lookup (globals ref.registry) ref.symbol
  | .lit n => .ok (b.literal n)
  | .unary sign x => do b.unary sign (← x.eval b globals)
  | .binary op x y => do b.binary op (← x.eval b globals) (← y.eval b globals)

structure Read where
  receiver : String
  dest : Expr
  deriving DecidableEq, Repr

structure Plan where
  boundary : Read
  body : Target
  guarded : List UnitRef

def validate (source : Read) (p : Plan) : Bool :=
  p.boundary == source && DirectRead.validateBody source.receiver p.body &&
    source.dest.refs.all (fun ref => p.guarded.contains ref)

/-- Only the registry identities are captured. Unit names are looked up in these registries
at call time, so their contents and even the outcome of an operation may have changed. -/
def guardsPass [DecidableEq ι] (p : Plan) (saved current : Env ι) : Bool :=
  p.guarded.all fun ref => saved ref.registry == current ref.registry

def Read.eval (r : Read) (b : Backend ι υ ρ α ε) (globals : Env ι) (args : Env ρ) :
    Except ε α := do
  b.convert (args r.receiver) (← r.dest.eval b globals)

def Plan.run (p : Plan) (b : Backend ι υ ρ α ε) (saved : Env ι) (args : Env ρ)
    (arith : Arithmetic α) (other : Env α) : Except ε α := do
  let value ← p.boundary.eval b saved args
  return p.body.eval arith (fun x => if x = p.boundary.receiver then value else other x)

private theorem eval_agrees (e : Expr) (b : Backend ι υ ρ α ε) (saved current : Env ι)
    (h : ∀ r ∈ e.refs, saved r.registry = current r.registry) :
    e.eval b saved = e.eval b current := by
  induction e with
  | unit ref => simp [Expr.eval, h ref (by simp [Expr.refs])]
  | lit => rfl
  | unary sign a ih => simp only [Expr.eval, ih h]
  | binary op a c iha ihc =>
    have ha := iha (fun r hr => h r (List.mem_append_left _ hr))
    have hc := ihc (fun r hr => h r (List.mem_append_right _ hr))
    simp only [Expr.eval, ha, hc]

/-- Every checked plan with passing guards has the source outcome, including the exact
error value from lookup, destination arithmetic, or conversion. -/
theorem validate_sound [DecidableEq ι] (s : Read) (p : Plan) (b : Backend ι υ ρ α ε)
    (saved current : Env ι) (args : Env ρ) (arith : Arithmetic α) (other : Env α)
    (checked : validate s p = true) (guards : guardsPass p saved current = true) :
    p.run b saved args arith other = s.eval b current args := by
  obtain ⟨⟨boundary, body⟩, covered⟩ :
      (p.boundary = s ∧ p.body = .var s.receiver) ∧
      ∀ ref ∈ s.dest.refs, ref ∈ p.guarded := by
    simpa [validate, DirectRead.validateBody] using checked
  have same : ∀ ref ∈ p.guarded, saved ref.registry = current ref.registry := by
    simpa [guardsPass] using guards
  have dest := eval_agrees s.dest b saved current (fun ref hr => same ref (covered ref hr))
  simp only [Plan.run, boundary, body, Read.eval, dest]
  cases s.dest.eval b current with
  | error => rfl
  | ok u =>
    change (b.convert (args s.receiver) u).bind _ = b.convert (args s.receiver) u
    cases b.convert (args s.receiver) u <;> simp [Except.bind, Target.eval, Pure.pure, Except.pure]

/-- A call rejected by a guard executes the original read with its current bindings. -/
def dispatch [DecidableEq ι] (s : Read) (p : Plan) (b : Backend ι υ ρ α ε)
    (saved current : Env ι) (args : Env ρ) (arith : Arithmetic α) (other : Env α) : Except ε α :=
  if guardsPass p saved current then p.run b saved args arith other else s.eval b current args

theorem dispatch_correct [DecidableEq ι] (s : Read) (p : Plan) (b : Backend ι υ ρ α ε)
    (saved current : Env ι) (args : Env ρ) (arith : Arithmetic α) (other : Env α)
    (checked : validate s p = true) :
    dispatch s p b saved current args arith other = s.eval b current args := by
  unfold dispatch
  split
  · exact validate_sound s p b saved current args arith other checked ‹_›
  · rfl

end UnitJit.Scalar.DirectPlan
