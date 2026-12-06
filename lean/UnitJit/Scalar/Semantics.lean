import UnitJit.Scalar.Syntax

/-! Evaluation over canonical base-unit magnitudes. Dimensions may be exponent vectors. -/

namespace UnitJit.Scalar

/-- A plain number and a quantity with dimension zero have different kinds. -/
inductive Kind (δ : Type) where
  | plain
  | quantity (dimension : δ)
  deriving DecidableEq, Repr

/-- The admitted operand kinds. Dimension exponents add under multiplication. -/
def BinOp.resultKind [DecidableEq δ] [Add δ] : BinOp → Kind δ → Kind δ → Option (Kind δ)
  | .add, k, j => if k = j then some k else none
  | .mul, .plain, j => some j
  | .mul, k, .plain => some k
  | .mul, .quantity d, .quantity e => some (.quantity (d + e))

/-- The source and target use the same pure magnitude operations. They need no algebraic laws. -/
structure Arithmetic (α : Type) where
  literal : Nat → α
  apply : BinOp → α → α → α

structure Value (δ α : Type) where
  kind : Kind δ
  magnitude : α
  deriving DecidableEq, Repr

/-- Infer a result kind from the declared kinds of the variables. -/
def Source.infer [DecidableEq δ] [Add δ] (Γ : String → Kind δ) : Source → Option (Kind δ)
  | .lit _ => some .plain
  | .var x => some (Γ x)
  | .cast e => e.infer Γ
  | .bin op l r => do
    let k ← l.infer Γ
    let j ← r.infer Γ
    op.resultKind k j

/-- Evaluate with the actual kinds carried by the inputs. A failed kind check gives `none`. -/
def Source.eval [DecidableEq δ] [Add δ] (a : Arithmetic α) (ρ : String → Value δ α) :
    Source → Option (Value δ α)
  | .lit n => some ⟨.plain, a.literal n⟩
  | .var x => some (ρ x)
  | .cast e => e.eval a ρ
  | .bin op l r => do
    let x ← l.eval a ρ
    let y ← r.eval a ρ
    let k ← op.resultKind x.kind y.kind
    return ⟨k, a.apply op x.magnitude y.magnitude⟩

/-- Evaluate the stripped tree on magnitudes alone. -/
def Target.eval (a : Arithmetic α) (ρ : String → α) : Target → α
  | .lit n => a.literal n
  | .var x => ρ x
  | .bin op l r => a.apply op (l.eval a ρ) (r.eval a ρ)

end UnitJit.Scalar
