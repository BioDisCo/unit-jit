/-! Abstract syntax for scalar expressions before and after unit stripping. -/

namespace UnitJit.Scalar

inductive BinOp where
  | add
  | mul
  deriving DecidableEq, Repr

/-- A `cast` node represents a call to the original `typing.cast` with a literal type string. -/
inductive Source where
  | lit (n : Nat)
  | var (name : String)
  | bin (op : BinOp) (left right : Source)
  | cast (arg : Source)
  deriving Repr

inductive Target where
  | lit (n : Nat)
  | var (name : String)
  | bin (op : BinOp) (left right : Target)
  deriving DecidableEq, Repr

/-- Erase casts and preserve the operator and both ordered children of each binary node. -/
def Source.erase : Source → Target
  | .lit n => .lit n
  | .var x => .var x
  | .bin op l r => .bin op l.erase r.erase
  | .cast e => e.erase

end UnitJit.Scalar
