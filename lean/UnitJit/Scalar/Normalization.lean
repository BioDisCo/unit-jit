import UnitJit.Scalar.Validation
import Init.Data.Rat.Lemmas

/-! Exact normalization for multiplicative units with positive rational scale factors. -/

namespace UnitJit.Scalar

/-- A quantity with scale `s` has `s` canonical units per stored unit. -/
inductive StorageUnit (δ : Type) where
  | plain
  | quantity (dimension : δ) (scale : {s : Rat // 0 < s})

namespace StorageUnit

def kind : StorageUnit δ → Kind δ
  | .plain => .plain
  | .quantity d _ => .quantity d

def scale : StorageUnit δ → Rat
  | .plain => 1
  | .quantity _ s => s.val

theorem scale_pos (u : StorageUnit δ) : 0 < u.scale := by
  cases u with
  | plain => exact (by decide : (0 : Rat) < 1)
  | quantity _ s => exact s.property

def product [Add δ] : StorageUnit δ → StorageUnit δ → StorageUnit δ
  | .plain, v => v
  | u, .plain => u
  | .quantity d s, .quantity e t =>
    .quantity (d + e) ⟨s.val * t.val, Rat.mul_pos s.property t.property⟩

private theorem scale_product [Add δ] (u v : StorageUnit δ) :
    (u.product v).scale = u.scale * v.scale := by
  cases u <;> cases v <;> simp [product, scale, Rat.one_mul, Rat.mul_one]

private theorem kind_product [DecidableEq δ] [Add δ] (u v : StorageUnit δ) :
    BinOp.mul.resultKind u.kind v.kind = some (u.product v).kind := by
  cases u <;> cases v <;> rfl

end StorageUnit

structure StoredValue (δ : Type) where
  unit : StorageUnit δ
  magnitude : Rat

def StoredValue.normalize (x : StoredValue δ) : Value δ Rat :=
  ⟨x.unit.kind, x.unit.scale * x.magnitude⟩

def rationalArithmetic : Arithmetic Rat where
  literal n := n
  apply
    | .add => (· + ·)
    | .mul => (· * ·)

/-- Addition converts the right operand into the left operand's unit.
Multiplication keeps the product unit and multiplies the stored magnitudes. -/
def BinOp.applyStored [DecidableEq δ] [Add δ] (op : BinOp) (x y : StoredValue δ) :
    Option (StoredValue δ) :=
  match op with
  | .add =>
    if x.unit.kind = y.unit.kind then
      some ⟨x.unit, x.magnitude + (y.unit.scale / x.unit.scale) * y.magnitude⟩
    else none
  | .mul => some ⟨x.unit.product y.unit, x.magnitude * y.magnitude⟩

def Source.evalStored [DecidableEq δ] [Add δ] (ρ : String → StoredValue δ) :
    Source → Option (StoredValue δ)
  | .lit n => some ⟨.plain, n⟩
  | .var x => some (ρ x)
  | .cast e => e.evalStored ρ
  | .bin op l r => do
    let x ← l.evalStored ρ
    let y ← r.evalStored ρ
    op.applyStored x y

/-- Converting to the left unit before adding gives the same canonical magnitude. -/
theorem normalize_add (s t x y : Rat) (hs : 0 < s) :
    s * (x + (t / s) * y) = s * x + t * y := by
  have cancel : s * (t / s) = t := by
    rw [Rat.mul_comm, Rat.div_mul_cancel (Rat.ne_of_gt hs)]
  rw [Rat.mul_add, ← Rat.mul_assoc, cancel]

private theorem normalize_op [DecidableEq δ] [Add δ] (op : BinOp) (x y : StoredValue δ) :
    (op.applyStored x y).map StoredValue.normalize =
      (op.resultKind x.unit.kind y.unit.kind).map
        (fun k => ⟨k, rationalArithmetic.apply op x.normalize.magnitude y.normalize.magnitude⟩) := by
  cases op with
  | add =>
    by_cases h : x.unit.kind = y.unit.kind
    · simp [BinOp.applyStored, BinOp.resultKind, h, StoredValue.normalize, rationalArithmetic,
        normalize_add _ _ _ _ x.unit.scale_pos]
    · simp [BinOp.applyStored, BinOp.resultKind, h]
  | mul =>
    simp [BinOp.applyStored, StorageUnit.kind_product, StoredValue.normalize, rationalArithmetic,
      StorageUnit.scale_product, Rat.mul_assoc]
    rw [← Rat.mul_assoc y.unit.scale x.magnitude, Rat.mul_comm y.unit.scale x.magnitude,
      Rat.mul_assoc]

/-- Normalization commutes with evaluation, including failure of a dimension check. -/
theorem normalize_eval [DecidableEq δ] [Add δ] (ρ : String → StoredValue δ) (s : Source) :
    (s.evalStored ρ).map StoredValue.normalize =
      s.eval rationalArithmetic (fun x => (ρ x).normalize) := by
  induction s with
  | lit => simp [Source.evalStored, Source.eval, StoredValue.normalize, StorageUnit.kind,
      StorageUnit.scale, rationalArithmetic, Rat.one_mul]
  | var => rfl
  | cast _ ih => exact ih
  | bin op l r ihl ihr =>
    simp only [Source.evalStored, Source.eval, ← ihl, ← ihr]
    cases l.evalStored ρ with
    | none => rfl
    | some x =>
      cases r.evalStored ρ with
      | none => rfl
      | some y =>
        change (op.applyStored x y).map StoredValue.normalize = _
        rw [normalize_op]
        cases h : op.resultKind x.unit.kind y.unit.kind <;>
          simp [StoredValue.normalize, h]

/-- A validated target may normalize every input at the boundary, even when operands
of the same dimension are stored in different units. -/
theorem validate_normalized_sound [DecidableEq δ] [Add δ]
    (Γ : String → Kind δ) (ρ : String → StoredValue δ)
    (matchesKinds : ∀ x, (ρ x).unit.kind = Γ x) (s : Source) (t : Target) (k : Kind δ)
    (accepted : validate Γ s t = some k) :
    (s.evalStored ρ).map StoredValue.normalize =
      some ⟨k, t.eval rationalArithmetic (fun x => (ρ x).normalize.magnitude)⟩ := by
  rw [normalize_eval]
  exact validate_sound rationalArithmetic Γ (fun x => (ρ x).normalize) matchesKinds s t k accepted

end UnitJit.Scalar
