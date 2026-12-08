import PythonFragment

/-! A field location is a dictionary identity and an interned attribute name.
Its value is a Python object identity: two fields may refer to exactly the same
quantity, array or container, and references may form cycles. -/
namespace UnitJitSource.FieldRestoration
open PythonFragment

private def installFn := pythonFromFile% "../../src/unit_jit/_fields.py" "FieldJournal.install"
private def valueFn := pythonFromFile% "../../src/unit_jit/_fields.py" "_SavedField.restored_value"
private def restoreFn := pythonFromFile% "../../src/unit_jit/_fields.py" "_SavedField.restore"

abbrev V := Value String
abbrev Heap := Nat → Int → Option V

/-- The generated dataclass initializer stores its five arguments in declaration order. -/
private def saved (fields name original prepared unit : V) : V :=
  .object "_SavedField" fun
    | "fields" => some fields | "name" => some name | "original" => some original
    | "prepared" => some prepared | "base_unit" => some unit | _ => none

private def env : Globals String where
  functionCall
    | "_SavedField", [fields, name, old, new, unit] => some (saved fields name old new unit)
    | "_SavedField.restored_value", [entry, current] => (call valueFn [entry, current] {}).map Prod.fst
    | _, _ => none

private def logRecord (entries : List V) : RecordValue String :=
  ⟨"FieldJournal", fun k => if k = "entries" then some (.list entries) else none⟩

def install (h : Heap) (entries : List V) (owner : Nat) (key : Int) (prepared : Nat) (unit : V) :
    Option (Heap × List V) := do
  let f := initial installFn [.recordRef, .intTableRef owner, .integer key, .identity prepared, unit] env
  let f ← exec installFn.body { f with intTables := h, record := some (logRecord entries) }
  let _ ← eval f installFn.result
  let record ← f.record
  let .list log ← record.fields "entries" | none
  return (f.intTables, log)

def restore (h : Heap) (entry : V) : Option Heap := do
  let f := initial restoreFn [entry] env
  let f ← exec restoreFn.body { f with intTables := h }
  let _ ← eval f restoreFn.result
  return f.intTables

private def set (h : Heap) (owner : Nat) (key : Int) (v : V) : Heap :=
  fun a i => if a = owner ∧ i = key then some v else h a i

private theorem install_correct (h : Heap) (log : List V) (a : Nat) (i : Int) (old new : Nat) (u : V)
    (present : h a i = some (.identity old)) :
    install h log a i new u = some (set h a i (.identity new),
      log ++ [saved (.intTableRef a) (.integer i) (.identity old) (.identity new) u]) := by
  simp [install, installFn, initial, exec, eval, Frame.bind, logRecord, RecordValue.set,
    env, present]
  rfl

private theorem restore_one (h : Heap) (a : Nat) (i : Int) (old new : Nat) (u : V)
    (present : h a i = some (.identity old)) :
    restore (set h a i (.identity new))
      (saved (.intTableRef a) (.integer i) (.identity old) (.identity new) u) = some h := by
  simp [restore, restoreFn, valueFn, initial, exec, eval, Frame.bind, env, saved, call, guard,
    BoolOp.stops, set]
  funext b j
  by_cases atField : b = a ∧ j = i
  · obtain ⟨rfl, rfl⟩ := atField
    simp [present]
  · simp [atField]

/-- If preparation stops after appending the entry and before replacing the
field, replaying that final entry also leaves the heap intact. -/
theorem restore_before_replacement (h : Heap) (a : Nat) (i : Int) (old new : Nat) (u : V)
    (present : h a i = some (.identity old)) :
    restore h (saved (.intTableRef a) (.integer i) (.identity old) (.identity new) u) = some h := by
  by_cases same : old = new
  all_goals
    simp [restore, restoreFn, valueFn, initial, exec, eval, Frame.bind, env, saved, call, guard,
      BoolOp.stops, present, same]
    funext b j
    by_cases atField : b = a ∧ j = i
    · obtain ⟨rfl, rfl⟩ := atField
      simp [present] <;> exact same.symm
    · simp [atField]

/-- Every finite prefix of actual successful Python field installations. Only
the fields being borrowed have to exist. Names and object identities can repeat. -/
inductive Prepared (original : Heap) : Heap → List V → Prop where
  | empty : Prepared original original []
  | next {h log after entries} (prior : Prepared original h log)
      (owner : Nat) (key : Int) (old new : Nat) (unit : V)
      (present : h owner key = some (.identity old))
      (installed : install h log owner key new unit = some (after, entries)) :
      Prepared original after entries

/-- If the body leaves the prepared graph untouched, unwinding the actual saved
entries in reverse order restores the entire input heap. The same result applies
to a partially prepared graph and to a read-only body that exits exceptionally. -/
theorem read_only_restores_graph {original prepared : Heap} {entries : List V}
    (journal : Prepared original prepared entries) :
    entries.reverse.foldlM restore prepared = some original := by
  induction journal with
  | empty => rfl
  | next prior a i old new u present installed ih =>
    rw [install_correct _ _ _ _ _ _ _ present] at installed
    cases installed
    simpa [List.reverse_append, List.foldlM_cons, restore_one _ _ _ _ _ _ present] using ih

end UnitJitSource.FieldRestoration
