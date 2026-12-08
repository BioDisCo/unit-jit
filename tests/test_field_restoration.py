"""Quantity fields borrowed by a read-only call retain their original Python objects."""

from types import SimpleNamespace

import numpy as np
import pytest
from _jit_state import expect_execution

import unit_jit as runtime
from unit_jit import trace_execution, unit_jit
from unit_jit._fields import FieldJournal


@pytest.fixture(params=["pint", "pintrs"])
def registry(request):
    return pytest.importorskip(request.param).UnitRegistry()


def read_lengths(box, divisor):
    result = box.lengths * 2
    reciprocal = 1 / divisor
    return result * reciprocal


def test_read_only_graph_preserves_shared_quantity_after_return_and_raise(registry):
    f = unit_jit(read_lengths, use_numba=False)
    q = registry.Quantity(np.array([100.0]), "cm")
    child = SimpleNamespace(other=q)
    box = SimpleNamespace(lengths=q, child=child)
    members = [child, q]
    contents = (members, box)
    child.parent = box
    box.contents = contents

    for divisor in (1, 0, 1):
        if divisor:
            with expect_execution(f):
                result = f(box, divisor)
            np.testing.assert_equal(result.to("cm").magnitude, 2 * q.magnitude)
        else:
            with trace_execution() as trace, pytest.raises(ZeroDivisionError) as error:
                f(box, divisor)
            assert [(call.path, call.exception) for call in trace.calls] == [("fast", error.value)]

        assert box.lengths is child.other is members[1] is q
        assert box.contents is contents and box.contents[0] is members
        assert box.child is members[0] is child and child.parent is contents[1] is box
        assert box.lengths.units == registry.cm
        q.magnitude[0] += 100
        assert box.lengths.magnitude[0] == q.magnitude[0]


def update_then_divide(box, divisor):
    box.lengths = box.lengths * 2
    return 1 / divisor


@pytest.mark.parametrize("divisor", [1, 0])
def test_completed_field_rebinding_keeps_untouched_alias(registry, divisor):
    q = registry.Quantity(np.array([100.0]), "cm")
    box = SimpleNamespace(lengths=q, other=q)
    f = unit_jit(update_then_divide, use_numba=False)
    with trace_execution() as trace:
        if divisor:
            f(box, divisor)
        else:
            with pytest.raises(ZeroDivisionError):
                f(box, divisor)
    assert [call.path for call in trace.calls] == ["fast"]
    assert box.other is q
    np.testing.assert_equal(box.lengths.to("cm").magnitude, [200])
    q.magnitude[0] = 300
    np.testing.assert_equal(box.lengths.to("cm").magnitude, [200])


def test_partial_preparation_restores_original_identities(registry, monkeypatch):
    f = unit_jit(read_lengths, use_numba=False)
    q = registry.Quantity(100.0, "cm")
    later = registry.Quantity(5.0, "s")
    box = SimpleNamespace(lengths=q, alias=q, later=later)
    runtime.prepare(f, box, 1)
    convert = runtime._base_quantity

    def fail(value):
        if value is later:
            raise RuntimeError("interrupted conversion")
        return convert(value)

    monkeypatch.setattr(runtime, "_base_quantity", fail)
    with trace_execution() as trace, pytest.raises(RuntimeError, match="interrupted conversion"):
        f(box, 1)
    assert not trace.calls
    assert box.lengths is box.alias is q
    assert box.later is later


def test_unwind_includes_entry_whose_store_was_interrupted():
    class Fields(dict):
        def __setitem__(self, key, value):
            if value is interrupted:
                raise KeyboardInterrupt
            super().__setitem__(key, value)

    original, first, second, interrupted = (object() for _ in range(4))
    fields = Fields(x=original)
    journal = FieldJournal()
    try:
        journal.install(fields, "x", first, "unit")
        journal.install(fields, "x", second, "unit")
        with pytest.raises(KeyboardInterrupt):
            journal.install(fields, "x", interrupted, "unit")
    finally:
        journal.restore()
    assert fields["x"] is original


def rebind(box, replacement):
    box.lengths = replacement


def test_rebinding_an_equal_quantity_transfers_its_reference(registry):
    original = registry.Quantity(1, "m")
    replacement = registry.Quantity(1, "m")
    box = SimpleNamespace(lengths=original)
    f = unit_jit(rebind, use_numba=False)
    with expect_execution(f, "fallback"):
        f(box, replacement)
    assert box.lengths is replacement


def multiply_by_one(box):
    box.lengths = box.lengths * 1


def test_cached_writer_handles_reused_integer_identity(registry):
    f = unit_jit(multiply_by_one, use_numba=False)
    for magnitude in (1.0, 1, 1.0):
        q = registry.Quantity(magnitude, "m")
        box = SimpleNamespace(lengths=q)
        reference = SimpleNamespace(lengths=q)
        multiply_by_one(reference)
        with expect_execution(f, "fast" if type(q.magnitude) is float else "fallback"):
            f(box)
        assert box.lengths == reference.lengths
        assert (box.lengths is q) == (reference.lengths is q)
