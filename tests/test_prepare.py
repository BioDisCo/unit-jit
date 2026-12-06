"""Preparing third-party Python functions requires no changes to their module."""

import importlib
import sys

import pytest
from _jit_state import expect_execution

import unit_jit as jit


@pytest.fixture(params=["pint", "pintrs"])
def external(tmp_path, monkeypatch, request):
    module_name = f"vendor_{request.param}"
    source = f"""from typing import cast
from {request.param} import UnitRegistry
ureg = UnitRegistry()

def velocity(distance, /, *, elapsed):
    return distance / elapsed

class Meter:
    def __init__(self):
        self.count = 0

    def mean_speed(self, distance, *, elapsed):
        self.count += 1
        return velocity(distance, elapsed=elapsed)

def converted(x):
    return x.to(ureg.cm).magnitude

def twice_in_cm(x):
    return cast("Quantity", x + x).to_base_units().to(ureg.cm).magnitude

def scale_sensitive(x):
    return x.magnitude
"""
    pytest.importorskip(request.param)
    (tmp_path / f"{module_name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    return importlib.import_module(module_name)


@pytest.mark.parametrize("eager", [False, True])
def test_imported_function(external, eager):
    original = external.velocity
    d, t = 75 * external.ureg.cm, 3 * external.ureg.s
    with jit.trace_execution() as trace:
        fast = jit.prepare(original, d, elapsed=t) if eager else jit.unit_jit(original)
    assert trace.calls == []
    assert jit.is_jit_active(fast) == eager
    with expect_execution(fast):
        assert fast(d, elapsed=t).to("cm/s").magnitude == 25
    assert external.velocity is original


@pytest.mark.parametrize("eager", [False, True])
def test_external_bound_method(external, eager):
    meter = external.Meter()
    method = meter.mean_speed
    d, t = 20 * external.ureg.cm, 2 * external.ureg.s
    with jit.trace_execution() as trace:
        fast = jit.prepare(method, d, elapsed=t) if eager else jit.unit_jit(method)
    assert trace.calls == []
    assert meter.count == 0
    assert jit.is_jit_active(fast) == eager
    with expect_execution(fast):
        assert fast(d, elapsed=t).to("cm/s").magnitude == 10
    assert meter.count == 1
    assert meter.mean_speed.__func__ is method.__func__


def test_prepared_source_and_fallback(external):
    value = 2 * external.ureg.m
    fast = jit.unit_jit(external.converted)
    with pytest.raises(ValueError, match="prepare"):
        jit.get_rewritten_source(fast)
    assert jit.prepare(fast, value) is fast
    source = jit.get_rewritten_source(fast)
    assert ".to(" not in source
    with expect_execution(fast):
        assert fast(value) == 200
    fallback = jit.prepare(external.scale_sensitive, value)
    assert jit.is_jit_disabled(fallback)
    with expect_execution(fallback, "fallback"):
        assert fallback(value) == 2
    with pytest.raises(ValueError):
        jit.get_rewritten_source(fallback)


def test_preparation_preserves_call_binding_errors(external):
    with pytest.raises(TypeError):
        jit.prepare(external.velocity, distance=1, elapsed=2)


def test_external_wrappers_can_be_prepared_independently(external):
    # Two clients may import the same function and specialize it independently.
    r = external.ureg
    speed = jit.prepare(external.velocity, 3 * r.m, elapsed=2 * r.s)
    flow = jit.prepare(external.velocity, 3 * r.liter, elapsed=2 * r.s)
    with expect_execution(speed):
        assert speed(4 * r.m, elapsed=2 * r.s).to("m/s").magnitude == 2
    with expect_execution(flow):
        assert flow(4 * r.liter, elapsed=2 * r.s).to("liter/s").magnitude == pytest.approx(2)


def test_nested_edits_use_the_verified_source(external, monkeypatch):
    from unit_jit import _inferrer

    calls = []
    original_source = _inferrer._source_tree

    def counted_source(func):
        calls.append(func)
        return original_source(func)

    monkeypatch.setattr(_inferrer, "_source_tree", counted_source)
    value = 3 * external.ureg.m
    fast = jit.prepare(external.twice_in_cm, value)
    source = jit.get_rewritten_source(fast)
    with expect_execution(fast):
        assert fast(value) == external.twice_in_cm(value)
    assert calls == [external.twice_in_cm]
    assert all(name not in source for name in ("cast(", "to_base_units", ".to(", ".magnitude"))


def test_native_callable_retains_its_implementation():
    import math

    assert jit.unit_jit(math.sin) is math.sin
    assert jit.prepare(math.sin, 1.0) is math.sin
    assert not jit.is_jit_active(math.sin)


def test_input_args_on_an_existing_wrapper(external):
    fast = jit.unit_jit(external.converted)
    with jit.trace_execution() as trace:
        assert jit.unit_jit(fast, input_args=(external.ureg.m,)) is fast
    assert trace.calls == []
    assert jit.is_jit_active(fast)
