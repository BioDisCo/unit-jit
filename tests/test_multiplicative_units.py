"""Stripping must preserve the backend's offset and logarithmic unit rules."""

import numpy as np
import pytest
from _jit_state import expect_execution

from unit_jit import trace_execution, unit_jit
from unit_jit._scope import UnitConversion


@pytest.fixture(params=["pint", "pintrs"])
def registry(request):
    return pytest.importorskip(request.param).UnitRegistry()


def double(q):
    return 2 * q


@pytest.mark.parametrize(("ordinary", "special"), [("K", "degC"), ("W", "dBm")])
@pytest.mark.parametrize("magnitude", [20.0, np.array([3.0, 20.0])], ids=["scalar", "array"])
def test_warm_plan_preserves_backend_arithmetic(registry, ordinary, special, magnitude):
    fast = unit_jit(double, use_numba=False)
    linear = registry.Quantity(magnitude, ordinary)
    nonlinear = registry.Quantity(magnitude, special)
    with expect_execution(fast):
        np.testing.assert_allclose(fast(linear).to(ordinary).magnitude, 2 * magnitude)
    try:
        expected = double(nonlinear)
    except Exception as backend_error:
        with trace_execution() as trace, pytest.raises(type(backend_error)):
            fast(nonlinear)
        assert [call.path for call in trace.calls] == ["fallback"]
    else:
        with expect_execution(fast, "fallback"):
            actual = fast(nonlinear)
        assert actual.units == expected.units
        np.testing.assert_allclose(actual.magnitude, expected.magnitude)
    with expect_execution(fast):
        np.testing.assert_allclose(fast(linear).to(ordinary).magnitude, 2 * magnitude)


@pytest.mark.parametrize("unit", ["degC", "dBm"])
def test_conversion_capture_rejects_nonmultiplicative_units(registry, unit):
    with pytest.raises(ValueError, match="multiplicative unit"):
        UnitConversion.capture(registry.Quantity(1, unit))


@pytest.mark.parametrize("unit", ["cm", "kelvin", "percent", "m/s"])
def test_multiplicative_units_retain_fast_path(registry, unit):
    q = registry.Quantity(3.0, unit)
    fast = unit_jit(double, use_numba=False)
    with expect_execution(fast):
        assert fast(q).to(q.units).magnitude == pytest.approx(6)
    assert UnitConversion.capture(registry.Quantity(1, unit)).scale == pytest.approx(
        registry.Quantity(1, unit).to_base_units().magnitude
    )


def test_pintrs_classifies_the_quantity_when_a_symbol_is_reassigned():
    pintrs = pytest.importorskip("pintrs")
    registry = pintrs.UnitRegistry()
    registry.define("custom_temperature_scale = 2 * kelvin = °C")
    q = registry.Quantity(20, "degree_Celsius")
    fast = unit_jit(double, use_numba=False)
    with pytest.raises(pintrs.OffsetUnitCalculusError):
        double(q)
    with trace_execution() as trace, pytest.raises(pintrs.OffsetUnitCalculusError):
        fast(q)
    assert [call.path for call in trace.calls] == ["fallback"]


def celsius_read(q):
    return (q + q).to(destination.degC).magnitude


destination = None


def test_computed_conversion_preserves_offset(registry, monkeypatch):
    monkeypatch.setitem(celsius_read.__globals__, "destination", registry)
    q = registry.Quantity(150, "K")
    fast = unit_jit(celsius_read, use_numba=False)
    with expect_execution(fast, "fallback"):
        assert fast(q) == pytest.approx(celsius_read(q))


@pytest.mark.parametrize("reply", [None, 0, RuntimeError("unit lookup failed")])
def test_unconfirmed_pintrs_units_fall_back_even_with_a_cached_plan(monkeypatch, reply):
    registry = pytest.importorskip("pintrs").UnitRegistry()
    q = registry.Quantity(3, "cm")
    fast = unit_jit(double, use_numba=False)
    with expect_execution(fast):
        assert fast(q).to("cm").magnitude == pytest.approx(6)

    def classifier(self, unit):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(type(registry), "_is_non_multiplicative", classifier)
    with expect_execution(fast, "fallback"):
        assert fast(q) == double(q)
    with pytest.raises(ValueError, match="multiplicative unit"):
        UnitConversion.capture(q)


def difference(a, b):
    return a - b


def test_subtracting_absolute_temperatures_preserves_difference_unit(registry):
    a, b = (registry.Quantity(x, "degC") for x in (20, 10))
    fast = unit_jit(difference, use_numba=False)
    with expect_execution(fast, "fallback"):
        actual = fast(a, b)
    expected = difference(a, b)
    assert actual.units == expected.units == registry.Unit("delta_degC")
    assert actual.magnitude == expected.magnitude == 10
