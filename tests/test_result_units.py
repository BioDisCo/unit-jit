"""Operations following a JIT call can distinguish units of the same dimension."""

import numpy as np
import pytest
from _jit_state import expect_execution

from unit_jit import unit_jit


@pytest.fixture(params=["pint", "pintrs"])
def registry(request):
    return pytest.importorskip(request.param).UnitRegistry()


def double(q):
    return 2 * q


@pytest.mark.parametrize("delta", ["delta_degC", "delta_degF"])
@pytest.mark.parametrize("warm", [False, True])
def test_temperature_difference_remains_addable_to_absolute(registry, delta, warm):
    f = unit_jit(double, use_numba=False)
    kelvin = registry.Quantity(10, "K")
    if warm:
        with expect_execution(f):
            assert f(kelvin).units == kelvin.units
    q = registry.Quantity(10, delta)
    original = double(q)
    result = f(q)
    assert result.units == original.units
    absolute = registry.Quantity(20, "degC")
    assert absolute + result == absolute + original
    if warm:
        with expect_execution(f):
            assert f(kelvin).units == kelvin.units


def angle_product(fraction):
    return 2 * np.arccos(fraction)


def angle_pair(fraction, angle):
    return [fraction, angle]


def choose_angle(fraction, angle, choose):
    if choose:
        return angle
    return fraction


def test_computed_angle_keeps_radians(registry):
    f = unit_jit(angle_product, use_numba=False)
    q = registry.Quantity(50.0, "percent")
    with expect_execution(f):
        result = f(q)
    assert result.units == angle_product(q).units == registry.radian
    assert result.to("degree").magnitude == pytest.approx(120)


def test_ratio_and_angle_remain_distinct_across_cache_and_joins(registry):
    ratio = registry.Quantity(0.5, "dimensionless")
    angle = registry.Quantity(0.5, "radian")
    f = unit_jit(angle_pair, use_numba=False)
    for args in [(ratio, ratio), (ratio, angle), (angle, ratio)]:
        assert [x.units for x in f(*args)] == [x.units for x in args]
    f = unit_jit(choose_angle, use_numba=False)
    for choose in (True, False):
        assert f(ratio, angle, choose).units == choose_angle(ratio, angle, choose).units


def shift(angle, scalar):
    return angle + scalar


def test_angle_plus_plain_preserves_value_dependent_result_unit(registry):
    angle = registry.Quantity(0.5, "radian")
    f = unit_jit(shift, use_numba=False)
    for x in (0, 1):
        with expect_execution(f, "fallback"):
            result = f(angle, x)
        expected = shift(angle, x)
        assert result.units == expected.units
        assert result.magnitude == expected.magnitude


def unit_literal(x):
    return x * literal_registry.delta_degC


literal_registry = None


def test_registry_delta_literal_retains_its_role(registry, monkeypatch):
    monkeypatch.setitem(unit_literal.__globals__, "literal_registry", registry)
    f = unit_jit(unit_literal, use_numba=False)
    with expect_execution(f, "fallback"):
        result = f(10)
    assert result.units == unit_literal(10).units
    assert registry.Quantity(20, "degC") + result == registry.Quantity(30, "degC")


def test_delta_component_in_quotient_survives_dimension_cancellation(registry):
    f = unit_jit(double, use_numba=False)
    with expect_execution(f):
        f(registry.Quantity(np.array([1.0, 2.0]), "percent"))
    units = "K / delta_degF"
    q = registry.Quantity(np.array([1.0, 2.0]), units)
    with expect_execution(f, "fallback"):
        result = f(q)
    assert result.units == double(q).units
    np.testing.assert_equal(result.magnitude, double(q).magnitude)
