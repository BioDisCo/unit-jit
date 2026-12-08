"""Scalar unit inference follows backend unit algebra in both operand orders."""

import pytest

from unit_jit._values import _UNKNOWN, PLAIN, QuantityValue, _unit_div, _unit_mul


@pytest.mark.parametrize("backend", ["pint", "pintrs"])
def test_product_quotient_and_reciprocal(backend):
    registry = pytest.importorskip(backend).UnitRegistry()
    length, time = registry.centimeter, registry.second
    x, y = QuantityValue(length, registry), QuantityValue(time, registry)
    assert _unit_mul(x, y).unit == length * time
    assert _unit_div(x, y).unit == length / time
    assert _unit_div(y, x).unit == time / length
    assert _unit_div(x, PLAIN) is x
    assert _unit_div(PLAIN, x).unit == (1 / registry.meter).units
    for op in (_unit_mul, _unit_div):
        assert op(_UNKNOWN, x) is _UNKNOWN
        assert op(x, _UNKNOWN) is _UNKNOWN


def test_backend_exception_falls_back():
    class Reject:
        def __mul__(self, other):
            raise ValueError

        def __truediv__(self, other):
            raise ValueError

    value = QuantityValue(Reject(), None)
    assert _unit_mul(value, value) is _UNKNOWN
    assert _unit_div(value, value) is _UNKNOWN
    assert _unit_div(PLAIN, value) is _UNKNOWN
