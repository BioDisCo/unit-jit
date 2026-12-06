"""Tests for get_rewritten_source."""

import numpy as np
from pint import Quantity, UnitRegistry

from unit_jit import get_rewritten_source, prepare, unit_jit

ureg = UnitRegistry()


@unit_jit
def _decay(t: Quantity) -> Quantity:
    mrna = 10.0 * ureg.nmol / ureg.L  # 10 nM initial concentration
    dt = 1.0 * ureg.s  # 1 s timestep
    delta = np.log(2) / (5.0 * ureg.min)  # half-life 5 min (E. coli mRNA)
    n = int((t / dt).to_base_units().magnitude)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3


@unit_jit
def _identity(x: Quantity) -> Quantity:
    return x


def test_get_rewritten_source_returns_string():
    prepare(_decay, 10 * ureg.s)
    src = get_rewritten_source(_decay)
    assert isinstance(src, str)
    assert len(src) > 0


def test_get_rewritten_source_after_preparation():
    prepare(_identity, 1 * ureg.m)
    src = get_rewritten_source(_identity)
    assert isinstance(src, str)


def test_ureg_units_replaced_by_floats():
    """ureg.s, ureg.mol, ureg.L should all be replaced by SI float literals."""
    prepare(_decay, 10 * ureg.s)
    src = get_rewritten_source(_decay)
    assert "ureg" not in src


def test_magnitude_stripped():
    prepare(_decay, 10 * ureg.s)
    src = get_rewritten_source(_decay)
    assert ".magnitude" not in src


def test_to_base_units_stripped():
    prepare(_decay, 10 * ureg.s)
    src = get_rewritten_source(_decay)
    assert ".to_base_units()" not in src


def test_function_body_still_valid_python():
    """The rewritten source must be parseable Python."""
    import ast

    prepare(_decay, 10 * ureg.s)
    src = get_rewritten_source(_decay)
    ast.parse(src)  # raises SyntaxError if invalid
