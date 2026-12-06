"""Public behavior across registry, callable and lexical binding changes."""

from contextlib import nullcontext
from functools import wraps
from types import FunctionType
from typing import cast

import pytest
from _jit_state import expect_execution
from pint import Context, Quantity, UnitRegistry

from unit_jit import get_rewritten_source, is_jit_active, prepare, trace_execution, unit_jit

ureg = UnitRegistry()
second_registry = UnitRegistry()
distance_registry = None
factor = 1


def test_cast_preserves_expression_precedence():
    @unit_jit
    def twice_sum(a, b):
        return 2 * cast("Quantity", a + b)

    a, b = 2 * ureg.m, 3 * ureg.m
    with expect_execution(twice_sum):
        assert twice_sum(a, b) == twice_sum.__wrapped__(a, b)


def test_invalid_cast_keyword_keeps_python_error():
    @unit_jit
    def invalid(x):
        return cast("Quantity", wrong=x)

    with pytest.raises(TypeError):
        invalid(2 * ureg.m)


def test_invalid_conversion_keyword_keeps_pint_error():
    @unit_jit
    def invalid(x):
        return x.to(wrong=ureg.cm).magnitude

    with pytest.raises(Exception) as expected:
        invalid.__wrapped__(2 * ureg.m)
    with pytest.raises(type(expected.value)):
        invalid(2 * ureg.m)


def test_result_uses_referenced_registry():
    @unit_jit
    def length():
        return 2 * second_registry.cm

    with expect_execution(length):
        result = length()
    assert result._REGISTRY is second_registry
    assert result == length.__wrapped__()


def test_tuple_retains_both_registries():
    @unit_jit
    def pair(x):
        return x, 2 * second_registry.cm

    left, right = pair(3 * ureg.cm)
    assert left._REGISTRY is ureg
    assert right._REGISTRY is second_registry


def test_rebinding_registry_after_source_inspection(monkeypatch):
    old, new = UnitRegistry(), UnitRegistry()
    old.define("stride = 2 * meter")
    new.define("stride = 3 * meter")
    monkeypatch.setitem(globals(), "distance_registry", old)

    @unit_jit
    def walk():
        return 4 * distance_registry.stride

    prepare(walk)
    get_rewritten_source(walk)
    monkeypatch.setitem(globals(), "distance_registry", new)
    result = walk()
    assert result.to("meter").magnitude == 12
    assert result._REGISTRY is new


def _stride_count(x):
    return x.to(distance_registry.stride).magnitude


def _stride_speed(x):
    return x.to(distance_registry.stride / distance_registry.second).magnitude


def _two_strides():
    return 2 * distance_registry.stride


@unit_jit
def _stride_helper(x):
    return x.to(distance_registry.stride).magnitude


def _stride_via_helper(x):
    return _stride_helper(x)


@pytest.mark.parametrize("inside", [False, True], ids=["prepare-outside", "prepare-inside"])
@pytest.mark.parametrize("func", [_stride_count, _stride_speed, _two_strides, _stride_via_helper])
def test_cached_conversion_tracks_effective_unit_definition(monkeypatch, inside, func):
    reg = UnitRegistry()
    reg.define("stride = 2 * meter")
    long = Context("long_stride")
    long.redefine("stride = 3 * meter")
    reg.add_context(long)
    monkeypatch.setitem(globals(), "distance_registry", reg)

    if func is _two_strides:
        args = ()
    elif func is _stride_speed:
        args = (6 * reg.meter / reg.second,)
    else:
        args = (6 * reg.meter,)

    def state(active):
        return reg.context("long_stride") if active else nullcontext()

    with state(inside):
        fast = prepare(func, *args)
    for active, path in [(inside, "fast"), (not inside, "fallback"), (inside, "fast")]:
        with state(active):
            scale = 3 if active else 2
            expected = 2 * scale * reg.meter if func is _two_strides else 6 / scale
            with expect_execution(fast, path):
                assert fast(*args) == expected


def test_offset_context_with_same_one_unit_value_uses_pint(monkeypatch):
    reg = UnitRegistry(autoconvert_offset_to_baseunit=True)
    reg.define("stride = 2 * meter")
    offset = Context("shifted_origin")
    offset.redefine("stride = meter; offset: 1")
    monkeypatch.setitem(globals(), "distance_registry", reg)

    x = 6 * reg.meter
    fast = prepare(_stride_count, x)
    with expect_execution(fast):
        assert fast(x) == 3
    with reg.context(offset):
        # One stride still converts to two metres, but the origin has moved.
        assert (1 * reg.stride).to_base_units() == 2 * reg.meter
        with expect_execution(fast, "fallback"):
            assert fast(x) == _stride_count(x) == 5


def test_cached_return_unit_tracks_base_system():
    reg = UnitRegistry()

    def identity(x):
        return x

    x = reg.Quantity(1, "meter")
    fast = prepare(identity, x)
    for system, path in [("mks", "fast"), ("cgs", "fallback"), ("mks", "fast")]:
        reg.default_system = system
        with expect_execution(fast, path):
            assert fast(x) == x


def test_builtin_shadowed_after_first_call(monkeypatch):
    @unit_jit
    def absolute(x):
        return abs(x)

    with expect_execution(absolute):
        assert absolute(-3 * ureg.cm) == 3 * ureg.cm

    monkeypatch.setitem(globals(), "abs", lambda x: x.magnitude)
    with expect_execution(absolute, "fallback"):
        assert absolute(-3 * ureg.cm) == -3


def test_lambda_default_captures_definition_time_units():
    @unit_jit
    def saved(x, t):
        fn = lambda y=x: y  # noqa: E731
        x = t
        return fn()

    result = saved(2 * ureg.m, 3 * ureg.s)
    assert result == 2 * ureg.m


def test_repeated_definition_has_independent_specialization():
    def factory():
        @unit_jit
        def identity(x):
            return x

        return identity

    left, right = factory(), factory()
    with expect_execution(left):
        left(2 * ureg.m)
    assert not is_jit_active(right)
    with expect_execution(right):
        right(3 * ureg.s)
    for operation, argument in ((left, 4 * ureg.m), (right, 5 * ureg.s)):
        with expect_execution(operation):
            assert operation(argument) == argument


def module_constant(x):
    return x * factor


def test_module_reload_uses_each_functions_globals():
    # A module can be removed from sys.modules and imported again while its old
    # decorated functions are still reachable. Both have the same module name.
    def load(factor):
        namespace = {"__name__": "reloadable_unit_module", "factor": factor}
        return unit_jit(FunctionType(module_constant.__code__, namespace))

    old, new = load(2), load(3)
    with expect_execution(new):
        assert new(1 * ureg.m) == 3 * ureg.m
    assert old(1 * ureg.m) == 2 * ureg.m


def test_source_lookup_distinguishes_same_named_functions():
    def first(x):
        return x * 2

    def second(x):
        return x * 3

    first.__qualname__ = second.__qualname__ = "scale"
    first, second = unit_jit(first), unit_jit(second)
    prepare(first, 1)
    prepare(second, 1)
    assert "x * 2" in get_rewritten_source(first)
    assert "x * 3" in get_rewritten_source(second)


def test_precompilation_preserves_instance_state():
    class Counter:
        def __init__(self):
            self.count = 0

        @unit_jit
        def increment(self):
            self.count += 1
            return self.count

    counter = Counter()
    with trace_execution() as trace:
        prepare(counter.increment)
    assert counter.count == 0
    assert trace.calls == []
    assert is_jit_active(counter.increment)
    with expect_execution(counter.increment):
        assert counter.increment() == 1


def decorate_as_magnitude(func):
    @wraps(func)
    def decorated(x):
        return func(x).magnitude

    return decorated


@decorate_as_magnitude
def decorated_helper(x):
    return x * 2


def test_wrapped_metadata_does_not_replace_decorated_body():
    fast = unit_jit(decorated_helper)
    with expect_execution(fast, "fallback"):
        assert fast(3 * ureg.cm) == 6


def test_outer_call_preserves_non_jit_decorator():
    @unit_jit
    def outer(x):
        return decorated_helper(x)

    with expect_execution(outer, "fallback"):
        assert outer(3 * ureg.cm) == 6


def test_multiline_decorator_compiles():
    @unit_jit(
        use_numba=False,
    )
    def double(x):
        return x * 2

    with expect_execution(double):
        assert double(2 * ureg.m) == 4 * ureg.m


def test_decorated_body_receives_its_own_keyword_arguments():
    def original(x):
        return x

    @wraps(original)
    def decorated(x, *, scale=1):
        return original(x) * scale

    wrapped = unit_jit(decorated)
    with expect_execution(wrapped, "fallback"):
        assert wrapped(3 * ureg.cm, scale=2) == 6 * ureg.cm


def test_rewrite_of_renamed_function():
    def double(x):
        return 2 * x

    double.__name__ = "twice"
    wrapped = unit_jit(double)
    with expect_execution(wrapped):
        assert wrapped(3 * ureg.cm) == 6 * ureg.cm


def _centimetres(x):
    """Read the input in centimetres."""
    return x.to(ureg.cm).magnitude


@pytest.mark.parametrize("backend", ["pint", "pintrs"])
@pytest.mark.parametrize("warm_unit", ["m", "cm"])
def test_direct_read_preserves_same_unit_scalar(monkeypatch, backend, warm_unit):
    from math import inf, nextafter

    monkeypatch.setitem(globals(), "ureg", pytest.importorskip(backend).UnitRegistry())
    fast = prepare(_centimetres, ureg.Quantity(1.0, warm_unit))
    for magnitude, unit in [
        (7.0, "cm"),
        (2.0, "m"),
        (nextafter(7.0, inf), "cm"),
        (2**53 + 1, "cm"),
        (-0.0, "cm"),
    ]:
        value = ureg.Quantity(magnitude, unit)
        with expect_execution(fast):
            actual = fast(x=value)
        expected = _centimetres(value)
        assert type(actual) is type(expected)
        assert actual == expected
        if type(actual) is float:
            assert actual.hex() == expected.hex()


def test_direct_read_preserves_large_integer_with_numba_requested():
    value = ureg.Quantity(2**100 + 1, "cm")
    fast = unit_jit(_centimetres, use_numba=True)
    with expect_execution(fast):
        assert fast(value) == _centimetres(value)


def test_conversion_after_assignment_uses_updated_argument():
    def advance(x):
        x += 2 * ureg.m
        return x.to(ureg.cm).magnitude

    value = ureg.Quantity(1, "m")
    fast = prepare(advance, value)
    with expect_execution(fast):
        assert fast(value) == advance(value) == 300


def _speed_with_unused_input(speed, other):
    return speed.to(ureg.km / ureg.hour).magnitude


def test_direct_plan_preserves_backend_outcomes():
    from decimal import Decimal, InvalidOperation

    speed = ureg.Quantity(1.0, "m/s")
    fast = prepare(_speed_with_unused_input, speed, 1 * ureg.cm)
    # Preparing the unused argument in metres would raise InvalidOperation.
    unused = ureg.Quantity(Decimal("sNaN"), "cm")
    with trace_execution() as trace:
        assert fast(speed, unused) == _speed_with_unused_input(speed, unused) == 3.6
    assert [call.path for call in trace.calls] == ["fast"]
    bad_speed = ureg.Quantity(Decimal("sNaN"), "m/s")
    with pytest.raises(InvalidOperation) as expected:
        _speed_with_unused_input(bad_speed, unused)
    with trace_execution() as trace, pytest.raises(type(expected.value)) as actual:
        fast(bad_speed, unused)
    assert trace.calls == []  # Conversion failed before the generated body was entered.
    assert actual.value.args == expected.value.args
