"""Public behavior across registry, callable and lexical binding changes."""

from functools import wraps
from types import FunctionType
from typing import cast

import pytest
from _jit_state import expect_execution
from pint import Quantity, UnitRegistry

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
