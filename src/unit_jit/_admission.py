"""Shared representation and callable assumptions for fast-path admission."""

import builtins
import functools
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from operator import contains
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import numpy as np
import pint


# functools.wraps copies a function's attributes, including __wrapped__.
# Only wrappers created by this decorator can dispatch to our verified fast body.
@dataclass(frozen=True)
class JitFunction:
    original: Callable
    use_numba: bool


jit_wrappers: WeakKeyDictionary[Callable, JitFunction] = WeakKeyDictionary()


def original_function(function):
    if inspect.isfunction(function) and function in jit_wrappers:
        return jit_wrappers[function].original
    return function


_NATIVE_NUMBERS = frozenset((bool, int, float, complex)) | frozenset(
    cls for cls in np.sctypeDict.values() if issubclass(cls, (np.number, np.bool_))
)


def is_multiplicative_quantity(quantity) -> bool:
    """Ask the quantity's backend whether its units allow multiplicative arithmetic."""
    try:
        if isinstance(quantity, pint.Quantity):
            return quantity._is_multiplicative is True
        # pintrs Unit.__str__ uses canonical names. Display symbols can be reassigned.
        return quantity._REGISTRY._is_non_multiplicative(builtins.str(quantity.units)) is False
    except Exception:
        # A missing or failed classifier leaves the operation to the original backend.
        return False


def _unit_components(quantity):
    """Canonical (name, exponent) pairs, independent of aliases and display format."""
    if isinstance(quantity, pint.Quantity):
        return quantity.unit_items()
    return quantity.units._units_dict()


def can_strip_quantity(quantity) -> bool:
    """A multiplicative unit can still carry a temperature-difference marker."""
    try:
        return is_multiplicative_quantity(quantity) and not any(
            map(_is_delta_component, _unit_components(quantity))
        )
    except Exception:
        return False


def _is_delta_component(component):
    return contains(component[0], "delta_")


def base_unit(quantity):
    """Resolve the unit without converting or copying an array of magnitudes."""
    unit = quantity.units
    if not isinstance(quantity, pint.Quantity):
        unit = str(unit)
    return quantity._REGISTRY.get_base_units(unit)[1]


def native_scalar(value):
    return type(value) in _NATIVE_NUMBERS or type(value) in (str, bytes, type(None))


def immutable_default(value):
    return native_scalar(value) or (
        type(value) is tuple and all(immutable_default(item) for item in value)
    )


def plain_storage(value):
    """Dictionary fields describe reads/writes only under ordinary object access."""
    cls = type(value)
    for name in ("__getattribute__", "__setattr__", "__delattr__"):
        actual = inspect.getattr_static(cls, name, None)
        if actual not in (
            inspect.getattr_static(object, name),
            inspect.getattr_static(SimpleNamespace, name),
        ):
            return False
    if inspect.getattr_static(cls, "__getattr__", None) is not None:
        return False
    return all(
        not inspect.isdatadescriptor(inspect.getattr_static(cls, name, None))
        for name in vars(value)
    )


def callable_state(function):
    # Retain referents, rather than just their ids, to prevent identity reuse.
    if isinstance(function, functools.partial):
        return (function.func, function.args, tuple(sorted(function.keywords.items())))
    return (
        function.__code__,
        function.__defaults__,
        tuple(sorted((function.__kwdefaults__ or {}).items())),
    )


@dataclass(frozen=True)
class CallableBinding:
    function: object
    state: tuple

    @classmethod
    def capture(cls, function):
        return cls(function, callable_state(function))

    def unchanged(self):
        code, defaults, keywords = callable_state(self.function)
        old_code, old_defaults, old_keywords = self.state
        return (
            code is old_code
            and defaults is old_defaults
            and len(keywords) == len(old_keywords)
            and all(
                k == old_k and v is old_v for (k, v), (old_k, old_v) in zip(keywords, old_keywords)
            )
        )
