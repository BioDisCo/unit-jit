"""Lexical binding information shared by inference and source rewriting."""

import operator
from dataclasses import dataclass
from math import isfinite
from typing import Any

import libcst as cst
from libcst.metadata import MetadataWrapper, ScopeProvider
from libcst.metadata.scope_provider import BuiltinScope, GlobalScope

from ._admission import can_strip_quantity


class LexicalBindings:
    def __init__(self, tree: cst.Module, nonlocals: tuple[str, ...] = ()) -> None:
        self.nonlocals = frozenset(nonlocals)
        self.scopes = MetadataWrapper(tree, unsafe_skip_copy=True).resolve(ScopeProvider)

    def external(self, node: cst.BaseExpression) -> bool:
        """Whether a reference resolves outside a local Python scope."""
        while isinstance(node, cst.Attribute):
            node = node.value
        if not isinstance(node, cst.Name):
            return False
        if node.value in self.nonlocals:
            return False
        scope = self.scopes.get(node)
        if scope is None:
            return False
        assignments = scope[node.value]
        return not assignments or all(
            isinstance(assignment.scope, (GlobalScope, BuiltinScope)) for assignment in assignments
        )


@dataclass(frozen=True)
class UnitConversion:
    """The multiplicative conversion used to emit a numeric constant."""

    unit: Any
    base_unit: Any
    scale: Any
    # For registry attributes resolve the name again, including aliases.
    attribute: tuple[Any, str] | None = None

    @classmethod
    def capture(cls, quantity, attribute=None):
        if not can_strip_quantity(quantity):
            raise ValueError(
                "conversion requires a multiplicative unit with interchangeable base representation"
            )
        base = quantity.to_base_units()
        scale = float(base.magnitude)
        if not isfinite(scale) or scale <= 0:
            raise ValueError("conversion requires a finite positive scale")
        return cls(quantity.units, base.units, base.magnitude, attribute)

    def unchanged(self) -> bool:
        try:
            unit = getattr(*self.attribute) if self.attribute is not None else self.unit
            current = self.capture(1 * unit)
            return (
                current.unit == self.unit
                and current.base_unit == self.base_unit
                and current.scale == self.scale
            )
        except Exception:
            # Failed resolution leaves the call, including its exceptions, to the backend.
            return False


_BINARY_UNIT_OPS = {
    cst.Multiply: operator.mul,
    cst.Divide: operator.truediv,
    cst.Power: operator.pow,
}
_UNARY_UNIT_OPS = {cst.Plus: operator.pos, cst.Minus: operator.neg}


def _evaluate_destination(expr, registry_for):
    if isinstance(expr, (cst.Integer, cst.Float)):
        return expr.evaluated_value
    if isinstance(expr, cst.UnaryOperation):
        return _UNARY_UNIT_OPS[type(expr.operator)](
            _evaluate_destination(expr.expression, registry_for)
        )
    if isinstance(expr, cst.BinaryOperation):
        left = _evaluate_destination(expr.left, registry_for)
        right = _evaluate_destination(expr.right, registry_for)
        return _BINARY_UNIT_OPS[type(expr.operator)](left, right)
    if isinstance(expr, cst.Attribute) and isinstance(expr.value, cst.Name):
        return getattr(registry_for(expr.value), expr.attr.value)
    raise ValueError("conversion target is not a literal unit expression")


@dataclass(frozen=True)
class ConversionTarget:
    """Executable destination expression and its lexically resolved registry bindings."""

    expression: cst.BaseExpression
    registries: dict[str, Any]

    def evaluate(self):
        return _evaluate_destination(self.expression, lambda name: self.registries[name.value])


def resolve_conversion(node, registries, bindings):
    """Check a multiplicative target, retaining the expression for a direct backend read."""
    captured = {}

    def registry_for(name):
        if not bindings.external(name):
            raise ValueError("conversion target uses a local binding")
        captured[name.value] = registries[name.value]
        return captured[name.value]

    try:
        target = _evaluate_destination(node, registry_for)
        # Pint uses only the units of a quantity passed to .to(). A direct read
        # must still pass the original expression's full result to the backend.
        unit = getattr(target, "units", target)
        return UnitConversion.capture(1 * unit), ConversionTarget(node, captured)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
