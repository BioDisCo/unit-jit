"""JIT unit-stripping decorator for Pint-annotated Python.

Pint and pintrs quantities are converted to SI magnitudes at the outermost
boundary. Each entry point compiles the expressions and callees verified during
inference for its call arguments.

On the first call, unit inference runs abstract interpretation over the
function's CST, propagating Pint units symbolically through all branches.
Dimensional errors (e.g. adding meters to seconds) are caught at this
point. If inference fails (source unavailable, parse error), the original
function is marked as JIT-disabled and runs as plain Pint on every call.

Rewrites applied inside the fast zone:
  - x.magnitude         -> x
  - x.to_base_units()   -> x
  - cast("Quantity", x) -> x
  - ureg.UNIT           -> SI float (e.g. ureg.s -> 1.0, ureg.cm -> 0.01)
  - arithmetic unchanged (works identically for floats)

Quantity attributes on objects (e.g. self.params.alpha) are handled via
in-place stripping: at the outermost boundary, all Pint Quantity attrs are
replaced with their SI magnitudes directly on the original object.  After
the call the units are restored, re-wrapping the (now updated) float arrays.
This makes stateful simulations work correctly: mutations inside the JIT
loop go to the original object and are visible after the call.
"""

import inspect
import logging
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, overload
from weakref import WeakKeyDictionary

import numpy as np
from pint import UnitRegistry

from unit_jit._admission import CallableBinding, JitFunction, jit_wrappers
from unit_jit._dispatch import DispatchBinding
from unit_jit._execution import (
    ExecutionCall as ExecutionCall,
)
from unit_jit._execution import (
    ExecutionTrace as ExecutionTrace,
)
from unit_jit._execution import (
    QuantitySnapshot as QuantitySnapshot,
)
from unit_jit._execution import (
    _invoke,
)
from unit_jit._execution import (
    trace_execution as trace_execution,
)
from unit_jit._inferrer import (  # noqa: E402
    _QUANTITY_DISPATCH,
    _QUANTITY_TYPES,
    _SENTINEL,
    _UNIT_TYPES,
    _UNKNOWN,  # noqa: F401 (re-exported for tests)
    SequenceValue,
    _Binding,
    _InferenceContext,
    _Unsupported,
    infer_return_units,
)
from unit_jit._schema import argument_schema, check_schema
from unit_jit._scope import ConversionTarget, UnitConversion
from unit_jit._values import PLAIN, AbstractValue, QuantityValue

_log = logging.getLogger(__name__)

_fast_zone = threading.local()

# Sentinel used in the saved list to signal a NamedTuple restore (see _strip_inplace).
_NT_RESTORE: object = object()


def _in_fast_zone() -> bool:
    return getattr(_fast_zone, "active", False)


# Boundary helpers


def _restore_inplace(saved: list[tuple[Any, str, Any, Any]]) -> None:
    """Restore every journaled field, including after preparation fails."""
    errors: list[Exception] = []
    for obj, name, registry, units in reversed(saved):
        try:
            if registry is _NT_RESTORE:
                obj.__dict__[name] = units
            else:
                obj.__dict__[name] = registry.Quantity(obj.__dict__[name], units)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise ExceptionGroup("failed to restore JIT argument fields", errors)


def _base_quantity(arg: Any) -> Any:
    """Shared conversion boundary for direct quantities and object fields."""
    return arg.to_base_units()


def _prepare_arg(
    arg: Any,
    stripped: list[tuple[Any, str, Any, Any]],
    memo: dict[int, Any] | None = None,
) -> Any:
    """Convert one argument graph, journaling changes before recursive preparation."""
    if memo is None:
        memo = {}
    if isinstance(arg, _QUANTITY_TYPES):
        return _base_quantity(arg).magnitude
    if isinstance(arg, (int, float, bool, str, bytes, type(None))) or callable(arg):
        return arg
    if isinstance(arg, (np.ndarray, np.random.Generator)):
        return arg
    if id(arg) in memo:
        return memo[id(arg)]
    if isinstance(arg, list):
        result: list[Any] = []
        memo[id(arg)] = result
        result.extend(_prepare_arg(el, stripped, memo) for el in arg)
        return result
    if isinstance(arg, tuple):
        # A tuple -> object -> same tuple cycle is broken by pre-registering the
        # original tuple. Its object's fields are prepared independently below.
        memo[id(arg)] = arg
        fields = [_prepare_arg(el, stripped, memo) for el in arg]
        result_tuple = type(arg)._make(fields) if hasattr(type(arg), "_fields") else tuple(fields)
        memo[id(arg)] = result_tuple
        return result_tuple
    memo[id(arg)] = arg
    for name, value in list(getattr(arg, "__dict__", {}).items()):
        if isinstance(value, _QUANTITY_TYPES):
            base = _base_quantity(value)
            stripped.append((arg, name, value._REGISTRY, base.units))
            arg.__dict__[name] = base.magnitude
        elif isinstance(value, (tuple, list)):
            stripped.append((arg, name, _NT_RESTORE, value))
            arg.__dict__[name] = _prepare_arg(value, stripped, memo)
        else:
            _prepare_arg(value, stripped, memo)
    return arg


@contextmanager
def _prepared(bound: inspect.BoundArguments):
    """Own the conversion memo and rollback journal for one body invocation."""
    journal: list[tuple[Any, str, Any, Any]] = []
    try:
        memo: dict[int, Any] = {}
        for name, value in bound.arguments.items():
            bound.arguments[name] = _prepare_arg(value, journal, memo)
        yield
    finally:
        _restore_inplace(journal)


def _wrap(result: Any, unit_info: AbstractValue, wrap_ureg: UnitRegistry | None) -> Any:
    """Wrap a float/array result back into a Quantity using cached SI units.

    Nested structures retain their per-field schemas. Only explicitly homogeneous
    variable-length containers repeat an inferred element unit.
    """
    if unit_info is PLAIN:
        return result
    if isinstance(unit_info, SequenceValue):
        n = len(result)
        units = unit_info.units
        if unit_info.repeated:
            units = units * n
        elif len(units) != n:
            raise RuntimeError("JIT return shape differs from its verified schema")
        wrapped = [_wrap(r, u, wrap_ureg) for r, u in zip(result, units)]
        if unit_info.kind == "namedtuple" and unit_info.cls is not None:
            return unit_info.cls._make(wrapped)  # type: ignore[attr-defined]
        return wrapped if unit_info.kind == "list" else tuple(wrapped)
    if not isinstance(unit_info, QuantityValue) or wrap_ureg is None:
        raise RuntimeError("unverified return representation")
    return wrap_ureg.Quantity(result, unit_info.unit)


# Compilation


def _compile_function(wrapper, context):
    info = jit_wrappers[wrapper]
    func = info.original
    source = context.sources[func].render()
    namespace = {}
    exec(source, func.__globals__, namespace)
    fast = namespace[func.__code__.co_name]
    # A direct read returns the backend scalar verbatim, including arbitrary-size integers.
    if info.use_numba and context.sources[func].input_conversion is None:
        try:
            import numba
        except ImportError:
            _log.warning("numba not installed; '%s' will run without Numba JIT", func.__name__)
        else:
            fast = numba.jit(nopython=True, boundscheck=True)(fast)
    return fast, source


def _base_system(registry):
    return registry.default_system if isinstance(registry, UnitRegistry) else None


@dataclass(frozen=True)
class _Plan:
    fast: Callable[..., Any]
    source: str
    units: AbstractValue
    registry: Any
    base_system: str | None
    input_conversion: tuple[str, ConversionTarget] | None
    callees: dict[Callable[..., Any], Callable[..., Any]]
    bindings: tuple[_Binding | DispatchBinding | CallableBinding | UnitConversion, ...]
    schema: dict[str, Any]

    def valid(self) -> bool:
        if _base_system(self.registry) != self.base_system:
            return False
        return all(binding.unchanged() for binding in self.bindings) and all(
            not is_jit_disabled(callee) for callee in self.callees
        )


@dataclass(frozen=True)
class _Fallback:
    reason: str


_states: WeakKeyDictionary[Callable[..., Any], _Plan | _Fallback] = WeakKeyDictionary()
_compilation_lock = threading.RLock()


def _state_key(func):
    return func.__func__ if inspect.ismethod(func) else func


def _cached_state(func):
    key = _state_key(func)
    return _states.get(key) if inspect.isfunction(key) else None


def _make_plan(
    func: Callable[..., Any],
    units: Any,
    registry: Any,
    context: _InferenceContext,
    schema: dict[str, Any],
) -> _Plan:
    def check_return(unit: Any) -> None:
        if isinstance(unit, SequenceValue):
            for element in unit.units:
                check_return(element)
        elif unit is not PLAIN and not isinstance(unit, QuantityValue):
            raise _Unsupported("unsupported return representation")

    check_return(units)
    if context.quantity_sources:
        try:
            # Check method identities before live unit conversions can invoke them.
            context.bindings[:0] = _QUANTITY_DISPATCH.guard(None, context.quantity_sources.values())
        except ValueError as exc:
            raise _Unsupported(str(exc)) from exc
    callees = {}
    try:
        for callee in context.callees:
            if is_jit_disabled(callee):
                raise _Unsupported(f"callee {callee.__qualname__} is disabled")
            callees[callee], _ = _compile_function(callee, context)
        fast, source = _compile_function(func, context)
    except (ValueError, SyntaxError, NameError, KeyError) as exc:
        raise _Unsupported(f"cannot generate verified source for {func.__qualname__}") from exc
    return _Plan(
        fast,
        source,
        units,
        registry,
        _base_system(registry),
        context.sources[jit_wrappers[func].original].input_conversion,
        callees,
        tuple(context.bindings),
        schema,
    )


def _get_plan(wrapper: Callable[..., Any], bound: inspect.BoundArguments) -> _Plan | None:
    """Guard and publish one specialization atomically; never execute user code here."""
    func = jit_wrappers[wrapper].original
    with _compilation_lock:
        cached = _states.get(wrapper)
        if isinstance(cached, _Fallback):
            return None
        try:
            if cached is not None and not cached.valid():
                return None
            schema = argument_schema(bound.arguments)
            if cached is not None:
                if not check_schema(cached.schema, schema):
                    return None
                return cached
            context = _InferenceContext()
            units, registry = infer_return_units(
                func,
                bound.args,
                bound.kwargs,
                context=context,
            )
            if units is _SENTINEL:
                raise _Unsupported("unit inference did not establish a safe computation")
            plan = _make_plan(wrapper, units, registry, context, schema)
        except _Unsupported as exc:
            if cached is not None:
                return None
            _states[wrapper] = _Fallback(str(exc))
            _log.warning(
                "'%s': unit inference failed; running as plain Pint (%s)", func.__qualname__, exc
            )
            return None
        _states[wrapper] = plan
        return plan


def prepare[**P, R](func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> Callable[P, R]:
    """Return a JIT callable prepared for an example call without executing its body.

    Accepts an ordinary or decorated Python function or bound method. Supply the
    same positional and keyword arguments as for a real call. Unsupported Python
    computations return a wrapper that dispatches to the original implementation.
    """
    if isinstance(func, type):
        raise TypeError("prepare expects a function or bound method")
    wrapped = unit_jit(func)
    wrapper = _state_key(wrapped)
    if not inspect.isfunction(wrapper):
        return wrapped
    original = jit_wrappers[wrapper].original
    positional = (wrapped.__self__, *args) if inspect.ismethod(wrapped) else args
    bound = inspect.signature(original, follow_wrapped=False).bind(*positional, **kwargs)
    bound.apply_defaults()
    _get_plan(wrapper, bound)
    return wrapped


def get_rewritten_source(func: Callable[..., Any]) -> str:
    """Return the verified source for a prepared or previously called entry point."""
    state = _cached_state(func)
    if isinstance(state, _Plan):
        return state.source
    if isinstance(state, _Fallback):
        raise ValueError(f"{func.__qualname__} uses fallback: {state.reason}")
    raise ValueError("call prepare(function, *args, **kwargs) or call the function first")


def is_jit_active(func: Callable[..., Any]) -> bool:
    """Return whether func has a cached fast specialization and is not disabled.

    This does not prove that a particular call used that specialization: a changed
    schema or dependency can cause per-call fallback. Use trace_execution() to
    observe actual execution, stripped arguments and raw results.
    """
    return isinstance(_cached_state(func), _Plan)


def is_jit_disabled(func: Callable[..., Any]) -> bool:
    """Return True if JIT was disabled for func because unit inference failed.

    Such a function runs on the original backend. A fresh wrapper returns False
    until preparation or the first call establishes its state.
    """
    return isinstance(_cached_state(func), _Fallback)


# Decorator


@overload
def unit_jit(
    func: type, *, use_numba: bool = ..., input_args: tuple[Any, ...] | None = ...
) -> type: ...


@overload
def unit_jit[**P, R](
    func: Callable[P, R],
    *,
    use_numba: bool = ...,
    input_args: tuple[Any, ...] | None = ...,
) -> Callable[P, R]: ...


@overload
def unit_jit(
    func: None = ...,
    *,
    use_numba: bool = ...,
    input_args: tuple[Any, ...] | None = ...,
) -> Callable[[Any], Any]: ...


def unit_jit(
    func: Any = None,
    *,
    use_numba: bool = False,
    input_args: tuple[Any, ...] | None = None,
) -> Any:
    """JIT decorator for functions and classes: strips Pint overhead, runs fast after first call.

    When applied to a function:
    - First call: abstract-interprets the function body with input units to check
      dimensional correctness and infer return units. Falls back to running the
      original Pint function if source is unavailable.
    - Subsequent calls: converts args to SI floats, runs rewritten version,
      wraps result back into Quantity with cached units.
    - If called from within the fast zone (inner call): skips boundary
      conversion, calls rewritten version directly.

    When applied to a class: applies the function decorator to all non-dunder
    methods defined directly on the class.

    Args:
        use_numba: if True, apply numba.jit(nopython=True) to the rewritten
            float function. Requires numba to be installed. Best suited for
            functions whose rewritten body is pure float/NumPy with no calls
            to other @unit_jit-decorated functions.
        input_args: optional tuple of example arguments used to trigger unit
            inference at decoration time without running the function body.
            Bare units in this shorthand stand for quantities of magnitude one.
    """
    if func is None:
        return lambda f: unit_jit(f, use_numba=use_numba, input_args=input_args)

    if input_args is not None and not isinstance(func, type):
        wrapped = unit_jit(func, use_numba=use_numba)
        examples = (1 * a if isinstance(a, _UNIT_TYPES) else a for a in input_args)
        return prepare(wrapped, *examples)

    if inspect.ismethod(func):
        if func.__func__ in jit_wrappers:
            return func
        return unit_jit(func.__func__, use_numba=use_numba).__get__(func.__self__)

    if inspect.isfunction(func) and func in jit_wrappers:
        return func  # idempotent: already wrapped, skip

    if isinstance(func, type):
        for name, method in func.__dict__.items():
            if inspect.isfunction(method) and not name.startswith("__"):
                setattr(func, name, unit_jit(method, use_numba=use_numba))
        return func

    if not inspect.isfunction(func):
        if callable(func):
            return func  # Native and opaque callables retain their own execution path.
        raise TypeError("unit_jit expects a callable")

    signature = inspect.signature(func, follow_wrapped=False)
    initial_callable = CallableBinding.capture(func)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        current_signature = (
            signature
            if initial_callable.unchanged()
            else inspect.signature(func, follow_wrapped=False)
        )
        bound = current_signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if _in_fast_zone():
            fast_func = _fast_zone.callees.get(wrapper)
            if fast_func is None:
                raise RuntimeError(f"unverified inner JIT call: {func.__qualname__}")
            with _prepared(bound):
                return _invoke(func, fast_func, bound, "fast")

        plan = _get_plan(wrapper, bound)
        if plan is None:
            return _invoke(func, func, bound, "fallback")
        if plan.input_conversion is not None:
            name, target = plan.input_conversion
            bound.arguments[name] = bound.arguments[name].to(target.evaluate()).magnitude
            # This body returns the receiver. Other arguments are never read.
            return _invoke(func, plan.fast, bound, "fast")
        with _prepared(bound):
            try:
                _fast_zone.callees = plan.callees
                _fast_zone.active = True
                raw = _invoke(func, plan.fast, bound, "fast")
            finally:
                _fast_zone.active = False
                _fast_zone.callees = {}

        return _wrap(raw, plan.units, plan.registry)

    wrapper.__name__ = func.__name__
    wrapper.__qualname__ = func.__qualname__
    wrapper.__module__ = func.__module__
    wrapper.__doc__ = func.__doc__
    wrapper.__annotations__ = func.__annotations__
    w: Any = wrapper
    w.__unit_jit_wrapped__ = True
    w.__wrapped__ = func  # standard unwrap convention
    jit_wrappers[wrapper] = JitFunction(func, use_numba)
    return wrapper  # type: ignore[return-value]
