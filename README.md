# unit-jit

We love explicit tracking of physical units in code, but do not want to pay the runtime overhead in hot loops. `unit-jit` solves this with a single decorator: write your functions against [Pint](https://pint.readthedocs.io) as usual, and let `unit-jit` strip the unit machinery at JIT compile time so every call runs on plain floats.

```python
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

@unit_jit
def velocity(d: Quantity, t: Quantity) -> Quantity:
    return d / t

velocity(10 * ureg.m, 2 * ureg.s)   # first call: unit inference + fast
velocity(10 * ureg.m, 2 * ureg.s)   # fast (pure float internally)
velocity(10 * ureg.cm, 2 * ureg.s)  # fast and fine: same dimension, different unit
velocity(10 * ureg.m, 2 * ureg.m)   # TypeError: wrong dimension for arg 1
```

For an existing Pint or pintrs implementation, wrap the imported Python function or bound method at the call site. Its arguments can be ordinary quantities from the library's own registry. Type annotations and edits to the library are optional.

```python
from vendor.models import velocity
from unit_jit import unit_jit

fast_velocity = unit_jit(velocity)
speed = fast_velocity(distance, elapsed=time)
```

Run `python examples/example_existing_code.py` for a complete example using an imported function and a stateful bound method. It prints the speed and the distance before and after each call. To run it with pintrs, use `from pintrs import UnitRegistry` in the caller. [Caller](examples/example_existing_code.py) · [Imported module](examples/kinematics.py)

The wrapper uses the original call signature. Calls through the vendor's own module continue to use its original function. Python functions whose source or operations cannot be verified run with the original backend. Native and opaque callables pass through unchanged.

On the first call, `unit-jit` abstract-interprets the function body with the input units and checks whether its operations and callees can safely run on base-unit magnitudes. When this succeeds, it caches a rewritten function and its input/output unit schemas. Subsequent compatible calls convert arguments at the boundary, execute the float computation, and wrap the result. Unsupported computations run as original Pint code.

## Unit safety and fallback

Boundary checks bind positional arguments, keywords and defaults to the same parameter names. They check quantity presence, dimensions and registry identity, including quantities inside supported containers and object attributes. Changing values or compatible unit scales is allowed; changing a compiled argument's dimensions raises `TypeError` before conversion.

When units depend on runtime values or unsupported control flow, `unit-jit` uses Pint fallback. This includes dynamic quantity powers, loops whose units change between iterations, branch-dependent return units, and assignments that change an object's attribute units. Local heterogeneous lists retain each element's units. Input-container mutations use fallback to preserve their effects on the original container.

Bare `x.magnitude` also uses fallback: for `2 * ureg.cm`, its value is `2`, not `0.02`. Use `x.to_base_units().magnitude` when you want SI magnitudes and acceleration. Supported multiplicative `x.to(unit).magnitude` conversions remain accelerated after compatibility checking. Absolute Celsius temperatures and logarithmic units such as dBm use the original Pint or pintrs arithmetic. Temperature differences such as `delta_degC` also use the original backend. Doubling a difference of 10 °C therefore still returns a difference of 20 °C that can be added to an absolute temperature. Unverified numeric signatures use the original function.

NumPy inverse trigonometric and inverse hyperbolic functions on quantities return radians. Cached plans distinguish radians from a dimensionless ratio, even though Pint assigns both the same physical dimension.

For a scalar entry point whose only executable statement is `return x.to(unit).magnitude`,
the wrapper calls the quantity backend's conversion on the original argument. The
generated body then returns the magnitude in the requested unit. This preserves
both `7.0 cm` and `7.000000000000001 cm` on a read in centimetres, even though
converting them to binary64 metres produces the same value. Compound receivers and
calls inside an already stripped computation still use canonical arithmetic and can
round differently from the backend.
An optional Lean checker compares the original direct read with the prepared conversion
and verifies that each registry reference is guarded. [Checking a prepared getter](lean/README.md#checking-the-complete-direct-read-plan)

Fallback is decided before fast execution starts; a failed fast call is never retried. A read-only call restores the original quantity objects, including their stored units, shared references and array storage, even if preparation or execution raises. When a function assigns an existing quantity to a field, or writes a scalar field whose magnitude may reuse a Python object (such as a small integer), the wrapper uses the original function to preserve assignment semantics. In-place stripping still requires exclusive access to those objects during the call; it does not isolate them from concurrent readers or writers. Before reusing a plan, the wrapper checks the base unit and scale of each conversion embedded in the code, including conversions in callees. If a Pint context changes one of them, or the registry switches its default unit system, that call uses the original function. The cached plan can run again when its assumptions hold. Keep the registry stable during each individual call.

Inference and rewriting share lexical scope information: parameters, assignments and comprehension targets take precedence over global names. Locally supplied callables use fallback unless their implementation is explicitly inferred. Known library calls bind their complete argument list to a declared contract. Data operands must have compatible unit semantics; shape/control arguments must be plain. Explicit scale-sensitive options (such as `initial`, `prepend`, `append` and `dtype`), output buffers and callbacks use fallback with quantities. Quantity methods additionally check the original backend's signature.

Quantity floor division (`//` and `//=`) uses fallback because its unit requirements differ from ordinary division. Quantity remainder (`%` and `%=`) also uses fallback because rounding during conversion to base units can change the remainder at an exact multiple. Comparisons involving a quantity use the original function, including chained comparisons. Python’s built-in `min` and `max` likewise preserve the winning quantity object and its stored unit. Two distinct stored magnitudes can round to the same base-unit value and change which branch runs. Identity comparisons (`is` and `is not`) also use the original objects. Every quantity fast path verifies backend arithmetic, coercion, indexing and NumPy dispatch protocols and guards them on cached calls. Methods additionally require availability on both the original backend and the stripped representation. Class/instance overrides and custom numeric, array or sequence protocols use original dispatch; supported standard operations remain accelerated. A catalogue-wide test matrix checks results, errors and actual fast/fallback entry for both Pint and pintrs.

Before enabling a fast path, an independent syntax-tree audit checks that inference accounted for every expression in the function body. Unhandled expressions force fallback before argument conversion. Index expressions and slice bounds go through ordinary unit inference. This guards against missed traversal; supported unit rules still need semantic regression tests.

Quantity-array writes and potentially mutating augmented assignments use fallback to preserve caller-visible storage, views and aliases. Cached schemas distinguish scalar and array quantities. Empty-container transitions and changed instance methods also use per-call fallback. Numba runs with bounds checking enabled.

See [the implementation notes](docs/unit-safety-plan.md) for the inference and regression-test details.

## Benchmark

Both functions below are identical in structure. `simulate_pint` runs with full Pint overhead on every call; `simulate_fast` runs as plain floats on every call after the first.

```python
import time

import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()


@unit_jit
def simulate_fast(t: Quantity) -> Quantity:
    mrna  = 10.0 * ureg.nmol / ureg.L        # 10 nM initial concentration
    dt    =  1.0 * ureg.s                    # 1 s timestep
    delta = np.log(2) / (5.0 * ureg.min)     # half-life 5 min (E. coli mRNA)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3


def simulate_pint(t: Quantity) -> Quantity:
    mrna  = 10.0 * ureg.nmol / ureg.L
    dt    =  1.0 * ureg.s
    delta = np.log(2) / (5.0 * ureg.min)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3


T, repeats = 10 * ureg.min, 300

t0 = time.perf_counter()
for _ in range(repeats): simulate_pint(T)
t_pint = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(repeats): simulate_fast(T)
t_fast = time.perf_counter() - t0

print(f"plain Pint: {t_pint / repeats * 1e3:.2f} ms per call")
print(f"unit_jit:   {t_fast / repeats * 1e3:.2f} ms per call  ({t_pint / t_fast:.0f}x vs Pint)")
```

Result on an Apple M3 Pro (600 steps, 300 repetitions):

```
plain Pint: 22.39 ms per call
unit_jit:    0.08 ms per call  (292x vs Pint)
```

The speedup scales with loop length: the longer the loop, the more Pint overhead is avoided per call.

## How it works

1. **Unit inference**: on preparation or the first call, inference analyzes the entry point and the callees it reaches using the input units. It records the expression replacements on the analyzed syntax tree. Dimensional errors (e.g. adding meters to seconds) are caught across all branches, and return units are inferred. If source is unavailable, the function falls back to running as plain Pint on every call.
2. **Object preparation**: `Quantity` attributes on objects (e.g. `self.params.alpha`) are converted in place at boundary entry and recorded in a restoration journal. Attribute access inside the loop is then a plain dict lookup.
3. **Fast zone**: a thread-local flag marks the outermost `@unit_jit` frame. Inner calls must belong to that entry point's verified compilation plan.
4. **Return wrapping**: the SI unit of the return value is determined by abstract interpretation and cached. For `NamedTuple` returns, each field's unit is tracked independently and the result is reconstructed as the same `NamedTuple` type with all fields wrapped back as `Quantity` objects. Inference tracks the registry of quantity arguments and unit literals, including those in callees. Computations that use multiple registries run with the original backend.
5. **Lazy callee inference**: when a `@unit_jit` function calls a method that is not yet inferred, including plain (non-decorated) methods and abstract methods implemented in subclasses, the inferrer analyses the callee recursively at inference time to resolve its return unit. The result is not written to global state; it is used only to complete the caller's unit chain.
6. **Dimension guard**: a recursive argument schema is cached for the fast path. Later dimensional changes raise `TypeError`; changes to the concrete method implementation use the original function instead of the cached plan.

The right entry point is the **outermost function that owns the hot loop**, not the leaf functions it calls.

## Installation

Requires Python 3.13+, Pint 0.25.3+, NumPy 2.5.3+, and LibCST 1.9.0+.
The optional Numba backend requires Numba 0.67.0+.

```bash
uv add unit-jit
```

```bash
pip install unit-jit
```

From source:

```bash
git clone https://github.com/BioDisCo/unit-jit && cd unit-jit
uv sync --extra dev  # or: pip install -e ".[dev]"
```

## Usage

### Scalar loop

The primary use case is a tight loop over scalars. `unit_jit` rewrites the function body so that all Pint calls disappear: `ureg.nmol / ureg.L` becomes the corresponding SI float, `.to_base_units()` is stripped, and arithmetic runs on plain floats. The result is wrapped back into a `Quantity` with the inferred units.

```python
import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

@unit_jit
def simulate(t: Quantity) -> Quantity:
    mrna  = 10.0 * ureg.nmol / ureg.L        # 10 nM initial concentration
    dt    =  1.0 * ureg.s                     # 1 s timestep
    delta = np.log(2) / (5.0 * ureg.min)     # half-life 5 min (E. coli mRNA)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3
```

### NumPy array argument

When the argument is a `Quantity` wrapping a NumPy array, `unit_jit` converts it to the underlying SI ndarray at the boundary. The function body then runs on plain NumPy, and the result is wrapped back.

```python
import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

@unit_jit
def path_total(path: Quantity) -> Quantity:
    return np.sum(path)

path = np.array([1.0, 2.0, 3.0]) * ureg.m
path_total(path)   # first call: inference + fast; returns 6.0 m as Quantity
path_total(path)   # fast
```

Multiple `Quantity` array arguments work the same way: each is converted to its SI ndarray independently, and the operation runs without any Pint overhead.

```python
@unit_jit
def speeds(distances: Quantity, times: Quantity) -> Quantity:
    return distances / times

d = np.array([10.0, 20.0, 30.0]) * ureg.m
t = np.array([2.0,  4.0,  5.0]) * ureg.s
speeds(d, t)   # returns [5., 5., 6.] m/s as Quantity
```

### Class with Quantity attributes

`unit_jit` can be applied to individual methods or to the whole class at once. When applied to a class, it decorates all non-dunder methods automatically.

`unit_jit` snapshots all `Quantity` attributes on `self` once at the outermost boundary entry, replacing them with SI floats. Inner methods skip boundary conversion entirely, so there is no double-conversion overhead.

```python
from dataclasses import dataclass

import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

@dataclass
class Params:
    alpha: Quantity   # [mol/L/s]
    delta: Quantity   # [1/s]

@unit_jit
class Model:
    def __init__(self, params: Params) -> None:
        self.params = params

    def rate(self, mrna: Quantity) -> Quantity:
        return self.params.alpha - self.params.delta * mrna

    def simulate(self, t: Quantity) -> Quantity:  # entry point: owns the hot loop
        dt   = 10.0 * ureg.s
        mrna = self.params.alpha / self.params.delta
        n    = int(t / dt)
        out  = np.empty(n)
        for i in range(n):
            mrna = mrna + self.rate(mrna) * dt
            out[i] = mrna.to_base_units().magnitude
        return out * ureg.mol / ureg.m**3
```

`simulate` is the entry point: it owns the hot loop and is where boundary conversion happens. `rate` is an inner call, so it receives plain floats directly and its rewritten body runs without any Pint calls.

### NamedTuple return values

A `@unit_jit` function can return a `NamedTuple` of `Quantity` fields. The inferrer tracks each field's unit independently; on the way out, the result is reconstructed as the same `NamedTuple` type with all fields wrapped back as `Quantity` objects.

```python
from typing import NamedTuple

from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

class StepResult(NamedTuple):
    time: Quantity
    state: Quantity

class Integrator:
    def __init__(self, dt: Quantity, decay: Quantity) -> None:
        self.dt = dt
        self.decay = decay

    @unit_jit
    def step(self, t: Quantity, x: Quantity) -> StepResult:
        return StepResult(
            time=t + self.dt,
            state=x * (1.0 - self.decay * self.dt),
        )

sys = Integrator(dt=0.1 * ureg.s, decay=0.5 / ureg.s)
result = sys.step(0.0 * ureg.s, 1.0 * ureg.mol / ureg.L)
result.time   # Quantity in [time]
result.state  # Quantity in [substance / volume]
```

### Abstract and plain helper methods

`@unit_jit` functions can call methods that are not themselves decorated, including abstract methods whose concrete implementation lives in a subclass. The inferrer analyses the callee lazily at inference time to determine its return unit, without requiring `@unit_jit` on the callee.

```python
from abc import ABC, abstractmethod
from typing import cast

from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

class KineticBase(ABC):
    def __init__(self, volume: Quantity) -> None:
        self.volume = volume

    @abstractmethod
    def propensity(self, n: Quantity) -> Quantity: ...

    @unit_jit
    def total_rate(self, n: Quantity) -> Quantity:
        # propensity is abstract here; its return unit is inferred from the
        # concrete override at inference time
        return cast("Quantity", self.propensity(n) * self.volume)

class ConcreteModel(KineticBase):
    def __init__(self, alpha: Quantity, volume: Quantity) -> None:
        super().__init__(volume)
        self.alpha = alpha

    def propensity(self, n: Quantity) -> Quantity:  # plain method, no @unit_jit needed
        return cast("Quantity", self.alpha * n)

model = ConcreteModel(
    alpha=2.0 / ureg.s / (ureg.mol / ureg.L),
    volume=1.0 * ureg.L,
)
model.total_rate(3.0 * ureg.mol / ureg.L)  # returns Quantity in [volume / time]
```

The same mechanism applies to plain (non-abstract) helper methods: any method called from within a `@unit_jit` function is analysed lazily if its return unit is not yet known.

### Optional preparation

The first real call normally prepares the wrapper. To move unit inference and source rewriting earlier, pass an example call to `prepare`. It returns the callable and leaves the function body for the first real call.

```python
from unit_jit import prepare

fast_velocity = prepare(velocity, distance, elapsed=time)
fast_step = prepare(model.step, dt=time_step)
```

Pass positional arguments, keyword arguments, and defaults as you would for the original function. The examples determine the units and representations of future calls. Each wrapper has its own specialization. When a function already has `@unit_jit`, calling `prepare` on it prepares the existing wrapper. With `use_numba=True`, Numba specializes machine code on the first real call.

For functions you own, `@unit_jit(input_args=(ureg.m, ureg.s))` is a shorthand for preparation during decoration. In this shorthand a bare unit represents a quantity of magnitude one. Prepare after import if the function refers to names defined later in its module.

**Migration from 0.5.** Replace `compile(instance)` with `prepare(instance.method, *args, **kwargs)` for the entry point you want to accelerate. The `input_args` shorthand now prepares without executing the example call. If you relied on that call's effects, invoke the function explicitly. Call or prepare the wrapper before using `get_rewritten_source`.

## Debugging

To inspect what code actually runs after rewriting, use `get_rewritten_source`. After a successful preparation or call, it returns the source used by the cached specialization.

```python
import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit, get_rewritten_source

ureg = UnitRegistry()

@unit_jit
def simulate(t: Quantity) -> Quantity:
    mrna  = 10.0 * ureg.nmol / ureg.L        # 10 nM initial concentration
    dt    =  1.0 * ureg.s                    # 1 s timestep
    delta = np.log(2) / (5.0 * ureg.min)     # half-life 5 min (E. coli mRNA)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3

simulate(10 * ureg.min)  # trigger inference and compilation
print(get_rewritten_source(simulate))
```

Output:

```python
def simulate(t: Quantity) -> Quantity:
    mrna  = 10.0 * 1e-09 / 0.0010000000000000002
    dt    =  1.0 * 1.0
    delta = np.log(2) / (5.0 * 60.0)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna
    return out * 1.0 / 1.0 ** 3
```

All `ureg` unit references are replaced by their SI float values (`ureg.nmol / ureg.L` becomes `1e-9 / 0.001`, `ureg.min` becomes `60.0`, `ureg.mol / ureg.m**3` becomes `1.0 / 1.0**3`), `.to_base_units().magnitude` is stripped, and the arithmetic is otherwise unchanged.

`get_rewritten_source` shows only what runs in the rewritten version. The boundary is not shown: arguments arrive as plain SI floats (so `t` is a float in seconds, not a `Quantity`), and the raw return value is wrapped back into a `Quantity` by the runtime using the inferred units.

### Checking that a function is actually JIT-compiled

When unit inference fails, `unit_jit` logs a warning and silently falls back to plain Pint on every call: results stay correct, but the speedup is lost. Use `is_jit_active` and `is_jit_disabled` to inspect cached state, and `trace_execution()` to verify that hot paths actually execute with stripped arguments.

```python
from unit_jit import unit_jit, is_jit_active, is_jit_disabled

@unit_jit
def rate(d: Quantity, t: Quantity) -> Quantity:
    return d / t

rate(10 * ureg.m, 2 * ureg.s)   # first call triggers inference and compilation
assert is_jit_active(rate)      # True: a fast specialization is cached
assert not is_jit_disabled(rate)
```

Both predicates read runtime state only and never trigger compilation. A wrapper acquires this state on its first call or during explicit preparation, so both return `False` for a `@unit_jit` function that has not yet been called. If inference fails, `is_jit_active` returns `False` and `is_jit_disabled` returns `True`. An active cached plan can still use per-call fallback when an object implementation or referenced dependency changes.

### Observe an actual call

Use `trace_execution()` to check which path a particular invocation used:

```python
from unit_jit import trace_execution, unit_jit

@unit_jit
def speed(distance, time):
    return distance / time

with trace_execution() as trace:
    result = speed(150 * ureg.cm, 2 * ureg.s)

call = trace.calls[0]
assert call.path == "fast"             # or "fallback"
assert call.arguments == {"distance": 1.5, "time": 2}
assert call.result == 0.75             # before quantity wrapping
assert call.finished and call.exception is None
```

Each `ExecutionCall` records the undecorated `function`, `path`, bound
`arguments`, body `result`, `exception`, and `finished` state. Records appear
at body entry and are completed on return or raise. Nested decorated calls are
included in entry order. Exceptions are re-raised unchanged. Failures before body
entry (such as a dimension guard or argument-conversion failure) produce no call.

Arguments are captured after preparation; fast results are captured before
restoration and unit wrapping. Fallback quantities become `QuantitySnapshot`
objects with their original `magnitude` and `units`. Numeric arrays are copied,
containers are captured recursively (tuples become lists), and objects become
dictionaries of instance attributes. Other opaque values remain references.
These snapshots let tests distinguish stripped execution from fallback even
after mutable fields have been restored.

Nested trace scopes each receive calls within their scope; tracing is local to
the execution context, with independent contexts in new threads. Tracing is
opt-in and copies data, so leave it off for timing benchmarks. With tracing off,
no snapshots or records are created.

## Numba integration

For functions with a pure float/NumPy inner loop, `use_numba=True` additionally compiles the rewritten function with [Numba](https://numba.readthedocs.io), giving a further speedup on top of the Pint stripping.

```python
import numpy as np
from pint import Quantity, UnitRegistry
from unit_jit import unit_jit

ureg = UnitRegistry()

@unit_jit(use_numba=True)
def simulate(t: Quantity) -> Quantity:
    mrna  = 10.0 * ureg.nmol / ureg.L        # 10 nM initial concentration
    dt    =  1.0 * ureg.s                     # 1 s timestep
    delta = np.log(2) / (5.0 * ureg.min)     # half-life 5 min (E. coli mRNA)
    n = int(t / dt)
    out = np.empty(n)
    for i in range(n):
        mrna = mrna - delta * mrna * dt
        out[i] = mrna.to_base_units().magnitude
    return out * ureg.mol / ureg.m**3

simulate(10 * ureg.min)  # 1st call: unit inference + compilation
simulate(10 * ureg.min)  # 2nd call: triggers Numba compilation
simulate(10 * ureg.min)  # 3rd call onwards: Numba-compiled float loop
```

Two calls are needed before reaching full speed: the first runs unit inference and CST rewriting, and the second triggers Numba's own JIT compilation. From the third call on, the full pipeline runs at native speed.

On the same mRNA decay benchmark (Apple M3 Pro, 600 steps, 300 repetitions):

```
plain Pint:        23.10 ms per call
unit_jit:           0.08 ms per call   (291x vs Pint)
unit_jit + Numba:   0.01 ms per call  (1687x vs Pint)
```

The additional 5x on top of unit_jit comes from Numba compiling the inner loop to native code. The gain grows with loop complexity and body size. Numba is imported lazily and only required when `use_numba=True` is set.

`use_numba=True` requires the rewritten function body to be pure float/NumPy with no calls back into Python-wrapped `@unit_jit` methods, as Numba cannot compile through the Python wrapper. It is best suited for self-contained leaf functions.

## pintrs compatibility

`unit-jit` also works with [pintrs](https://github.com/BioDisCo/pintrs), a Rust-backed drop-in replacement for Pint. No configuration is needed: if pintrs is installed, its `Quantity`, `UnitRegistry`, and `Unit` types are detected automatically alongside pint's.

```python
import pintrs
from unit_jit import unit_jit

ureg = pintrs.UnitRegistry()

@unit_jit
def velocity(d: pintrs.Quantity, t: pintrs.Quantity) -> pintrs.Quantity:
    return d / t

velocity(10 * ureg.m, 2 * ureg.s)  # returns a pintrs Quantity
```

The registry is captured from the first call's arguments, so results are always wrapped in the same pintrs registry and interoperate naturally with the rest of your quantities.

## Running tests

```bash
pytest
```

## Feedback

If you find this library useful, feel free to drop a message. Hearing about your experience would be very welcome. If you have any suggestions or run into an issue, don't hesitate to [open an issue](https://github.com/BioDisCo/unit-jit/issues).

## License

Apache-2.0
