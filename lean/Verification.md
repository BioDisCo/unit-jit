# Translation validation for scalar unit arithmetic

This library studies the unit-jit fragment consisting of variables, natural-number literals, addition, multiplication, and `typing.cast("Quantity", e)`. A cast node assumes the original `typing.cast` binding and a literal type string. A kind is either a plain number or a quantity with a specified dimension. Addition requires equal kinds. Multiplication by a plain number preserves the other operand's kind. Multiplying two quantities adds their dimension exponents. A dimensionless quantity keeps its quantity tag.

## What the checker accepts

Fix a source tree `s`, a proposed target tree `t`, a variable-kind assignment `Γ`, and a claimed result kind `k`. The checker returns `validate Γ s t = some k` **if and only if** the following property holds. For every choice of magnitude type and pure, total literal and arithmetic operations, and for every input environment with the prescribed kinds, the tagged source evaluation gives kind `k` and the magnitude computed by the target on the input magnitudes. Here the inputs already use canonical units. [Soundness](UnitJit/Scalar/Validation.lean) · [Completeness](UnitJit/Scalar/Completeness.lean)

Soundness follows by induction. At each binary node, inference and tagged evaluation agree on the kinds of the two operands. The stripped tree applies the same operation to the same magnitudes in the same order. For the converse, choose syntax trees as magnitudes. Give each variable its own name, and interpret each operation by constructing its binary node. Evaluating a target then reproduces that very tree. Universal agreement forces the target to be the erased source and its claimed kind to equal the inferred kind. The universal quantifier matters here. For a fixed arithmetic such as the rationals, additional identities, including distributivity, can hold.

## Exact conversion between storage units

In `Source.evalStored`, each quantity carries its dimension, its rational magnitude, and a positive rational scale. A scale of `s` means that one stored unit equals `s` canonical units. Plain numbers have scale one. Addition first converts the right operand into the left operand's unit. Multiplication forms the product unit. The target instead converts every input to canonical units and then performs ordinary rational arithmetic.

**Normalization commutes with evaluation** for the whole fragment, including dimension-check failures. Consequently, whenever the validator accepts a target, the normalized source result has the inferred kind and exactly the target magnitude, for every input with the declared kinds and any positive rational scales. [Normalization and validator theorems](UnitJit/Scalar/Normalization.lean)

For addition, let the stored magnitudes be `x, y` and their scales be `s, t`. The source stores the sum in the left unit. Converting that result to the canonical unit gives

```text
s · (x + (t/s) · y) = s · x + t · y.
```

Positivity of `s` justifies canceling the denominator. For multiplication the corresponding identity is `(s · t) · (x · y) = (s · x) · (t · y)`. These two identities establish the binary cases of the induction. For example, `1 m + 25 cm` stores a magnitude of `5/4` in metres, while the reversed sum stores `125` in centimetres. Both normalize to `5/4` metres. The tests also multiply the two sums and reject an addition of area to length. [Kernel-checked examples](UnitJitTests.lean)

## Explicit magnitude reads

Consider a scalar expression `e` from the fragment above, followed by a final read
`e.to(U).magnitude` or `e.to_base_units().magnitude`. Assume that `U` is a
statically resolved multiplicative unit with the same dimension as `e` and
positive rational scale `t`. If the source evaluates to magnitude `m` in a unit
of scale `s`, the explicit conversion returns `(s/t) · m`. The validated target
computes the canonical magnitude of the entire receiver, `s · m`, then divides
by `t`. These expressions agree in exact arithmetic. A base-unit read returns
the canonical magnitude directly. The theorem quantifies over every input
environment with the declared kinds. [Magnitude validation and soundness](UnitJit/Scalar/Magnitude.lean)

For example, reading `1 m + 25 cm` in centimetres must give `125`.
The validator rejects division by the reciprocal scale, division of only the
right summand, and a length destination for an area. It also rejects a bare
`e.magnitude`. A separate theorem proves why a bare read needs storage-unit
information: `1 m` and `100 cm` have identical canonical magnitudes, yet their
bare magnitudes are `1` and `100`. [Regression examples](UnitJitTests.lean)

### Exact reads from an original scalar argument

For a prepared entry point whose only executable statement returns
`x.to(U).magnitude`, the runtime asks the backend to convert the original scalar
argument into the destination unit. The emitted body returns that magnitude. For
any backend conversion function and any magnitude type, Lean proves that an
accepted body returns exactly the result of that conversion. If the backend
preserves the stored magnitude when the source and destination units are equal,
the same-unit result is exactly the original magnitude. This last property is
an explicit assumption about backend dispatch. [Direct-read theorems](UnitJit/Scalar/DirectRead.lean)

A binary64 counterexample explains why the input representation matters. Both
`7.0` and `7.000000000000001` give the same floating-point result when multiplied
by `0.01`. Applying any function to that one result gives the same answer for
both inputs. Lean checks the collision and proves that no function of the converted
magnitude can recover both original values. The Python integration test also
checks the target emitted for the direct read and the actual magnitude passed to it.
[Integration test](tests/check_python.py)

### Checking the complete direct-read plan

For `return speed.to(reg.km / reg.hour).magnitude`, a returned variable alone
cannot distinguish kilometres per hour from metres per second. The plan checker
compares the source receiver and destination expression with the executable
boundary conversion, checks the generated return, and requires a guard for every
qualified unit name in the expression. Its expression language includes registry
attributes, integer and binary64 literals, unary signs, products, quotients and
powers. Operand order and literal types are preserved.

Fix an accepted plan and a call that meets the scalar input and dispatch
assumptions. At call time each guarded registry binding must still identify the
registry captured for that name. Unit lookup takes place in its current state.
Induction on the destination expression gives identical lookup and arithmetic
outcomes in source order. The source and plan then call the same backend on the
same input and destination. If it succeeds, the checked body returns that
magnitude. If any step fails, the first error and its payload propagate. The
modeled fallback evaluates the original read. These statements quantify over
arbitrary backend operations returning a value or an error. They require no
exact-real or rounding hypothesis. [Plan validator and proofs](UnitJit/Scalar/DirectPlan.lean)

After `lake build` in `lean/`, a caller running Python from the repository root
can check a prepared getter with inspectable source:

```python
from lean.tests.direct_plan import check_prepared_read
from unit_jit import prepare

fast = prepare(in_kmh, speed)
check_prepared_read(fast)
```

The opt-in bridge independently reads the original Python source, executable
destination tree, captured registries, installed guards and generated body.
The regressions substitute `m/s` for `km/h`, reverse the operands, change the
receiver or return, and drop dependencies. Lean rejects all six altered plans.
The Python parser, bridge, runtime interpreter and backend remain trusted. The
theorem concerns admitted scalar reads with stable state during the call.
It models errors from unit lookup, destination arithmetic and conversion;
Python argument binding, admission errors, side effects and exception tracebacks
are outside its scope. [Python checker](tests/direct_plan.py)

## Reusing a conversion after a registry change

The explicit-read theorem above fixes a resolved destination unit. A prepared
function can outlive that resolution. For example, take a stride of two metres,
then enter a Pint context in which a stride is three metres. At six metres the
prepared divisor gives three strides, while the current definition gives two.

The cache theorem quantifies over two independent registries, represented by
lookup functions at preparation and at call time. Preparation validates the
target using the lookup for its destination. The reuse guard requires the
current lookup to succeed and match the saved dimension, canonical unit and
scale. For every admitted call and every input environment of the declared
kinds, the target equals the source evaluated with the **current** definition
in exact rational arithmetic. A second theorem proves that dispatch, including
its fallback branch, agrees with the current source for every call-time registry.
Other unit definitions may change freely in this scalar fragment. Scale agreement is also necessary for correctness on all
inputs: with saved scale `s > 0` and current scale `t > 0`, applying both
divisors to canonical magnitude `s` gives `1` and `s/t`. Equality forces
`s = t`. [Theorems and executable guard](UnitJit/Scalar/CachedConversion.lean)

The Python integration test extracts the actual divisor emitted in each Pint
context and checks the four preparation/call combinations. Lean compares its
guard decision with the traced execution path. Applying the theorem to a live
call assumes faithful resolution, complete tracking of its dependencies, and
a stable registry during execution. The model uses rational scales, while the
Python JIT emits floating-point constants. [Integration test](tests/check_python.py)

## Scalar assignments and counted loops

Consider a loop that executes a fixed sequence of assignments to existing scalar locals.
An assignment can read earlier writes in the same iteration. For scalar values,
`t += dt` reads `t` and `dt`, adds them, and assigns the result to `t`.
The validator checks that each target assignment writes the same local as its source
and validates the right-hand side using the kinds at that point. At the end of the
body, every written local must have its entry kind.

Fix an accepted body, a natural iteration count `n`, and initial source and target
locals whose kinds and canonical magnitudes agree. Then source execution succeeds
and, after `n` iterations, every source local still has its entry kind and its
canonical magnitude equals the corresponding target local. At zero iterations
both environments retain their initial values. For the induction step, expression
soundness gives agreement on each new value in assignment order. Untouched locals
retain their kinds, and the final check restores the entry kinds of all written
locals. The same argument therefore applies to the next iteration. This proof
uses exact rational arithmetic and an unused loop index. [Loop validator and proof](UnitJit/Scalar/Loop.lean)

The Python regression checks the emitted body of `for _ in range(n): t += dt`
followed by `return t`. It traces the fast path for zero, one, and five iterations
with seconds and milliseconds. Replacing the emitted update with `t = dt` loses
the accumulator and fails validation. Using `t *= dt` in both programs also
fails validation because the first iteration changes time into time squared.
The test traces fallback to Pint for this second program. [Python regression](tests/check_python.py)

## Rounded addition and comparisons

For finite values, `Within z q e` means `q - e ≤ z ≤ q + e`. Rounding an exact value to a nearest endpoint of a bracketing interval of width `w` gives radius `w/2`, including either choice at a midpoint. Adjacent representable endpoints supply a local bound that can vary from operation to operation. [Error and comparison theorems](UnitJit/Scalar/Rounding.lean)

The two addition paths approximate the same exact sum `s · x + t · y`. Their forward-error bounds are:

| Evaluation order | Bound in canonical units |
| --- | --- |
| Convert inputs, then add | `eLeft + eRight + eFast` |
| Convert right into left unit, add there, then normalize | `s · (eConvert + eAdd) + eBase` |

The first row bounds both input conversions and the final addition. In the second row, `eConvert` bounds the complete right-operand conversion relative to `(t/s) · y`, including any error in computing the ratio. Both `eConvert` and `eAdd` are measured in the left unit, while `eBase` is measured in canonical units. The sum of the two rows bounds the difference between the computed results. These are conditional bounds. Applying them to a backend requires establishing the indicated local errors, including any rounding of scale constants.

For an explicit read on the canonical arithmetic path, let `q` be the exact
base magnitude, `t > 0` the ideal destination scale, and `k > 0` the divisor
actually emitted. Suppose the computed base magnitude differs from `q` by at
most `eBase`, and the final rounded division differs from the exact division of
its actual operands by at most `eDiv`. Then the absolute error relative to
`q/t` is bounded by

```text
eDiv + eBase/k + |q/k − q/t|.
```

The last term accounts for representing the destination scale in floating point.
To bound disagreement with a backend conversion, add its error relative to
`q/t`. The bridge extracts the divisor and traced operands of a compound read
from millimetres to centimetres, then specializes the bound to the exact binary64
values observed from the JIT and Pint. [Conversion bound](UnitJit/Scalar/Rounding.lean)

For a strict comparison of exact values `a, b`, if their gap exceeds the sum of the two operand error radii, the approximations give the same truth value for `<`. At equality with the combined radii the approximations can coincide. A separate computation in Lean's binary64 model checks the exact-tie example: `1 + 6 == 7` is true, whereas `1 * 0.01 + 6 * 0.01 == 7 * 0.01` is false. [Binary64 witness](UnitJitTests.lean)

## Connection to Python and Pint

The Python regression prepares `2 * cast("Quantity", a + b)` with unit-jit, extracts the actual generated Python expression using `ast`, and asks Lean to check it. For that expression it specializes the exact-rational soundness theorem to all length inputs with arbitrary positive rational scales. It also checks rejection of `2 * a + b` and executes the original and accelerated functions on metre and centimetre inputs in both orders. [Python regression](tests/check_python.py)

The same Python test checks both magnitude reads on a sum inside a cast. The
explicit destination is a quarter metre, whose scale is exactly representable in
binary64. The test decodes the emitted divisor as the exact rational value of
the Python literal and checks it against the independently specified unit scale.
For scales such as 0.01, the Lean rational theorem describes the ideal
conversion, and the emitted binary64 divisor incurs a separate rounding error.

The general proofs start at the encoded source and target trees. Their application to Python assumes faithful parsing, the specified cast binding, and the stated arithmetic semantics. The exact conversion theorem covers multiplicative units. Offset and logarithmic units, NumPy dispatch, mutation, exceptions, and general IEEE-754 equivalence are outside its scope. The shipped JIT does not invoke Lean.

## Build and check

From the repository root, run

```sh
cd lean
lake build
lake test
```

The pinned toolchain is Lean 4.35.0. The library uses the standard installation and has no external Lean package dependencies. The default build checks the library and the regression theorems.

To check the generated Python example as well, run this from the repository root with the project's Python environment active and Lake on the path.

```sh
PYTHONPATH=src python lean/tests/check_python.py
```

Import `UnitJit` to use the library. Source and target syntax are in [Syntax](UnitJit/Scalar/Syntax.lean), and canonical evaluation and inference are in [Semantics](UnitJit/Scalar/Semantics.lean). The principal declarations are in the namespace `UnitJit.Scalar`, with error bounds in `UnitJit.Scalar.Rounding`.
