# What Lean verifies in unit-jit

When unit-jit replaces a quantity with a number, does the generated code still compute what the original function asked for?

Lean proves that the supported scalar sums, products and counted loops preserve dimensions and values under exact arithmetic with multiplicative units. For floating-point calculations, the library gives error bounds under explicit rounding assumptions.

## Proofs about the Python implementation

Lean reads two unit-inference rules directly from [`_calls.py`](../src/unit_jit/_calls.py) with the [shared Python semantics](https://github.com/BioDisCo/language-semantics/tree/539a1337529d0e239ff382698987337b2b4bc586/python-lean). For every argument list, `_p` preserves the first argument’s unit, or returns `PLAIN` for an empty list. With two or more arguments, `_mul2` passes the first two units in order to `_unit_mul` and propagates its result. With fewer arguments, it uses `_p`. The latter proof assumes the supplied behavior of `_unit_mul`. Lake tracks the Python file so editing either function rechecks its theorem. [Source proofs](UnitJitSource/CallRules.lean)

## Checking the complete direct-read plan

For `return speed.to(reg.km / reg.hour).magnitude`, an opt-in checker compares the prepared plan with the Python source. If the checker accepts and the registry stays stable during the call, the plan gives the same magnitude or conversion error as the backend. The proof assumes the Python bridge faithfully represents the running plan.

Run `lake build && lake test` in this directory. The [verification guide](Verification.md) gives the precise claims, their limits and instructions for checking a prepared function.
