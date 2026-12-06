# What Lean verifies in unit-jit

When unit-jit replaces a quantity with a number, does the generated code still compute what the original function asked for?

Lean proves that the supported scalar sums, products and counted loops preserve dimensions and values under exact arithmetic with multiplicative units. For floating-point calculations, the library gives error bounds under explicit rounding assumptions.

## Checking the complete direct-read plan

For `return speed.to(reg.km / reg.hour).magnitude`, an opt-in checker compares the prepared plan with the Python source. If the checker accepts and the registry stays stable during the call, the plan gives the same magnitude or conversion error as the backend. The proof assumes the Python bridge faithfully represents the running plan.

Run `lake build && lake test` in this directory. The [verification guide](Verification.md) gives the precise claims, their limits and instructions for checking a prepared function.
