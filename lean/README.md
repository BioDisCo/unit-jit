# What Lean verifies in unit-jit

When unit-jit replaces a quantity with a number, does the generated code still compute what the original function asked for?

Lean proves that the supported scalar sums, products and counted loops preserve dimensions and values under exact arithmetic with multiplicative units. For floating-point calculations, the library gives error bounds under explicit rounding assumptions.

## Proofs about the Python implementation

Lean reads `_p`, `_mul2`, `_unit_mul` and `_unit_div` directly from the production Python files. For every scalar operand (plain, unknown, or a known unit), multiplication and division preserve the plain-operand rules and return unknown when an operand is unknown or a modeled backend operation raises an ordinary exception. `_p` preserves the first argument or returns `PLAIN` for an empty list. With at least two arguments, `_mul2` calls the extracted multiplication helper on the first two in source order. Otherwise it uses `_p`. [Call rules](UnitJitSource/CallRules.lean) · [Unit algebra](UnitJitSource/UnitAlgebra.lean)

For known results, the exponent of each base dimension is the sum of the operand exponents for multiplication and their ordered difference for division. In particular, a plain numerator negates the denominator’s exponents. The proof covers arbitrary rational exponents and assumes the stated dimension laws for successful backend operations, including registry construction and conversion to base units. This theorem concerns inferred units. It makes no precision claim about numerical magnitudes. [Pinned Python fragment](https://github.com/BioDisCo/language-semantics/tree/python-lean-v0.2.0/python-lean)

For floor division and remainder, Lean checks the Python admission rule for every pair of abstract operand identities. The rule admits stripped arithmetic only when both operands are plain. Backend comparisons cover `//`, `%` and their in-place forms on quantities. [Admission rule](UnitJitSource/QuotientAdmission.lean) · [Regression tests](../tests/test_operator_and_method_guards.py)

For comparison chains, Lean reads the admission loop in `_UnitInferrer._comparison_unit`. For any finite chain and any partial operand classifier, the loop returns `PLAIN` exactly when the classifier returns `PLAIN` for the left operand and every following operand. Identity comparisons have a separate fallback guard. The regression uses adjacent binary64 magnitudes in centimetres that round to the same value in metres. [Comparison proof](UnitJitSource/ComparisonAdmission.lean) · [Regression tests](../tests/test_operator_and_method_guards.py)

## Checking the complete direct-read plan

For `return speed.to(reg.km / reg.hour).magnitude`, an opt-in checker compares the prepared plan with the Python source. If the checker accepts and the registry stays stable during the call, the plan gives the same magnitude or conversion error as the backend. The proof assumes the Python bridge faithfully represents the running plan.

Run `lake build && lake test` in this directory. The [verification guide](Verification.md) gives the precise claims, their limits and instructions for checking a prepared function.
