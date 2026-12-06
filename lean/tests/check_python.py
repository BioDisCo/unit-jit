"""Validate scalar expressions emitted by the Python JIT against their source trees in Lean."""

import ast
import inspect
import math
import subprocess
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import cast

import libcst as cst
from direct_plan import check_prepared_read, execution_plan, source_read
from pint import Context, Quantity, UnitRegistry

from unit_jit import _cached_state, get_rewritten_source, prepare, trace_execution
from unit_jit._scope import UnitConversion


def twice_sum(a, b):
    return 2 * cast("Quantity", a + b)


registry = UnitRegistry()
# The binary64 constant emitted for this unit is exactly its mathematical scale.
registry.define("quarter_metre = 0.25 * meter")


def quarter_metres(a, b):
    return cast("Quantity", a + b).to(registry.quarter_metre).magnitude


def base_metres(a, b):
    return cast("Quantity", a + b).to_base_units().magnitude


def return_expression(source):
    match ast.parse(source).body:
        case [ast.FunctionDef(body=[ast.Return(value=expression)])]:
            return expression
    raise ValueError("expected a function with one return statement")


def lean_expression(node, *, source):
    """Encode the scalar test fragment. Only the source grammar admits casts."""
    match node:
        case ast.Name(id=name) if name in {"a", "b", "t", "dt"}:
            return f'(.var "{name}")'
        case ast.Constant(value=n) if type(n) is int and n >= 0:
            return f"(.lit {n})"
        case ast.BinOp(left=arg, op=ast.Div(), right=ast.Constant(value=scale)) if (
            not source and type(scale) in {int, float}
        ):
            q = Fraction(scale)
            return f"(.divBy {lean_expression(arg, source=False)} ({q.numerator}/{q.denominator}))"
        case ast.BinOp(left=left, op=ast.Add() | ast.Mult(), right=right):
            op = ".add" if isinstance(node.op, ast.Add) else ".mul"
            return (
                f"(.bin {op} {lean_expression(left, source=source)} "
                f"{lean_expression(right, source=source)})"
            )
        case ast.Call(
            func=ast.Name(id="cast"), args=[ast.Constant(value="Quantity"), arg], keywords=[]
        ) if source:
            return f"(.cast {lean_expression(arg, source=True)})"
    raise ValueError(f"outside the test fragment: {ast.dump(node)}")


def magnitude_read(node):
    """Decode only the source forms whose bindings and unit definitions this test supplies."""
    match node:
        case ast.Attribute(
            value=ast.Call(func=ast.Attribute(value=arg, attr=method), args=args, keywords=[]),
            attr="magnitude",
        ):
            match method, args:
                case "to_base_units", []:
                    return lean_expression(arg, source=True), ".base"
                case "to", [ast.Attribute(value=ast.Name(id="registry"), attr="quarter_metre")]:
                    return lean_expression(arg, source=True), "(.inUnit 1 ⟨1/4, by decide +kernel⟩)"
    raise ValueError(f"unsupported magnitude read: {ast.dump(node)}")


def check_read(func, args, expected):
    fast = prepare(func, *args)
    for inputs in [args, args[::-1]]:
        assert fast(*inputs) == func(*inputs) == expected
    receiver, read = magnitude_read(return_expression(inspect.getsource(func)))
    target = lean_expression(return_expression(get_rewritten_source(fast)), source=False)
    return f"""
example : validateMagnitude kinds {receiver} {read} {target} = true := by decide +kernel
example (ρ : String → StoredValue Int) (hρ : ∀ x, (ρ x).unit.kind = kinds x) :
    (Source.evalStored ρ {receiver}).bind (MagnitudeRead.read {read}) =
      some (MagnitudeTarget.eval (fun x => (ρ x).normalize.magnitude) {target}) :=
  validateMagnitude_sound kinds ρ hρ {receiver} {read} {target} (by decide +kernel)
"""


def in_kmh(speed):
    return speed.to(registry.km / registry.hour).magnitude


def in_acceleration_units(a):
    return a.to(+2.0 * registry.km / registry.hour**2).magnitude


def check_direct_plan():
    x = registry.Quantity(1.0, "m/s")
    fast = prepare(in_kmh, x)
    with trace_execution() as trace:
        assert fast(x) == in_kmh(x) == 3.6
    assert [call.path for call in trace.calls] == ["fast"]
    acceleration = registry.Quantity(1, "m/s**2")
    fast_accel = prepare(in_acceleration_units, acceleration)
    check_prepared_read(fast_accel)
    assert fast_accel(acceleration) == in_acceleration_units(acceleration)
    plan = _cached_state(fast)
    receiver, target = plan.input_conversion
    checks = f"""
namespace DirectSpeedTest
open UnitJit.Scalar.DirectPlan
private def original : Read := {source_read(in_kmh)}
private def emitted : Plan := {execution_plan(in_kmh, plan)}
example (b : Backend ι υ ρ α ε) [DecidableEq ι] (saved live : DirectPlan.Env ι)
    (args : DirectPlan.Env ρ) (arith : Arithmetic α) (other : DirectPlan.Env α) :
    dispatch original emitted b saved live args arith other = original.eval b live args :=
  dispatch_correct original emitted b saved live args arith other (by decide)
"""

    def changed_destination(code):
        return replace(
            plan,
            input_conversion=(receiver, replace(target, expression=cst.parse_expression(code))),
        )

    mutations = [
        changed_destination("registry.m / registry.s"),
        changed_destination("registry.hour / registry.km"),
        replace(plan, input_conversion=("other", target)),
        replace(plan, source="def in_kmh(speed): return other"),
        replace(
            plan,
            bindings=tuple(
                b
                for b in plan.bindings
                if not (
                    isinstance(b, UnitConversion)
                    and b.attribute is not None
                    and b.attribute[1] == "hour"
                )
            ),
        ),
        replace(plan, input_conversion=(receiver, replace(target, registries={}))),
    ]
    for mutation in mutations:
        encoded = execution_plan(in_kmh, mutation)
        checks += f"example : DirectPlan.validate original {encoded} = false := by decide\n"
    return checks + "end DirectSpeedTest\n"


def direct_cm(a):
    return a.to(registry.cm).magnitude


def canonical_cm(a):
    return cast("Quantity", a).to(registry.cm).magnitude


def rational(value):
    q = Fraction(value)
    return f"(({q.numerator} : Rat) / {q.denominator})"


def check_direct_reads():
    direct = prepare(direct_cm, 1 * registry.meter)
    body = lean_expression(return_expression(get_rewritten_source(direct)), source=False)
    for x in (7.0, math.nextafter(7.0, math.inf), -0.0):
        quantity = registry.Quantity(x, "cm")
        with trace_execution() as trace:
            actual = direct(quantity)
        (call,) = trace.calls
        assert call.path == "fast" and call.arguments["a"].hex() == x.hex()
        assert actual.hex() == direct_cm(quantity).hex() == x.hex()

    # The cast keeps this second receiver on the canonical arithmetic path.
    value = registry.Quantity(7.0, "mm")
    canonical = prepare(canonical_cm, value)
    with trace_execution() as trace:
        out = canonical(value)
    (call,) = trace.calls
    assert call.path == "fast"
    base = call.arguments["a"]
    match return_expression(get_rewritten_source(canonical)):
        case ast.BinOp(left=ast.Name(id="a"), op=ast.Div(), right=ast.Constant(value=k)):
            assert type(k) is float
        case node:
            raise AssertionError(f"expected a canonical conversion: {ast.dump(node)}")

    # Exact rational interpretations of the observed floats. Include rounding of the
    # millimetre scale in the boundary error, and half an ulp for each arithmetic operation.
    q = Fraction(7, 1000)
    e_base = 7 * abs(Fraction(0.001) - Fraction(1, 1000)) + Fraction(math.ulp(base)) / 2
    e_div = Fraction(math.ulp(out)) / 2
    reference = canonical_cm(value)
    e_pint = 7 * abs(Fraction(0.1) - Fraction(1, 10)) + Fraction(math.ulp(reference)) / 2
    return f"""
example (ar : Arithmetic α) (env : String → α) (convert : υ → υ → α → α)
    (same : ∀ u m, convert u u m = m) (u : υ) (x : α) :
    DirectRead.eval ar env "a" convert u u x {body} = x :=
  DirectRead.same_unit_exact ar env "a" convert same u x {body} (by decide)
private theorem canonical_cm_error : Rounding.Within {rational(out)} ({rational(q)} / (1/100))
    ({rational(e_div)} + ({rational(e_base)} / {rational(k)} +
      ({rational(q)} / {rational(k)} - {rational(q)} / (1/100)).abs)) :=
  Rounding.conversion_error (base := {rational(base)}) (by decide +kernel) (by decide +kernel)
    (by unfold Rounding.Within; decide +kernel) (by unfold Rounding.Within; decide +kernel)
example : Rounding.Within {rational(out)} {rational(reference)}
    (({rational(e_div)} + ({rational(e_base)} / {rational(k)} +
      ({rational(q)} / {rational(k)} - {rational(q)} / (1/100)).abs)) + {rational(e_pint)}) :=
  canonical_cm_error.between (by unfold Rounding.Within; decide +kernel)
"""


def strides(a):
    return cast("Quantity", a).to(registry.stride).magnitude


def check_cached_reads():
    registry.define("stride = 2 * meter")
    long = Context("long_stride")
    long.redefine("stride = 3 * meter")
    registry.add_context(long)
    distance = 6 * registry.meter

    def state(scale):
        return registry.context("long_stride") if scale == 3 else nullcontext()

    match return_expression(inspect.getsource(strides)):
        case ast.Attribute(
            value=ast.Call(
                func=ast.Attribute(value=receiver, attr="to"),
                args=[ast.Attribute(value=ast.Name(id="registry"), attr="stride")],
                keywords=[],
            ),
            attr="magnitude",
        ):
            source = lean_expression(receiver, source=True)
        case _:
            raise ValueError("expected an explicit stride magnitude")

    checks = """
open UnitJit.Scalar.CachedConversion
private def stride (n : Nat) (h : 0 < (n : Rat)) : Destination Int := ⟨1, "meter", n, h⟩
"""
    for saved in (2, 3):
        with state(saved):
            fast = prepare(strides, distance)
            target = lean_expression(return_expression(get_rewritten_source(fast)), source=False)
        old = f"(stride {saved} (by decide))"
        checks += f"""
example : CachedConversion.prepare kinds {source} {target} (some {old}) = some {old} := by
  decide +kernel
example (ρ : String → StoredValue Int) (hρ : ∀ x, (ρ x).unit.kind = kinds x)
    (now : String → Option (Destination Int)) :
    dispatch ρ {source} {target} {old} (now "stride") = evalCurrent {source} ρ (now "stride") :=
  dispatch_correct kinds ρ hρ {source} {target} "stride" (fun _ => some {old}) now {old}
    (by decide +kernel)
"""
        for current in (2, 3):
            with state(current), trace_execution() as trace:
                assert fast(distance) == strides(distance) == 6 / current
            (call,) = trace.calls
            assert call.function is strides and call.path in ("fast", "fallback")
            admitted = "true" if call.path == "fast" else "false"
            new = f"(stride {current} (by decide))"
            checks += f"example : canReuse {old} (some {new}) = {admitted} := by decide +kernel\n"
    return checks


def advance(t, dt, n):
    for _ in range(n):
        t += dt
    return t


def compound(t, dt, n):
    for _ in range(n):
        t *= dt
    return t


def assignment(node, *, source):
    match node:
        case ast.AugAssign(target=ast.Name(id=name), op=ast.Add() | ast.Mult(), value=value):
            op = ".add" if isinstance(node.op, ast.Add) else ".mul"
            rhs = f'(.bin {op} (.var "{name}") {lean_expression(value, source=source)})'
        case ast.Assign(targets=[ast.Name(id=name)], value=value):
            rhs = lean_expression(value, source=source)
        case _:
            raise ValueError(f"unsupported assignment: {ast.dump(node)}")
    if name not in {"t", "dt"}:
        raise ValueError(f"unexpected assignment target: {name}")
    return f'⟨"{name}", {rhs}⟩'


def loop_body(code, *, source):
    # Check the loop header and return too; the theorem uses the same count and output local.
    match ast.parse(code).body:
        case [
            ast.FunctionDef(
                body=[
                    ast.For(
                        target=ast.Name(id="_"),
                        iter=ast.Call(
                            func=ast.Name(id="range"), args=[ast.Name(id="n")], keywords=[]
                        ),
                        body=body,
                        orelse=[],
                    ),
                    ast.Return(value=ast.Name(id="t")),
                ]
            )
        ]:
            return "[" + ", ".join(assignment(stmt, source=source) for stmt in body) + "]"
    raise ValueError("expected a counted loop over range(n) followed by return t")


def check_loop():
    t = 2 * registry.second
    dt = 125 * registry.millisecond
    fast = prepare(advance, t, dt, 3)
    emitted = get_rewritten_source(fast)
    for count in (0, 1, 5):
        with trace_execution() as trace:
            result = fast(t, dt, count)
        assert [call.path for call in trace.calls if call.function is advance] == ["fast"]
        assert isinstance(result, Quantity)
        assert result.to("s").magnitude == advance(t, dt, count).to("s").magnitude == 2 + count / 8

    # A product of two times changes the kind of t, even if source and target agree syntactically.
    fallback = prepare(compound, t, dt, 2)
    with trace_execution() as trace:
        result = fallback(t, dt, 2)
    assert [call.path for call in trace.calls if call.function is compound] == ["fallback"]
    assert result == compound(t, dt, 2)

    original = loop_body(inspect.getsource(advance), source=True)
    target = loop_body(emitted, source=False)
    overwritten = assignment(ast.parse("t = dt").body[0], source=False)
    product = inspect.getsource(compound)
    return f"""
open UnitJit.Scalar.Loop
private def times : Env (Kind Int) := fun x =>
  if x = "t" ∨ x = "dt" then .quantity 1 else .plain
private def advanceSource : List (Assignment Source) := {original}
private def advanceTarget : List (Assignment Target) := {target}
example (ρ : Env (StoredValue Int)) (μ : Env Rat) (hm : Matches times ρ μ) (n : Nat) :
    ∃ σ, runSource advanceSource ρ n = some σ ∧ Matches times σ (runTarget advanceTarget μ n) :=
  validateLoop_sound (by decide : validateLoop times advanceSource advanceTarget = true) hm n
example : validateLoop times advanceSource [{overwritten}] = false := by decide
example : validateLoop times {loop_body(product, source=True)}
    {loop_body(product, source=False)} = false := by decide
"""


def main():
    metres = 1 * registry.meter
    centimetres = 25 * registry.centimeter
    fast = prepare(twice_sum, metres, centimetres)
    for args in [(metres, centimetres), (centimetres, metres)]:
        expected = twice_sum(*args).to("meter").magnitude
        assert fast(*args).to("meter").magnitude == expected == 2.5
    original = return_expression(inspect.getsource(twice_sum))
    emitted = return_expression(get_rewritten_source(fast))
    regrouped = ast.parse("2 * a + b", mode="eval").body
    checks = f"""
import UnitJit
open UnitJit.Scalar
private def kinds : String → Kind Int := fun _ => .quantity 1
private def src : Source := {lean_expression(original, source=True)}
private def emitted : Target := {lean_expression(emitted, source=False)}
example : validate kinds src emitted =
    some (.quantity 1) := by decide
example (ρ : String → StoredValue Int) (hρ : ∀ x, (ρ x).unit.kind = kinds x) :
    (src.evalStored ρ).map StoredValue.normalize =
      some ⟨.quantity 1, emitted.eval rationalArithmetic (fun x => (ρ x).normalize.magnitude)⟩ :=
  validate_normalized_sound kinds ρ hρ src emitted (.quantity 1) (by decide)
example : validate kinds src {lean_expression(regrouped, source=False)} =
    none := by decide
"""
    checks += check_read(quarter_metres, (metres, centimetres), 5)
    checks += check_read(base_metres, (metres, centimetres), 1.25)
    checks += check_loop()
    checks += check_cached_reads()
    checks += check_direct_reads()
    checks += check_direct_plan()
    subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=checks,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )


if __name__ == "__main__":
    main()
