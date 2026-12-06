"""Encode the original read and the executable boundary of an actual unit-jit plan."""

import ast
import inspect
import json
import struct
import subprocess
import textwrap
from pathlib import Path

import libcst as cst

from unit_jit import _cached_state, _Plan
from unit_jit._admission import jit_wrappers
from unit_jit._inferrer import _Binding
from unit_jit._scope import UnitConversion


def string(value):
    return json.dumps(value, ensure_ascii=False)


def unit_ref(registry, symbol):
    return f"⟨{string(registry)}, {string(symbol)}⟩"


def destination(node):
    match node:
        case ast.Attribute(value=ast.Name(id=registry), attr=symbol):
            return f"(.unit {unit_ref(registry, symbol)})"
        case ast.Constant(value=n) if type(n) is int and n >= 0:
            return f"(.lit (.integer {n}))"
        case ast.Constant(value=f) if type(f) is float:
            bits = int.from_bytes(struct.pack(">d", f), "big")
            return f"(.lit (.binary64 {bits}))"
        case ast.UnaryOp(op=op, operand=a):
            sign = {ast.UAdd: "plus", ast.USub: "minus"}[type(op)]
            return f"(.unary .{sign} {destination(a)})"
        case ast.BinOp(left=a, op=op, right=b):
            operation = {ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}[type(op)]
            return f"(.binary .{operation} {destination(a)} {destination(b)})"
    raise ValueError(f"unsupported unit expression: {ast.dump(node)}")


def sole_return(code):
    match ast.parse(textwrap.dedent(code)).body:
        case [ast.FunctionDef(body=body) as definition]:
            if ast.get_docstring(definition) is not None:
                body = body[1:]
            match body:
                case [ast.Return(value=value)]:
                    return value
    raise ValueError("expected one return statement")


def source_read(function):
    match sole_return(inspect.getsource(function)):
        case ast.Attribute(
            value=ast.Call(
                func=ast.Attribute(value=ast.Name(id=name), attr="to"), args=[unit], keywords=[]
            ),
            attr="magnitude",
        ):
            return f"⟨{string(name)}, {destination(unit)}⟩"
    raise ValueError("expected a direct scalar read")


def execution_plan(function, plan):
    name, target = plan.input_conversion
    unit_code = cst.Module([]).code_for_node(target.expression)
    read = f"⟨{string(name)}, {destination(ast.parse(unit_code, mode='eval').body)}⟩"
    match sole_return(plan.source):
        case ast.Name(id=output):
            body = f"(.var {string(output)})"
        case _:
            raise ValueError("expected a generated return of one variable")

    # Count a qualified name only when both the global binding and the unit
    # attribute are guarded on the very registry used by the executable target.
    guards = set()
    for alias, registry in target.registries.items():
        if not any(
            isinstance(b, _Binding)
            and b.owner is function.__globals__
            and b.name == alias
            and b.value is registry
            for b in plan.bindings
        ):
            continue
        for b in plan.bindings:
            if isinstance(b, UnitConversion) and b.attribute is not None:
                owner, symbol = b.attribute
                if owner is registry:
                    guards.add((alias, symbol))
    refs = ", ".join(unit_ref(*key) for key in sorted(guards))
    return f"⟨{read}, {body}, [{refs}]⟩"


def check_prepared_read(prepared):
    """Raise if the actual direct-read plan cannot be certified against its Python source.

    Run lake build in lean/ first. This opt-in check runs outside the application hot path.
    """
    plan = _cached_state(prepared)
    if not isinstance(plan, _Plan) or plan.input_conversion is None:
        raise ValueError("expected a prepared direct scalar conversion")
    wrapper = prepared.__func__ if inspect.ismethod(prepared) else prepared
    original = jit_wrappers[wrapper].original
    check = f"""
import UnitJit
open UnitJit.Scalar.DirectPlan
private def sourceRead : Read := {source_read(original)}
private def actualPlan : Plan := {execution_plan(original, plan)}
example : validate sourceRead actualPlan = true := by decide
"""
    subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=check,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
