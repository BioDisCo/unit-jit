"""Generate float code from the expression replacements approved during inference."""

import libcst as cst

from ._scope import ConversionTarget


class FunctionSource(cst.CSTTransformer):
    def __init__(self, tree: cst.Module) -> None:
        self.tree = tree
        self.replacements: dict[cst.BaseExpression, cst.BaseExpression] = {}
        self.requires_rewrite = False
        self.input_conversion: tuple[str, ConversionTarget] | None = None

    def returns_only(self, expression: cst.BaseExpression) -> bool:
        """True for a function whose sole executable statement returns this node."""
        definition = self.tree.body[0]
        if not isinstance(definition, cst.FunctionDef):
            return False
        suite = definition.body
        if isinstance(suite, cst.SimpleStatementSuite):
            statements = list(suite.body)
        else:
            if not all(isinstance(line, cst.SimpleStatementLine) for line in suite.body):
                return False
            statements = [stmt for line in suite.body for stmt in line.body]
        if definition.get_docstring() is not None:
            statements = statements[1:]
        return (
            len(statements) == 1
            and isinstance(statements[0], cst.Return)
            and statements[0].value is expression
        )

    def replace(self, node, expression, *, parenthesize=False, optional=False):
        # Children have already been inferred. Incorporate their edits before
        # recording the parent, including when a cast returns a whole expression.
        value = expression.visit(self)
        if parenthesize:
            value = value.with_changes(
                lpar=[cst.LeftParen(), *value.lpar], rpar=[*value.rpar, cst.RightParen()]
            )
        self.replacements[node] = value
        if not optional:
            self.requires_rewrite = True

    def on_leave(self, original_node, updated_node):
        return self.replacements.get(original_node, updated_node)

    def render(self) -> str:
        # The boundary binds all defaults. Evaluating defaults or annotations
        # again in the generated definition could repeat user-visible effects.
        definition = self.tree.body[0]
        if not isinstance(definition, cst.FunctionDef):
            raise ValueError("expected a function definition")

        def parameter(param):
            return param.with_changes(
                default=None, equal=cst.MaybeSentinel.DEFAULT, annotation=None
            )

        params = definition.params
        definition = definition.with_changes(
            returns=None,
            params=params.with_changes(
                params=[parameter(p) for p in params.params],
                posonly_params=[parameter(p) for p in params.posonly_params],
                kwonly_params=[parameter(p) for p in params.kwonly_params],
                star_arg=parameter(params.star_arg)
                if isinstance(params.star_arg, cst.Param)
                else params.star_arg,
                star_kwarg=parameter(params.star_kwarg) if params.star_kwarg else None,
            ),
        )
        return self.tree.with_changes(body=[definition]).visit(self).code
