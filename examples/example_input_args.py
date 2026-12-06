"""Pre-compilation with input_args.

For functions you own, input_args prepares the scalar or array specialization
during decoration. The body runs on the first real call. For imported functions
and explicit preparation of bound methods, see example_existing_code.py.
"""

import numpy as np
from pint import Quantity, UnitRegistry

from unit_jit import unit_jit

ureg: UnitRegistry = UnitRegistry()


@unit_jit(input_args=(ureg.m, ureg.s))
def velocity(d: Quantity, t: Quantity) -> Quantity:
    return d / t


@unit_jit(input_args=(np.array([1.0, 2.0, 3.0]) * ureg.m,))
def path_total(path: Quantity) -> Quantity:
    return np.sum(path)


if __name__ == "__main__":
    # Inference already ran during decoration; these calls go straight to the fast path.
    v = velocity(20 * ureg.m, 4 * ureg.s)
    print(f"velocity:   {v}")  # 5.0 m/s

    total = path_total(np.array([10.0, 20.0, 30.0]) * ureg.m)
    print(f"path total: {total}")  # 60.0 m
