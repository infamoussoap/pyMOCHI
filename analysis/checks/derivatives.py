"""Check pressure derivatives used in the spectral Newton iteration."""

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["LMAX"] = "20"
sys.path.insert(0, str(HERE.parents[1] / "python"))

import step6_theory as solver


def check_matrix(size, h, f):
    z, levels, _ = solver.problem(size, 15)
    model = solver.Matrix(z, levels)
    model.bits = {32: 1000, 64: 1550, 96: 2300}[size]
    _, w, C = model(h)
    action = C @ f
    norm = np.linalg.norm
    errors = []

    for step in (1e-3, 1e-4, 1e-5, 1e-6):
        plus, wp, _ = model(h + step * f, hess=False)
        minus, wm, _ = model(h - step * f, hess=False)
        grad_error = abs((plus - minus) / (2 * step) - w @ f)
        diff = (wp - wm) / (2 * step)
        hess_error = norm(diff - action) / norm(action)
        errors.append((grad_error, hess_error))
        print(size, step, grad_error, hess_error, flush=True)

    return errors


if __name__ == "__main__":
    h = solver.pattern(1, 1.0)
    h /= np.linalg.norm(h)
    f = np.random.default_rng(15).normal(size=len(h))
    f /= np.linalg.norm(f)

    print("N step abs_gradient_error rel_hessian_error")
    for size in (32, 64, 96):
        check_matrix(size, h, f)
