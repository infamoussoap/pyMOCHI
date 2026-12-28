"""Recompute the paper tables from saved chains, maximizers and forecasts.

Run with Python and NumPy. Each field has equal weight in the reported means.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "python"))

from step6_sampler import act
from step6_theory import DEG, FW, FY, LAM, WT, Y
from step6_theory import basis_matrices, energy, problem
from start_fields import blob_field
from zeitlin import Zeitlin


METRICS = ("kurt_fixed64", "kurt_fixed32", "share_l2")
CHECKS = ("constraint_error", "enstrophy_drift")


def _plan(n, field):
    # The N=96 follow-ups have their own indices after the shorter runs.
    if field == 15:
        return (range(5, 9) if n == 96 else range(4)), 28000, 5000

    if field == 11 or (n == 128 and field == 4):
        return (range(1, 3) if n == 96 else range(2)), 7000, 500

    return range(1), 3000, 500


def _initial_fields():
    # Degree 20 fits in dimension 24. The harmonic coefficients are isometric.
    z = Zeitlin(24)
    basis = basis_matrices(z)
    rows = []

    for field in range(1, 17):
        W = blob_field(z, 3000 + field)
        w = np.einsum("kij,ji->k", basis, W).real / z.N
        values = Y @ w
        _, levels, target = problem(128, field)

        np.testing.assert_allclose(w[DEG == 1], 0, atol=1e-10)
        np.testing.assert_allclose(energy(w), target, rtol=1e-9)
        np.testing.assert_allclose(WT @ values ** 2, 1, atol=1e-10)
        np.testing.assert_allclose(np.mean(levels ** 2), 1, atol=1e-10)

        skew = WT @ values ** 3
        rows.append([field, target, skew, np.mean(levels ** 3)])

    with (PAPER / "initial_fields.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["field", "energy", "third_moment", "third_N128"])
        writer.writerows(rows)


def _chain(path, n, moves, burn):
    with np.load(path) as data:
        log = dict(pair.split("=") for pair in data["log"].item().split())
        coef = data["coef"]
        traces = [data[key] for key in METRICS + CHECKS]

    if int(log["N"]) != n or int(log["traj"]) != moves:
        raise ValueError(f"Inconsistent run metadata in {path}")

    if coef.shape != (moves // 10, 288) or not np.isfinite(coef).all():
        raise ValueError(f"Invalid harmonic coefficients in {path}")

    if any(v.shape != (moves,) or not np.isfinite(v).all() for v in traces):
        raise ValueError(f"Invalid time series in {path}")

    rate = float(log["accept"])
    failed = int(log["solve_fail"]) + int(log["reverse_fail"])
    errors = [np.max(np.abs(v)) for v in traces[-2:]]

    if failed or not 0 < rate <= 1 or max(errors) > 1e-9:
        raise ValueError(f"Check sampler diagnostics in {path}")

    x = np.stack(traces[:3])[:, burn:]
    variance = [v.var() * act(v) / len(v) for v in x]
    return x.mean(axis=1), variance, (rate, *errors)


def _maximizer(field, model, target):
    folder = RESULTS / "step6" / "theory"
    candidates = []

    for k in range(8 if field == 15 else 4):
        path = folder / f"{model}_N96_seed{field}_start{k}.json"
        states = json.loads(path.read_text())["found"]
        candidates.extend(s for s in states if s["rising"] == 0)

    best = max(candidates, key=lambda s: s["S"])
    w = np.array(best["w"])

    if w.shape != (440,) or not np.isfinite(w).all():
        raise ValueError(f"Invalid solution for {model}, field {field}")

    np.testing.assert_allclose(energy(w), target, rtol=1e-6)
    np.testing.assert_allclose(w[DEG == 1], 0, atol=1e-7)

    values = []
    for scale in (64, 32):
        smooth = FY @ (w * np.exp(-LAM / scale))
        values.append((FW @ smooth ** 4) / (FW @ smooth ** 2) ** 2)

    values.append((w[DEG == 2] ** 2).sum() / (12 * energy(w)))
    saved = [best["kurt_mean"], best["share2"]]
    np.testing.assert_allclose(values[::2], saved, rtol=1e-9)
    return values


def _compare(n, forecasts):
    folder = RESULTS / ("step6" if n == 96 else "step7")
    metrics = METRICS if n == 96 else METRICS[:1]
    rows, checks = [], []

    for field in range(1, 17):
        runs, moves, burn = _plan(n, field)
        means, variances = [], []

        for pattern in ("l2oblate", "l2prolate"):
            for k in runs:
                path = folder / f"B_N{n}_seed{field}_{pattern}_{k}.npz"
                mean, variance, check = _chain(path, n, moves, burn)
                means.append(mean)
                variances.append(variance)
                checks.append(check)

        sample = np.mean(means, axis=0)
        se = np.sqrt(np.sum(variances, axis=0)) / len(means)

        if n == 96:
            target = problem(n, field)[2]
            matrix = _maximizer(field, "matrix", target)
            mrs = _maximizer(field, "mrs", target)
        else:
            matrix, mrs = forecasts[field - 1, 1:].reshape(2, 1)

        for i, name in enumerate(metrics):
            values = [sample[i], se[i], matrix[i], mrs[i]]
            errors = [abs(v - sample[i]) for v in values[2:]]
            rows.append([n, field, name, len(means), moves, burn,
                         *values, *errors])

    rates, residuals, drift = np.array(checks).T
    print(f"N = {n}, {len(checks)} chains, acceptance "
          f"{rates.min():.3f} to {rates.max():.3f}, maximum constraint "
          f"error {residuals.max():.2g}, enstrophy drift {drift.max():.2g}")

    for name in metrics:
        data = np.array([r[-6:] for r in rows if r[2] == name])
        sample, _, matrix, mrs, err_matrix, err_mrs = data.mean(axis=0)
        wins = np.sum(data[:, -2] < data[:, -1])
        print(f"  {name:12s}  HMC {sample:.6f}  matrix {matrix:.6f} "
              f" MRS {mrs:.6f}  MAEs {err_matrix:.6f}, {err_mrs:.6f}"
              f"  matrix closer in {wins}/16 fields")

    return rows


def main():
    path = ROOT / "cloud" / "step7_prediction.csv"
    forecasts = np.loadtxt(path, delimiter=",", skiprows=1)
    if forecasts.shape != (16, 3) or not np.isfinite(forecasts).all():
        raise ValueError("Expected both predictions for each of 16 fields")

    np.testing.assert_array_equal(forecasts[:, 0], np.arange(1, 17))
    _initial_fields()
    rows = _compare(96, forecasts) + _compare(128, forecasts)

    with (PAPER / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["N", "field", "metric", "chains", "moves_per_chain",
                         "burn_in_per_chain", "hmc_mean", "hmc_mcse", "matrix",
                         "mrs", "matrix_absolute_error", "mrs_absolute_error"])
        for row in rows:
            writer.writerow(row[:6] + [f"{v:.10f}" for v in row[6:]])


if __name__ == "__main__":
    main()
