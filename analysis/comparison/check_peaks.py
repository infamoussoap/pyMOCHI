"""Sensitivity check for extrema and energy spectra at N=96 and 128.

Use the longest chains in verify_results.py. Remove the first 500 moves
except for field 15 at N=128, where 5,000 are removed. Evaluate the saved
theory predictions in their original orientation without aligning to samples.

The grid columns give extrema on a 48 by 96 grid. The peak and minimum
columns refine each extremum by one Newton step. TV compares unfiltered
energy shares using the full energy of each field. All fields retain
degrees 1 through 16, with a residual bin in the energy spectra.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BEYOND = ROOT / "results" / "beyond_kurtosis"
sys.path.insert(0, str(ROOT / "python"))

from verify_results import _plan
from step6_theory import FW, FX, FY, energy, fine, harmonics
from step6_theory import LAM as FULL_LAM


LMAX = 16
Y, DEG = fine(LMAX)
LAM = DEG * (DEG + 1)
FILTER = np.exp(-LAM / 64)
BINS = np.arange(2, LMAX + 1)
WEIGHTS = (DEG[:, None] == BINS) / (2 * LAM[:, None])
MODELS = ("matrix", "mrs")
METRICS = ("peak", "minimum", "grid_peak", "grid_minimum", "residual")


def _basis(points):
    z = np.clip(points[:, 2], -1, 1)
    phi = np.arctan2(points[:, 1], points[:, 0])
    return harmonics(z, phi, LMAX)[0]


def _normalize(points):
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _derivatives():
    # Evaluate tangent derivatives once at all 48 x 96 grid points.
    u = _normalize(np.cross([0, 0, 1], FX))
    v = np.cross(FX, u)
    h = 1e-4

    def differences(direction):
        a = _basis(_normalize(FX + h * direction))
        b = _basis(_normalize(FX - h * direction))
        return (a - b) / (2 * h), (a + b - 2 * Y) / h ** 2

    dx, xx = differences(u)
    dy, yy = differences(v)
    xy = (differences(u + v)[1] - xx - yy) / 2
    return u, v, (dx, dy, xx, xy, yy)


def _refine(w, index, derivatives):
    """Try a tangent-plane Newton step and evaluate the actual field."""
    u, v, basis = derivatives
    dx, dy, xx, xy, yy = [np.einsum("ij,ij->i", w, a[index]) for a in basis]
    determinant = xx * yy - xy ** 2
    safe = np.where(determinant > 1e-10, determinant, np.inf)
    x = (xy * dy - yy * dx) / safe
    y = (xy * dx - xx * dy) / safe

    step = x[:, None] * u[index] + y[:, None] * v[index]
    step /= np.maximum(1, np.hypot(x, y)[:, None] / 0.07)
    points = _normalize(FX[index] + step)
    return np.einsum("ij,ij->i", w, _basis(points))


def _extrema(coef, derivatives):
    values = []
    for start in range(0, len(coef), 1024):
        w = coef[start:start + 1024] * FILTER
        grid = w @ Y.T
        i, j = grid.argmax(axis=1), grid.argmin(axis=1)
        a, b = grid[np.arange(len(w)), i], grid[np.arange(len(w)), j]
        peak = np.maximum(a, _refine(w, i, derivatives))
        low = np.minimum(b, _refine(w, j, derivatives))
        values.append(np.stack((peak, low, a, b), axis=1))

    return np.vstack(values).mean(axis=0)


def _shares(coef, target):
    # Square before averaging. Bin all energy above the common cutoff.
    shares = (coef ** 2).mean(axis=0) @ WEIGHTS / target
    tail = 1 - shares.sum()
    if tail < -1e-7 or not np.isfinite(tail):
        raise ValueError(f"Invalid residual energy share {tail}")

    return np.r_[shares, tail]


def _samples(n, field, target):
    folder = ROOT / "results" / ("step6" if n == 96 else "step7")
    runs, moves, _ = _plan(n, field)
    burn = 5000 if (n, field) == (128, 15) else 500
    chains = []

    for pattern in ("l2oblate", "l2prolate"):
        for k in runs:
            name = f"B_N{n}_seed{field}_{pattern}_{k}.npz"
            with np.load(folder / name) as data:
                coef = data["coef"].astype(float)
                recorded = data["share_l2"][9::10]

            if coef.shape != (moves // 10, len(DEG)):
                raise ValueError(f"Unexpected coefficient count in {name}")

            if not np.isfinite(coef).all():
                raise ValueError(f"Invalid coefficients in {name}")

            share2 = (coef[:, DEG == 2] ** 2).sum(axis=1) / (12 * target)
            np.testing.assert_allclose(share2, recorded, atol=2e-7, rtol=0)
            chains.append(coef[burn // 10:])

    return np.vstack(chains), len(chains), burn


def _predictions(forecasts):
    data = json.loads((BEYOND / "theory_flows.json").read_text())
    predictions = {}
    for state in data["flows"]:
        n, field, model = state["N"], state["field"], state["theory"]
        if n not in (96, 128):
            continue

        key = n, field, model
        w = np.array(state["w"])
        if key in predictions or w.shape != (440,) or not np.isfinite(w).all():
            raise ValueError(f"Duplicate or invalid solution for {key}")

        # Forecasts were recorded at degree 20 before the common cutoff.
        np.testing.assert_allclose(w[:3], 0, atol=1e-7)
        f = FY @ (w * np.exp(-FULL_LAM / 64))
        kappa = (FW @ f ** 4) / (FW @ f ** 2) ** 2
        np.testing.assert_allclose(kappa, state["kurtosis_deg20"], rtol=1e-9)
        if n == 128:
            forecast = forecasts[field - 1, 1 + MODELS.index(model)]
            if round(kappa, 3) != forecast:
                raise ValueError(f"Forecast mismatch for {key}")

        predictions[key] = w

    if len(predictions) != 64:
        raise ValueError("Expected 16 fields per model and resolution")

    return predictions


def _row(n, field, target, predictions, derivatives):
    obs, count, burn = _samples(n, field, target)
    row = dict(N=n, field=field, chains=count, burn=burn, records=len(obs))
    observed = _shares(obs, target)
    extrema = _extrema(obs, derivatives)
    row.update(zip((f"hmc_{k}" for k in METRICS), [*extrema, observed[-1]]))

    for model in MODELS:
        w = predictions[n, field, model]
        np.testing.assert_allclose(energy(w), target, rtol=1e-6, atol=0)
        coef = w[None, :len(DEG)]
        shares = _shares(coef, energy(w))
        peaks = _extrema(coef, derivatives)
        names = [f"{model}_{k}" for k in METRICS]
        row.update(zip(names, [*peaks, shares[-1]]))
        row[f"{model}_tv"] = np.abs(shares - observed).sum() / 2

    return row


def _summary(n, rows):
    matched = [r for r in rows if r["N"] == n]
    records = sum(r["records"] for r in matched)
    print(f"N={n} matched fields {len(matched)}/16, {records} snapshots")

    for name in (*METRICS, "tv"):
        errors = np.array([[r[m + "_" + name] for r in matched]
                           for m in MODELS])
        if name != "tv":
            target = np.array([r["hmc_" + name] for r in matched])
            if name == "residual":
                print(f"Energy above degree 16, HMC {target.mean():.6f}, "
                      f"matrix {errors[0].mean():.6f}, "
                      f"MRS {errors[1].mean():.6f}")
                continue

            errors = np.abs(errors - target)
            print(f"{name:14s} HMC {target.mean():.6f}", end=" ")
        else:
            print("Energy TV", end=" ")

        wins = np.count_nonzero(errors[0] < errors[1])
        print(f"matrix {errors[0].mean():.6f} MRS {errors[1].mean():.6f} "
              f"wins {wins}")


def main():
    path = ROOT / "cloud" / "step7_prediction.csv"
    forecasts = np.loadtxt(path, skiprows=1, delimiter=",")
    initial = np.loadtxt(HERE / "initial_fields.csv", skiprows=1,
                         delimiter=",")
    for a in (initial, forecasts):
        np.testing.assert_array_equal(a[:, 0], np.arange(1, 17))

    predictions = _predictions(forecasts)
    derivatives = _derivatives()
    rows = []
    for n in (96, 128):
        for field in range(1, 17):
            target = initial[field - 1, 1]
            rows.append(_row(n, field, target, predictions, derivatives))

        _summary(n, rows)

    headers = ["N", "field", "chains", "burn", "records"]
    headers += [f"hmc_{name}" for name in METRICS]
    headers += [f"{m}_{name}" for m in MODELS for name in (*METRICS, "tv")]
    with (HERE / "peak_check.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers,
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, np.floating)
                             else v for k, v in row.items()})


if __name__ == "__main__":
    main()
