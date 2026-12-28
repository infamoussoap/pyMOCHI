"""Reproduce the fixed-smoothing kurtosis series from saved results.

Run after verify_results.py. The two N=96 estimates use different chains.
The Monte Carlo errors condition on the same 16 fields at every size.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STEP3 = ROOT / "results" / "step3"
SOLVES = ROOT / "results" / "step6" / "theory"
sys.path.insert(0, str(ROOT / "python"))

from start_fields import blob_field
from step6_sampler import act
from step6_theory import DEG, FW, FY, LAM, energy
from zeitlin import Zeitlin


METRIC = "kurt_fixed64"
FIELDS = range(1, 17)
BASELINE = 2.717  # GAP96 in python/step7_sampler.py


def _logs():
    logs = {}
    for filename in ("run3_helper.log", "priority_B_N48.log"):
        for line in (STEP3 / filename).read_text().splitlines():
            if not line.startswith("B_N") or "traj=" not in line:
                continue

            key, info, _ = line.split(" | ")
            if key in logs:
                raise ValueError(f"Duplicate chain log for {key}")

            logs[key] = dict(pair.split("=") for pair in info.split())

    return logs


def _check_starts(z, field, prefix):
    n = z.N
    initial = np.fromfile(STEP3 / f"{prefix}_start.bin", complex)
    final = np.fromfile(STEP3 / f"{prefix}_flow_final.bin", complex)
    initial, final = initial.reshape(n, n), final.reshape(n, n)
    np.testing.assert_allclose(initial, blob_field(z, 3000 + field),
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.linalg.eigvalsh(initial),
                               np.linalg.eigvalsh(final), rtol=0, atol=1e-9)


def _chain(n, key, log):
    if int(log["N"]) != n or int(log["traj"]) != 3000:
        raise ValueError(f"Incorrect size or chain length for {key}")

    # Step 3 discarded 2,000 tuning moves before writing each CSV.
    path = STEP3 / f"{key}.csv"
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    with path.open() as source:
        columns = next(csv.reader(source))

    if not np.isfinite(data).all() or data.shape != (3000, len(columns)):
        raise ValueError(f"Invalid trajectory data in {path}")

    np.testing.assert_array_equal(data[:, columns.index("traj")],
                                  np.arange(1, 3001))
    for name in ("constraint_error", "enstrophy_drift"):
        if np.max(np.abs(data[:, columns.index(name)])) > 1e-9:
            raise ValueError(f"Large {name} in {path}")

    x = data[:, columns.index(METRIC)]
    return x.mean(), x.var() * act(x) / len(x)


def _early_samples(n, logs):
    z, samples = Zeitlin(n), []
    for field in FIELDS:
        prefix = f"B_N{n}_seed{field}"
        _check_starts(z, field, prefix)
        keys = [f"{prefix}_eq{k}" for k in (0, 1)]
        pairs = [_chain(n, key, logs[key]) for key in keys]
        means, variances = np.array(pairs).T
        samples.append([means.mean(), np.sqrt(variances.sum()) / 2])

    return np.array(samples)


def _comparison(n):
    with (HERE / "comparison.csv").open() as source:
        rows = [r for r in csv.DictReader(source)
                if int(r["N"]) == n and r["metric"] == METRIC]

    rows.sort(key=lambda r: int(r["field"]))
    if [int(r["field"]) for r in rows] != list(FIELDS):
        raise ValueError(f"Incorrect field set for N={n}")

    names = ("hmc_mean", "hmc_mcse", "matrix", "mrs")
    values = np.array([[float(r[k]) for k in names] for r in rows])
    if not np.isfinite(values).all() or (values[:, 1] <= 0).any():
        raise ValueError(f"Invalid comparison data for N={n}")

    return values


def _maxima(n, model, target):
    # Deduplicate repeated visits using the entropy tolerance of step 6.
    found = []
    for k in range(8):
        path = SOLVES / f"{model}_N{n}_seed15_start{k}.json"
        found.extend(s for s in json.loads(path.read_text())["found"]
                     if s["rising"] == 0)

    scores, values = [], []
    for state in sorted(found, key=lambda s: -s["S"]):
        if any(abs(state["S"] - score) < 0.02 for score in scores):
            continue

        w = np.array(state["w"])
        np.testing.assert_allclose(w[DEG == 1], 0, atol=1e-7)
        np.testing.assert_allclose(energy(w), target, rtol=1e-6)
        f = FY @ (w * np.exp(-LAM / 64))
        kappa = (FW @ f ** 4) / (FW @ f ** 2) ** 2
        np.testing.assert_allclose(kappa, state["kurt_mean"], rtol=1e-9)
        scores.append(state["S"])
        values.append(kappa)

    return values


def _field15(n):
    if n == 32:
        return [None, None, None]

    z = Zeitlin(n)
    target = z.energy(blob_field(z, 3015))
    matrix = _maxima(n, "matrix", target)
    mrs = _maxima(n, "mrs", target)
    if len(matrix) != (2 if n == 96 else 1) or len(mrs) != 1:
        raise ValueError(f"Unexpected number of maxima for N={n}")

    return [matrix[0], mrs[0], matrix[1] if n == 96 else None]


def _write(name, headers, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(headers)
        for row in rows:
            writer.writerow([f"{v:.10f}" if isinstance(v, (float, np.floating))
                             else v for v in row])


def main():
    logs = _logs()
    series, case = [], []
    for n in (32, 48, 64, 96, 128):
        predictions = _field15(n)
        estimates = {}
        if n <= 96:
            estimates[3] = _early_samples(n, logs)

        if n >= 96:
            comparison = _comparison(n)
            estimates[6 if n == 96 else 7] = comparison[:, :2]
            np.testing.assert_allclose(predictions[:2], comparison[14, 2:],
                                       atol=5e-4 if n == 128 else 1e-9,
                                       rtol=0)

        if n == 96:
            gap = (estimates[3][:, 0] - comparison[:, 3]).mean()
            np.testing.assert_allclose(gap, BASELINE, atol=5e-4, rtol=0)
            print(f"Step 3 mean sampled minus MRS at N=96: {gap:.9f}")

        for step, samples in estimates.items():
            means, errors = samples.T
            mcse = np.linalg.norm(errors) / len(FIELDS)
            series.append([n, step, len(FIELDS), METRIC, means.mean(), mcse])
            case.append([n, step, METRIC, *samples[14], *predictions])
            print(f"N={n} step={step} mean={means.mean():.7f} SE={mcse:.7f}")

    columns = ["metric", "hmc_mean", "hmc_mcse"]
    _write("size_series.csv", ["N", "step", "fields", *columns], series)
    _write("field15_series.csv", ["N", "step", *columns, "matrix", "mrs",
                                   "matrix_secondary"], case)

    rates = [float(log["accept"]) for log in logs.values()]
    solves = sum(int(log["solve_fail"]) for log in logs.values())
    reverse = sum(int(log["reverse_fail"]) for log in logs.values())
    print(f"Step 3, {len(logs)} chains, acceptance {min(rates):.3f} to "
          f"{max(rates):.3f}, failed solves {solves}, reversals {reverse}")


if __name__ == "__main__":
    main()
