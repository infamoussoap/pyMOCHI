"""Recalculate the numerical diagnostics from compact inputs, without MCMC."""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["LMAX"] = "32"
sys.path.insert(0, str(HERE.parents[1] / "python"))

import step6_theory as solver


def read_rows(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def timings():
    rows = read_rows("searches.csv")
    assert len(rows) == 512

    for n in (32, 48, 64, 128):
        for theory in ("matrix", "mrs"):
            group = [r for r in rows if int(r["N"]) == n
                     and r["theory"] == theory]
            pairs = {(r["field"], r["start"]) for r in group}
            assert len(group) == len(pairs) == 64
            times = [float(r["seconds"]) for r in group]
            print(n, theory, "seconds", np.percentile(times, [25, 50, 75]))

    for key in ("energy_error", "l1_error"):
        worst = max(float(r[key]) for r in rows)
        assert worst < 1e-8
        print(key, worst)


def smooth_fields():
    rows = read_rows("smooth.csv")
    errors = {}

    for n in (32, 48, 64, 96, 128):
        group = [r for r in rows if int(r["N"]) == n]
        assert len(group) == len({r["field"] for r in group}) == 16
        values = np.array([[float(r[k]) for r in group]
                           for k in ("sample", "matrix", "mrs")])
        sample, matrix, mrs = values
        a, b = abs(matrix - sample), abs(mrs - sample)
        errors[n] = b
        print(n, "means", values.mean(axis=1), "MAEs", a.mean(), b.mean(),
              "wins", (a < b).sum())

    delta = errors[128] - errors[96]
    print("MRS change and SE", delta.mean(), delta.std(ddof=1) / 4)

    for method in ("matrix", "mrs"):
        count = sum(int(r["n_" + method]) for r in rows)
        missed = sum(int(r["miss_" + method]) for r in rows)
        print(method, "starts", count, "without peak", missed)


def occupation():
    # Inputs alternate prolate and oblate starts for each chain index.
    forecasts = {88: -3.418, 96: -1.14, 104: 0.373, 112: 1.358}
    result = {}

    with np.load(HERE / "kurtosis.npz") as data:
        for n, odds in forecasts.items():
            raw = data[str(n)]
            assert raw.shape == (8, 23000)
            ref = json.loads((HERE / f"field15_N{n}.json").read_text())
            c = ref["cut"]
            kernel = np.ones(50) / 50
            means = np.array([np.convolve(k, kernel, "valid") for k in raw])
            shares = (means > c).mean(axis=1)
            share = shares.mean()
            se = shares.std(ddof=1) / math.sqrt(8)
            switches = 0

            for y in means:
                side = np.where(y > c + .15, 1, np.where(y < c - .15, -1, 0))
                switches += np.count_nonzero(np.diff(side[side != 0]))

            np.testing.assert_allclose([share, se], [ref["share"], ref["se"]])
            assert switches == ref["switches"]
            forecast = 1 / (1 + math.exp(-odds))
            logit = math.log(share / (1 - share))
            a, b = shares[::2], shares[1::2]
            z = (a.mean() - b.mean()) / math.hypot(a.std(ddof=1) / 2,
                                                   b.std(ddof=1) / 2)
            print(n, "forecast", forecast, "sample", share, "SE", se,
                  "switches", switches, "starts z", z, "logit", logit,
                  "difference", logit - odds)
            print("shifted thresholds", (means > c - .05).mean(),
                  (means > c + .05).mean())
            result[n] = (share, se)

    diff = result[112][0] - result[88][0]
    print("rise and SE", diff, math.hypot(result[88][1], result[112][1]))
    print("lead at 104", (result[104][0] - .5) / result[104][1])


def peak(case, degree, fine=False):
    folder = HERE / "cutoff"

    if fine:
        folder = folder / "grid96"

    path = folder / "peaks" / f"{case}_L{degree}.json"
    record = json.loads(path.read_text())
    assert record["rising"] == 0
    w = np.zeros(len(solver.DEG))
    w[:degree * (degree + 2)] = record["w"]
    assert abs(solver.energy(w) / .027674489770247432 - 1) < 1e-8
    assert max(abs(w[:3])) < 1e-8
    got = solver.layout(w)["kurt_mean"]
    np.testing.assert_allclose(got, record["kurt_mean"], atol=1e-9)
    return record, w


def compare_fields(u, v):
    rotations = solver.turns(v).T
    angle = np.linalg.lstsq(rotations, u - v, rcond=None)[0]
    residual = u - v - rotations @ angle
    low = solver.DEG <= 16
    norm = np.linalg.norm
    return norm(residual) / norm(v), norm(residual[low]) / norm(v[low])


def cutoff():
    for case in ("matrix_15_96_low", "matrix_15_96_high", "mrs_15_96_low"):
        old = None

        for p in (20, 28, 32):
            record, w = peak(case, p)
            change = () if old is None else compare_fields(old, w)
            print(case, p, "kurtosis", record["kurt_mean"], "change", change)
            old = w

    for p in (10, 20, 28, 32):
        low, _ = peak("matrix_15_96_low", p)
        high, _ = peak("matrix_15_96_high", p)
        odds = high["odds"] - low["odds"]
        print(p, "entropy difference", high["S"] - low["S"], "log odds",
              odds, "fraction", 1 / (1 + math.exp(-odds)))

    for model in ("matrix", "mrs"):
        for k in (1, 2):
            r, _ = peak(f"{model}_15_96_m{k}", 32)
            print(model, "start", k, r["kurt_mean"], r["S"])

    base, _ = peak("mrs_15_96_low", 32)
    fine, _ = peak("mrs_15_96_low", 32, fine=True)
    print("MRS grid", fine["kurt_mean"] - base["kurt_mean"])


if __name__ == "__main__":
    timings()
    smooth_fields()
    occupation()
    cutoff()
