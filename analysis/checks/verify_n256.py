"""Check the larger-resolution results from saved comparisons and peaks.

Run with Python and NumPy. The comparisons use the original N = 256
selection, including the higher-kurtosis forecast for field 2 whenever
all 16 fields enter. No chain is sampled and no flow is refitted.
"""

import csv
import json
from pathlib import Path

import numpy as np

from verify_methods import compare_fields, solver


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results"
OLD = ROOT / "analysis/comparison"
FIELDS = np.arange(1, 17)
MODELS = ("matrix", "mrs")
MEASURES = ("Positive vortex", "Negative vortex", "Energy by scale",
            "Whole pattern", "Maximum of mean", "Minimum of mean")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def read_fields(path, size=None):
    records = [r for r in rows(path) if size is None or int(r["N"]) == size]
    records.sort(key=lambda r: int(r["field"]))
    np.testing.assert_equal([int(r["field"]) for r in records], FIELDS)
    return records


def read_case(field):
    with np.load(DATA / "step13" / f"256_{field}.npz") as data:
        return dict(data)


def errors(case, model):
    mx, mn = case["max_" + model], case["min_" + model]
    diff = case["share_" + model] - case["share_s"]
    tv = (abs(diff).sum() + abs(diff.sum())) / 2

    mean = case["mean"]
    flow = np.linalg.norm(case["w_" + model] - mean) / np.linalg.norm(mean)
    np.testing.assert_allclose(flow, case["pat_" + model], atol=1e-12)
    return [abs(mx - case["max_s"]), abs(mn - case["min_s"]), tv, flow,
            abs(mx - case["max_m"]), abs(mn - case["min_m"])]


def spatial(cases):
    lookup = {(int(r["field"]), r["measure"]): r
              for r in rows(OLD / "structural_errors.csv") if r["N"] == "128"}
    before = np.array([[[float(lookup[i, m][k]) for m in MEASURES]
                        for k in MODELS] for i in FIELDS])
    after = np.array([[errors(c, k) for k in MODELS] for c in cases])

    for skip in (True, False):
        keep = FIELDS != 2 if skip else FIELDS > 0
        x, y = before[keep], after[keep]
        wins = (y[:, 0] < y[:, 1]).sum(axis=0)
        expected = [15, 13, 15, 15] if skip else [16, 14, 16, 16]
        np.testing.assert_equal(wins[:4], expected)

        print(f"\n{len(y)} fields in the order {MEASURES}")
        print("Matrix wins at 256", wins)
        for model, a, b in zip(MODELS, x.transpose(1, 0, 2),
                               y.transpose(1, 0, 2)):
            print(model, "128", a.mean(axis=0))
            print(model, "256", b.mean(axis=0))
            print("Change", (b - a).mean(axis=0))
            print("Paired SE", (b - a).std(axis=0, ddof=1) / np.sqrt(len(b)))

    second = read_case("2_second")
    np.testing.assert_allclose(cases[1]["mean"], second["mean"])
    print("Field 2 low, high and MRS", errors(second, "matrix")[3],
          *after[1, :, 3])
    print("Negative vortex losses", FIELDS[after[:, 0, 1] >= after[:, 1, 1]])

    vectors = np.array([[c[k] for k in ("mean", "w_matrix", "w_mrs")]
                        for c in cases])
    odd = solver.DEG[:vectors.shape[-1]] % 2 == 1
    ratio = (np.linalg.norm(vectors[..., odd], axis=-1)
             / np.linalg.norm(vectors, axis=-1))
    print("Odd RMS ratios for sample, matrix and MRS in percent")
    print("All", 100 * ratio.mean(axis=0))
    print("Matched", 100 * ratio[FIELDS != 2].mean(axis=0))
    print("Field 11", 100 * ratio[10])

    e = [float(r["energy"]) for r in read_fields(OLD / "initial_fields.csv")]
    relative = np.array([c["E"] for c in cases]) / e - 1
    print("Worst relative energy denominator error", max(abs(relative)))
    print("Registration counts", sorted({int(c["nstates"]) for c in cases}))
    for i, c in zip(FIELDS, cases):
        if c["conv"] >= 2e-4:
            print("Registration cap, field", i, "last change", c["conv"])


def kurtosis(cases):
    old = read_fields(OLD / "comparison.csv", 128)
    new = read_fields(DATA / "step8/fields.csv")
    alt = read_fields(DATA / "step9/peaks_set3.csv", 128)
    sample = np.array([c["kurt"] for c in cases])
    assert all(float(r["kurtosis"]) == float(f"{k:.6g}")
               for r, k in zip(new, sample))

    names = ("matrix_theory", "standard_theory")
    pred = np.array([[float(r[k]) for k in names] for r in new])
    loss = abs(pred - sample[:, None])
    wins = (loss[:, 0] < loss[:, 1]).sum()
    print("\nKurtosis means", sample.mean(), *pred.mean(axis=0))
    print("MAEs", *loss.mean(axis=0), "matrix wins", wins)
    print("Field 2 share of matrix MAE", loss[1, 0] / loss[:, 0].sum())

    # Step 8 fixed a rounded baseline and MCSE before sampling.
    baseline = np.array([float(r["hmc_mean"]) - float(r["mrs"]) for r in old])
    gap = sample - pred[:, 1]
    se = np.linalg.norm([float(r["se"]) for r in new]) / len(new)
    print("MRS gap change", gap.mean() - 2.727, "MCSE", np.hypot(se, .003))
    print("Paired SE", (gap - baseline).std(ddof=1) / np.sqrt(len(new)))

    mrs = np.mean([float(r["mrs"]) for r in old])
    fluid = np.mean([float(r["kurt_mean"]) for r in alt])
    print("MRS at 128", mrs, "fluid quantiles", fluid,
          "fraction closed", (fluid - mrs) / baseline.mean())


def load_peak(path, degree):
    name = path.name.replace("L20", f"L{degree}")
    record = json.loads(path.with_name(name).read_text())
    assert record["rising"] == 0
    w = np.zeros(len(solver.DEG))
    w[:degree * (degree + 2)] = record["w"]
    k = solver.layout(w)["kurt_mean"]
    np.testing.assert_allclose(k, record["kurt_mean"], atol=1e-9, rtol=0)
    return w, k, record["S"], record["odds"]


def cutoff():
    low = solver.DEG <= 16
    degree = solver.DEG[low]
    smooth = np.exp(-degree * (degree + 1) / 64)
    levels = (20, 28, 32)
    folder = DATA / "step12/peaks"
    pairs = {}

    for model, count, misses in (("matrix", 15, 11), ("mrs", 10, 1)):
        changes = []
        for path in sorted(folder.glob(f"{model}_*_L20.json")):
            peaks = [load_peak(path, p) for p in levels]
            (w, _, _, _), (u, a, _, _), (v, b, _, _) = peaks
            full, coarse = compare_fields(u, v)
            tail = np.linalg.norm(v[solver.DEG > 28]) / np.linalg.norm(v)
            if full >= .01:
                assert tail > .01

            direct = (np.linalg.norm((w - v)[low] * smooth)
                      / np.linalg.norm(v[low] * smooth))
            changes.append([full, coarse, abs(a - b), direct])
            if model == "matrix":
                _, field, size, state, _ = path.stem.split("_")
                pair = pairs.setdefault((int(field), int(size)), {})
                pair[state] = np.array([p[2:] for p in peaks])

        changes = np.array(changes)
        assert len(changes) == count
        assert (changes[:, 0] >= .01).sum() == misses
        print("\n", model, "peaks", count, "misses", misses)
        print("Max full, low, kurtosis, smoothed 20 to 32", changes.max(0))

    complete = [key for key, pair in pairs.items() if "high" in pair]
    assert len(complete) == 5
    for key in sorted(complete):
        delta = pairs[key]["high"] - pairs[key]["low"]
        assert np.all(abs(delta[-1] - delta[-2]) < [.1, .2])
        print("Field and N", key, "high fraction at 20, 28 and 32",
              1 / (1 + np.exp(-delta[:, 1])))


if __name__ == "__main__":
    cases = [read_case(i) for i in FIELDS]
    spatial(cases)
    kurtosis(cases)
    cutoff()
