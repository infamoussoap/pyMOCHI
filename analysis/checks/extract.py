"""Collect compact inputs from the saved searches and chains in the project."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
os.environ["LMAX"] = "20"
sys.path.insert(0, str(ROOT / "python"))

import step9_climbs as search


def save_timings():
    folder = RESULTS / "step9" / "climbs"

    with (HERE / "searches.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "field", "start", "theory", "seconds",
                         "energy_error", "l1_error", "kurtosis"])

        for size in (32, 48, 64, 128):
            for field in range(1, 17):
                for k in range(1, 5):
                    for model in ("matrix", "mrs"):
                        name = f"{model}_B_N{size}_field{field}_start{k}"
                        path = folder / (name + ".json")
                        record = json.loads(path.read_text())
                        peak = record["runs"][0][-1]
                        w = np.array(peak["w"])
                        assert len(w) == 440 and peak["rising"] == 0

                        error = abs(search.T.energy(w) / record["E"] - 1)
                        l1 = max(abs(w[:3]))
                        assert max(error, l1) < 1e-8
                        writer.writerow([size, field, k, model,
                                         record["seconds"], error, l1,
                                         peak["kurt_mean"]])


def save_smooth_comparison():
    rows = []

    for size in (32, 48, 64, 96, 128):
        for field in range(1, 17):
            sample, gap = search.chain(size, field)
            row = [size, field, sample, gap]

            for model in ("matrix", "mrs"):
                data = search.peaks_of(model, "A", size, field)
                peaks, failures, starts = data
                assert len(peaks) == 1
                row.extend([peaks[0]["kurt_mean"], starts, failures])

            rows.append(row)

    with (HERE / "smooth.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "field", "sample", "chain_gap", "matrix",
                         "n_matrix", "miss_matrix", "mrs", "n_mrs",
                         "miss_mrs"])
        writer.writerows(rows)


def save_occupations():
    traces = {}

    for size in (88, 96, 104, 112):
        folder = RESULTS / ("step6" if size == 96 else "step10")
        chains = range(5, 9) if size == 96 else range(11, 15)
        name = f"field15_N{size}.json"
        (HERE / name).write_bytes((folder / name).read_bytes())
        samples = []

        for k in chains:
            for sign in ("prolate", "oblate"):
                stem = f"B_N{size}_seed15_l2{sign}_{k}.npz"

                with np.load(folder / stem) as data:
                    x = data["kurt_fixed64"]
                    assert x.shape == (28000,)
                    samples.append(x[5000:])

        traces[str(size)] = np.array(samples)

    np.savez_compressed(HERE / "kurtosis.npz", **traces)


if __name__ == "__main__":
    save_timings()
    save_smooth_comparison()
    save_occupations()
