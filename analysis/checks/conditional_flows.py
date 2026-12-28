"""Exploratory spatial comparison for the two states of field 2 at N=224.

Use the paper's alignment routines, with a separate reference for each class.
Run from the project root with the dependencies of beyond_kurtosis/compare.py.
"""

import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np

from compare_states import DATA, HERE, rolling_mean


def registration_tools():
    path = HERE.parent / "beyond_kurtosis" / "compare.py"
    original = sys.argv
    try:
        sys.argv = [str(path), "224", "2", "unused"]
        return runpy.run_path(str(path))
    finally:
        sys.argv = original


def collect_samples(threshold):
    paths = sorted((DATA / "step14").glob("B_N224_seed2_*.npz"))
    assert len(paths) == 8

    raw = np.stack([np.load(p)["kurt_fixed64"][5000:] for p in paths])
    coefficients = np.stack([np.load(p)["coef"][500:] for p in paths])
    windows = rolling_mean(raw)

    # A window starting at i labels raw[i + 25] as in step14_field2.py.
    center = np.arange(9, raw.shape[1], 10)
    valid = (center >= 25) & (center - 25 < windows.shape[1])
    index = center[valid] - 25
    high = windows[:, index] > threshold
    return coefficients[:, valid].astype(float), high


def register(samples, tools):
    align = tools["align"]
    rotations = tools["D"][::12]
    coarse = samples[:, tools["ka"]]
    candidates = np.einsum("rij,nj->rni", rotations, coarse[::12],
                           optimize=True)
    scores = np.max([np.einsum("ni,ki->nk", a, coarse)
                     for a in candidates], axis=0)
    ref = samples[::12][np.argmax(scores.sum(axis=1))]

    for it in range(12):
        mean = align(samples, ref, 2 if it < 11 else 4).mean(axis=0)
        change = np.linalg.norm(mean - ref) / np.linalg.norm(mean)
        ref = mean
        if change < 2e-4:
            break

    return align(samples, ref).mean(axis=0), it + 1, change


def compare(theory, weights, high, tools, phase):
    for label in ("low", "high"):
        selected = weights[high == (label == "high")]
        indices = ((np.arange(240) + phase) * len(selected) / 240).astype(int)
        assert len(np.unique(indices)) == 240

        observations = selected[indices] * tools["sm"]
        ref, iterations, change = register(observations, tools)
        predictions = [theory[name]["w"] for name in ("low", "high")]
        flows = np.array(predictions)[:, :len(ref)] * tools["sm"]
        fitted = tools["align"](flows, ref, 30)
        errors = np.linalg.norm(fitted - ref, axis=1) / np.linalg.norm(ref)

        if phase == .5:
            np.savez(HERE / f"registered_{label}.npz", mean=ref,
                     low=fitted[0], high=fitted[1])

        row = (label, phase, len(selected), len(ref), iterations, change,
               *errors)
        print(*row, flush=True)
        yield row


if __name__ == "__main__":
    peaks = json.loads((DATA / "step14/theory_n224.json").read_text())
    cut = np.mean([p["kurt_mean"] for p in peaks.values()])
    coef, high = collect_samples(cut)
    tools = registration_tools()

    with (HERE / "conditional_flows.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["state", "phase", "eligible", "harmonics",
                         "iterations", "last_change", "low_error",
                         "high_error"])

        for phase in (.5, .25, .75):
            writer.writerows(compare(peaks, coef, high, tools, phase))
