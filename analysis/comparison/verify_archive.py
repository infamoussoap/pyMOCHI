"""Verify the structural comparison without modifying any archived results.

With no arguments, rebuild the supplied tables. Use --chains to repeat the
alignment from saved chains or --rerun DIR to audit existing recomputations.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results" / "beyond_kurtosis"
TOOLS = HERE.parent / "beyond_kurtosis"
SIZES = (32, 48, 64, 96, 128)
CASES = [(n, i) for n in SIZES for i in range(1, 17)]


def _extract(path, folder):
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile():
                continue

            name = Path(member.name).name
            if not name.endswith(".npz"):
                raise ValueError(name)

            with (folder / name).open("xb") as stream:
                shutil.copyfileobj(archive.extractfile(member), stream)


def _tables(folder, results):
    folder.mkdir()
    (folder / "res").symlink_to(results.resolve(), target_is_directory=True)

    cmd = [sys.executable, "-B", str(TOOLS / "tables.py"), *map(str, SIZES)]
    summary = subprocess.check_output(cmd, cwd=folder)
    if summary != (DATA / "summary.txt").read_bytes():
        raise ValueError(f"Table mismatch in {results}")

    print("Exact match to summary.txt for", results.name)


def _run_chains(root, workers):
    folder = root / "results" / DATA.name
    inputs = folder / "small_chains"
    output = root / "rerun"
    inputs.mkdir(parents=True)
    output.mkdir()

    for n in SIZES[:3]:
        _extract(DATA / f"small_chains_N{n}.tgz", inputs)

    for name in ("step6", "step7"):
        (folder.parent / name).symlink_to(DATA.parent / name)

    (root / "python").symlink_to(HERE.parents[1] / "python")
    shutil.copy(TOOLS / "compare.py", folder)
    shutil.copy(DATA / "theory_flows.json", folder)
    env = dict(os.environ, TMPDIR=str(root), LMAX="20", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    def recompute(case):
        n, field = case
        destination = output / f"{n}_{field}.npz"
        cmd = [sys.executable, "-B", "compare.py", str(n), str(field),
               str(destination)]
        return subprocess.check_output(cmd, cwd=folder, env=env, text=True)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for line in executor.map(recompute, CASES):
            print(line, end="", flush=True)

    return output


def _scores(data):
    scores = []

    for model in ("matrix", "mrs"):
        delta = data["share_" + model] - data["share_s"]
        total = (abs(delta).sum() + abs(delta.sum())) / 2
        peak = abs(data["max_" + model] - data["max_s"])
        low = abs(data["min_" + model] - data["min_s"])
        flow = data["w_" + model] - data["mean"]
        relative = np.linalg.norm(flow) / np.linalg.norm(data["mean"])
        scores.append([peak, low, total, relative])

    return np.array(scores)


def _compare(archive, rerun):
    rows = []

    for n, field in CASES:
        name = f"{n}_{field}.npz"
        with np.load(archive / name) as left, np.load(rerun / name) as right:
            if set(left.files) != set(right.files):
                raise ValueError(f"Different arrays in {name}")

            differences = {}
            for key in left.files:
                a, b = left[key], right[key]
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-8)
                differences[key] = np.max(np.abs(a - b))

            a, b = _scores(left), _scores(right)
            np.testing.assert_array_equal(a[0] < a[1], b[0] < b[1])
            largest = max(differences, key=differences.get)
            rows.append([n, field, largest, differences[largest],
                         np.max(np.abs(a - b))])

    with (HERE / "verification.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["N", "field", "array", "max_abs_difference",
                         "max_abs_error_difference"])
        writer.writerows(rows)

    print("Largest absolute change in any array", max(r[3] for r in rows))
    print("Largest change in a structural error", max(r[4] for r in rows))
    print("All 320 paired decisions agree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chains", action="store_true")
    mode.add_argument("--rerun", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        archive = root / "res"
        archive.mkdir()
        _extract(DATA / "res.tgz", archive)
        _tables(root / "original", archive)

        rerun = args.rerun
        if args.chains:
            rerun = _run_chains(root, args.workers)

        if rerun:
            _tables(root / "recomputed", rerun)
            _compare(archive, rerun)


if __name__ == "__main__":
    main()
