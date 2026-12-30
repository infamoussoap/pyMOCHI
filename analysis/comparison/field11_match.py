"""Compare field 11 chain means against all distinct stationary flows."""

from concurrent.futures import ProcessPoolExecutor
import csv
import json

import numpy as np

from field11_starts import CASE, OUT
from production_flows import align, original, paths, register


def averages(path):
    with np.load(path) as data:
        c = data['coef'].astype(float)
        k = data['kurt_fixed64'].reshape(5, -1).mean(1)
        shares = data['share_l2'].reshape(5, -1).mean(1)

    sm = original()['sm']
    # Alternate evenly spaced subsets so the fit can be checked on fresh
    # snapshots from the same chain. They are correlated in time.
    states = c[::4] * sm
    fitted, it, delta = register(states)
    ref = fitted.mean(0)
    held = align(c[2::4] * sm, ref).mean(0)
    np.savez(OUT / f'{path.stem}.npz', mean=ref, held=held, k=k,
             shares=shares, rounds=it, change=delta)


def save(name, rows):
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(labels):
    tools = original()
    weights = []

    for label in labels:
        d = json.loads((OUT / f'{label}_L20.json').read_text())
        weights.append(np.array(d['w'])[:288] * tools['sm'])

    rows = []

    for path in paths(*CASE):
        with np.load(OUT / f'{path.stem}.npz') as data:
            sample = data['mean']
            test = data['held']
            k = data['k']
            shares = data['shares']

        aligned = align(np.stack(weights), sample, 30)
        gaps = np.linalg.norm(aligned - sample, axis=1)
        gaps /= np.linalg.norm(sample)
        check = align(np.stack(weights), test, 30)
        other = np.linalg.norm(check - test, axis=1) / np.linalg.norm(test)
        best = np.argmin(gaps)
        row = dict(chain=path.stem, kurtosis=k.mean(), share=shares.mean(),
                   first=k[0], last=k[-1], closest=labels[best],
                   check_closest=labels[np.argmin(other)],
                   error=gaps[best], check_error=other.min())
        row.update(dict(zip(labels, gaps)))
        rows.append(row)

    save('matching.csv', rows)
    rows = []

    for name, ref in zip(labels, weights):
        rotated = align(np.stack(weights), ref, 30)
        dist = np.linalg.norm(rotated - ref, axis=1) / np.linalg.norm(ref)
        rows.append(dict(reference=name, **dict(zip(labels, dist))))

    save('distances.csv', rows)


if __name__ == '__main__':
    missing = [p for p in paths(*CASE) if not (OUT / p.name).exists()]

    if missing:
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(averages, missing))

    if (OUT / 'peaks.json').exists():
        compare(json.loads((OUT / 'peaks.json').read_text()))
