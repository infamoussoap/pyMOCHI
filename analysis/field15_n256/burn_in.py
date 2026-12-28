"""Field 15 burn-in diagnostics using saved N=256 trajectories only."""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'python'))

import step8_sampler as sampler

S = sampler.S
CUTS = [3000, 5000, 7000, 9000, 10000, 11000]
NAMES = ['kurtosis', 'degree_two']


def split_rhat(x):
    """Maximum of rank-normalized and folded split R-hat."""
    halves = np.concatenate(np.hsplit(x, 2))

    def estimate(y):
        u = (rankdata(y).reshape(y.shape) - .375) / (y.size + .25)
        z = norm.ppf(u)
        within = z.var(axis=1, ddof=1).mean()
        between = z.mean(axis=1).var(ddof=1)

        return np.sqrt(1 - 1 / z.shape[1] + between / within)

    return max(estimate(halves), estimate(abs(halves - np.median(halves))))


def traces():
    folder = ROOT / 'results' / 'step8'
    chains = []
    ids = []

    for i, pattern, k, _ in sampler.JOBS:
        if i != 15:
            continue

        stem = f'B_N256_seed15_{pattern}_{k}'
        with np.load(folder / (stem + '.npz')) as f:
            chains.append([f['kurt_fixed64'], f['share_l2']])
            ids.append(f'{pattern[2:]}_{k}')

    arr = np.array(chains).transpose(1, 0, 2)
    assert arr.shape == (2, 8, 14000)
    assert ids[0] == 'prolate_0'
    np.savez_compressed(HERE / 'traces.npz', names=ids, k=arr[0], q=arr[1])

    return arr


def dip_test(series, index):
    # Same 10-move interval, null simulations and RNG as step 8.
    y = series[:, 9::10]
    rng = np.random.default_rng([9, 15, index])
    dip = S.dip(y.ravel())
    exceed = 0

    for _ in range(999):
        draws = np.concatenate([S.surrogate(v, rng) for v in y])
        exceed += S.dip(draws) >= dip

    return dip, (1 + exceed) / 1000


def main():
    x = traces()
    headers = ['discard', 'moves_left', 'metric', 'mean', 'prolate',
               'oblate', 'chain_se', 'split_rhat', 'dip', 'surrogate_p']
    rows = []

    for j, cut in [(0, c) for c in CUTS] + [(1, 3000), (1, 11000)]:
        y = x[j, :, cut:]
        means = y.mean(1)
        d, p = dip_test(y, j)
        row = [cut, y.shape[1], NAMES[j], y.mean(), means[::2].mean(),
               means[1::2].mean(), means.std(ddof=1) / np.sqrt(8),
               split_rhat(y), d, p]
        print(*row, flush=True)
        rows.append(row)

    with (HERE / 'sensitivity.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


if __name__ == '__main__':
    main()

