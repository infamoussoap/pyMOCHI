"""Check the sensitivity of capped registrations to further alignment."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from production_flows import OUTPUT, MAPS, align, original, paths


def check(case):
    family, n, field = case
    tools = original()
    samples = []

    for path in paths(*case):
        with np.load(path) as f:
            samples.append(f['coef'].astype(float)[::33] * tools['sm'])

    data = np.concatenate(samples)

    with np.load(MAPS / f'{family}_{n}_{field}.npz') as f:
        mean = f['mean']
        predictions = np.stack([f['w_matrix'], f['w_mrs']])
        before = np.array([f['pat_matrix'], f['pat_mrs']])

    for _ in range(3):
        mean = align(data, mean).mean(0)

    fitted = align(predictions, mean, 30)
    after = np.linalg.norm(fitted - mean, axis=1) / np.linalg.norm(mean)
    return dict(family=family, N=n, field=field, matrix=after[0], mrs=after[1],
                matrix_change=after[0] - before[0],
                mrs_change=after[1] - before[1],
                changed=(before[0] < before[1]) != (after[0] < after[1]))


if __name__ == '__main__':
    table = pd.read_csv(OUTPUT / 'alignment.csv')
    capped = table[table.relative_change >= 2e-4]

    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(check, capped[['family', 'N', 'field']].values))

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / 'alignment_sensitivity.csv', index=False)
    print(results.changed.sum(), 'decisions changed in', len(results))
    print(results[['matrix_change', 'mrs_change']].abs().max())
