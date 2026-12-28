import sys
import csv
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / 'python'))
import step8_sampler as sampler

s = sampler.S
folder = Path(__file__).parent
cases = [(i, 3, burn) for i in [7, 9] for burn in (1000, 2000, 2500, 3000)]
cases.extend([(11, 0, burn) for burn in [1000, 3000, 4000, 5000]])
rows = []

for i, q, cut in cases:
    data = np.load(folder / f'field{i}.npz')
    x = data['x'][:, (cut - 1000) // 10:, q]
    d = s.dip(x.ravel())
    rng = np.random.default_rng([9, i, q])
    larger = 0

    for _ in range(999):
        y = np.concatenate([s.surrogate(t, rng) for t in x])
        larger += s.dip(y) >= d

    p = (larger + 1) / 1000
    row = [i, s.NAMES[q], cut, x.shape[1], d, p, *x.mean(axis=1)]
    print(*row, flush=True)
    rows.append(row)

with (folder / 'dip.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['field', 'variable', 'discard', 'records_per_chain',
                'dip', 'surrogate_p', 'prolate0', 'oblate0',
                'prolate1', 'oblate1'])
    w.writerows(rows)

