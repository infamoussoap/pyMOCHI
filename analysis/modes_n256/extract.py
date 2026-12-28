import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root / 'python'))
import step8_sampler as sampler

s = sampler.S
out = root / 'results' / 'step8'
folder = Path(__file__).parent

with (out / 'fields.csv').open() as file:
    report = list(csv.DictReader(file))

for i in (7, 9, 11):
    js = [j for j in sampler.JOBS if j[0] == i]
    traces = [s.read(SimpleNamespace(out=out), j) for j in js]
    x = np.array([d[100 - n:, :5] for d, f, n in traces])
    raw = np.array([f['kurt_fixed64'] for d, f, n in traces])
    names = [j[1][2:] + str(j[2]) for j in js]
    np.savez(folder / f'field{i}.npz', x=x, k=raw, names=names)

    for q in (3, 0, 1, 4):
        y = x[:, :, q]
        ref = float(report[i-1][s.NAMES[q] + '_mean'])
        np.testing.assert_allclose(y.mean(), ref, rtol=1e-5)
        print(i, s.NAMES[q], y.shape, y.mean(1), y.std(1))
        for r in y:
            print('500-move blocks', r.reshape(-1, 50).mean(1).round(3))

        print('quantiles', np.percentile(y, np.arange(0, 101, 10)).round(4))
    print(flush=True)

