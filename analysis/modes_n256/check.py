from pathlib import Path
from collections import Counter
import csv
import json

import numpy as np

base = Path('results')

for path in (base / 'step11/theory_step8').glob('*json'):
    x = json.loads(path.read_text())
    print(path, list(x), list(x['sizes']))
    for n, v in x['sizes'].items():
        print(n, {k: item for k, item in v.items() if np.isscalar(item)})

fs = json.loads((base / 'step13/flows_n256.json').read_text())['flows']
print(Counter(t['field'] for t in fs if 'matrix' in t['theory']))
lookup = list(csv.DictReader(open('cloud/step8_prediction.csv')))
rows = []

for r in lookup:
    i = int(r['field'])
    y = float(r['matrix_theory'])
    t = 3000 if i == 15 else 1000
    paths = sorted((base / 'step8').glob(f'B_N256_seed{i}_*.npz'))
    v = np.array([np.load(f)['kurt_fixed64'][t:] for f in paths])
    u = v.reshape(len(v), -1, 50).mean(-1)
    z = v[:, -1000:].reshape(len(v), -1, 50).mean(-1)
    bracket = (u.min(1) <= y) & (u.max(1) >= y)
    print(i, y, 'sample', round(v.mean(), 4), '50 mean range',
          u.min().round(4), u.max().round(4), 'bracket', sum(bracket),
          len(v), 'min dist', abs(u-y).min().round(4),
          'last 1k', z.mean(1).round(3), z.min() <= y <= z.max())
    rows.append([i, len(v), t, y, 5.776 if i == 2 else '', v.mean(),
                 u.min(), u.max(), np.min(abs(u-y)), sum(bracket)])

    if i == 2:
        print('windows', u.size, 'raw max', v.max(), 'raw above',
              (v > 5.944).sum(), 'chain avgs', v.mean(1))
        w = np.lib.stride_tricks.sliding_window_view(v, 50, axis=1)
        print('rolling maxima', w.mean(-1).max(1))

with (Path(__file__).parent / 'predictions.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['field', 'chains', 'discard', 'primary', 'secondary',
                'sample_mean', 'block_min', 'block_max', 'closest_distance',
                'chains_bracketing_primary'])
    w.writerows(rows)
