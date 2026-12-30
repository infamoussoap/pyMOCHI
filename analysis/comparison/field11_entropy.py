"""Compare field 11 entropy maxima at matched matrix resolutions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import csv
import json
import math

import numpy as np

from field11_search import SearchModel
from field11_track import BASE, FOLDER, L, T, classify, correct, filename
from field11_track import residual, start

OUT = BASE / f'entropy_L{L}'
GRID = (96, 104, 112, 120, 128, 136, 140, 144, 152, 160, 168, 170, 171, 172,
        173, 176, 178, *range(180, 187), 192, 200, 208, 216, *range(223, 235),
        236, 240, 248, 256)
CHECK_GRID = (170, 171, 172, 173, 227, 228, 229, 230)


class EntropyModel(SearchModel):
    """Recover the HCIZ log integral from the balanced determinant."""

    def log_partition(self, d, x, s):
        det = d.det()

        if not det > 0:
            return None

        # The sum of all row and column log scalings equals x dot s.
        value = det.log() + sum(u * v for u, v in zip(x, s))

        for i in range(1, self.N):
            product = self.f.arb(1)

            for j in range(i):
                product *= (x[i] - x[j]) * (s[i] - s[j])

            value -= product.log()

        if not value.is_finite() or float(value.rad()) > 1e-12:
            return None

        constant = sum(math.lgamma(i + 1) for i in range(1, self.N))
        return (float(value.mid()) + constant) / self.N ** 2


def branches(n, cutoff=L):
    bounds = {'X': (96, 185), 'A': (140 if cutoff == 20 else 139, 256),
              'C': (178, 256), 'B': (223 if cutoff == 20 else 224, 256),
              'D': (233, 256)}
    return [key for key, (lo, hi) in bounds.items() if lo <= n <= hi]


def sources():
    with (BASE / 'paths.csv').open() as stream:
        keys = {(r['branch'], int(r['N'])): r['trial'][0]
                for r in csv.DictReader(stream)}

    for n in GRID:
        for key in branches(n, 20):
            path = BASE / 'L20' / f'{key}{n}.npz'

            if (key, n) not in keys and path.exists():
                keys[key, n] = key

    return keys


def seed(key, n, keys):
    if n == 256:
        return key, n

    if (FOLDER / f'E{key}{n}.npz').exists():
        return 'E' + key, n

    if (key, n) in keys:
        return ('@' if L == 32 else '') + keys[key, n], n

    if L == 32 and (BASE / 'L20' / f'E{key}{n}.npz').exists():
        return '@E' + key, n

    if L == 32 and (FOLDER / f'{key}{n}.npz').exists():
        return key, n

    origin = min((m for k, m in keys if k == key), key=lambda m: abs(n - m))
    return ('@' if L == 32 else '') + keys[key, origin], origin


def score(key, n, keys):
    name, origin = seed(key, n, keys)
    h, b, old = start(name, origin)
    z, lam, energy = T.problem(n, 11)
    search = SearchModel(z, lam)
    search.f.ctx.threads = 1
    search.bits = round(n * 6.55)

    if origin != n or name.startswith('@'):
        result = correct(search, energy, h, b, 10)
        assert result is not None, (key, n, name, origin)
        h, b, w0, _, _ = result
        sm = np.exp(-T.LAM / 64)
        gap = np.linalg.norm((w0 - old) * sm) / np.linalg.norm(old * sm)
        assert gap < .045, (key, n, gap)
        np.savez(filename('E' + key, n), h=h, b=b, w=w0)
    else:
        w0 = old

    model = EntropyModel(z, lam)
    model.bits = max(700, round(n * 6.8))
    G, w, C = model(h)
    error = float(abs(residual(h, b, w, energy)).max())
    assert error < 1e-8 and abs(w - w0).max() < 1e-9
    e, _ = classify(b, w, C)
    assert e[0] < -1e-6, (key, n, e[0])
    fluct = float(T.fluctuation(b, w, C))
    assert np.isfinite(fluct)

    raw = float(n ** 2 * (G - h @ w))
    # Correct the first-order effect of numerical constraint residuals.
    delta = float(n ** 2 * (b * (T.energy(w) - energy) + h[:3] @ w[:3]))
    row = dict(branch=key, N=n, cutoff=L, source=name, origin=origin,
               raw=raw, correction=delta, entropy=raw + delta, fluct=fluct,
               score=raw + delta + fluct, precision=model.f.ctx.prec,
               curvature=float(e[0]), residual=error,
               kurtosis=T.layout(w)['kurt_mean'])
    check = FOLDER / f'check_{name}{n}.json'

    if check.exists() and origin == n:
        row['check'] = raw - json.loads(check.read_text())['entropy']
        assert abs(row['check']) < 1e-7

    if n == 256:
        ref = json.loads(filename(key, n).with_suffix('.json').read_text())
        row['check'] = raw - ref['S']
        assert abs(row['check']) < 1e-7 and abs(fluct - ref['fluct']) < 1e-7

    return row


def run(job):
    key, n, keys = job
    path = OUT / f'{key}{n}'

    with path.with_suffix('.log').open('w') as stream, redirect_stdout(stream):
        row = score(key, n, keys)

    path.with_suffix('.json').write_text(json.dumps(row, indent=2))
    print(key, n, row['precision'], row['entropy'], row['fluct'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', nargs='*', type=int)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--only', default='XABCD')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    keys = sources()
    grid = args.sizes or (GRID if L == 20 else CHECK_GRID)
    jobs = [(key, n, keys) for n in grid for key in branches(n)
            if key in args.only and not (OUT / f'{key}{n}.json').exists()]

    with ProcessPoolExecutor(min(args.workers, 8)) as pool:
        futures = [pool.submit(run, job) for job in jobs]

        for future in as_completed(futures):
            future.result()
