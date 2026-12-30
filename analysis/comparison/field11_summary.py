"""Assemble resolved branch paths, excluding branch jumps and failed trials."""

import json

import numpy as np
import pandas as pd

from field11_track import BASE, FOLDER, L, T, filename
from production_flows import align, forecasts

# Internal trial names indicate starting seeds, not branch membership.
# Retain only paths checked for continuity in the aligned smoothed fields.
PATHS = {
    'A': 'B140 B144 B152 A160 A176 A185 A186 A192 P208 P216 P224 P232 '
         'A233 P240 P248 A256',
    'B': 'B223 B224 B226 B228 B232 B233 B240 B256',
    'C': 'K178 K180 K184 C185 C186 C192 C208 C224 C228 C232 C233 C240 C256',
    'D': 'D233 D234 D236 D240 T248 D256',
    'X': 'X96 X104 X112 X120 X128 X144 X160 X168 X176 X180 X181 X182 X183 '
         'X184 X185',
}
ENDPOINTS = {20: dict(A='B140', B='B223', C='K178', D='D233'),
             32: dict(A='A139', B='B224', C='C178', D='D233')}


def read(name):
    return json.loads(name.read_text())


def record(branch, key):
    name = key[0]
    size = int(key[1:])
    path = filename(name, size)

    with np.load(path) as data:
        w = data['w']
        info = T.layout(w)

    if size == 256:
        data = read(path.with_suffix('.json'))
        curvature = data['transverse_top']
        error = max(data['residual'], data['energy_error'], data['momentum'])
    else:
        trials = [read(p) for p in FOLDER.glob(f'{key}_from_*.json')]
        data, = [d for d in trials if d['status'] == 'maximum']
        curvature, error = data['curvature'], data['residual']
        assert abs(data['kurt_mean'] - info['kurt_mean']) < 1e-8

    assert curvature < -1e-5 and error < 1e-8
    row = dict(branch=branch, N=size, trial=key, curvature=curvature,
               max_error=error, **info)
    return row, w[:288] * np.exp(-T.LAM[:288] / 64)


def series():
    assert L == 20
    rows = []
    distances = []

    for branch, spec in PATHS.items():
        previous = None

        for key in spec.split():
            row, w = record(branch, key)

            if previous is not None:
                delta = align(previous[None], w, 8)[0] - w
                gap = np.linalg.norm(delta) / np.linalg.norm(w)
                row['change_from_previous'] = gap
                assert gap < .05, (branch, key, gap)

            previous = w
            rows.append(row)

    for left, right in [('B160', 'A160'), ('P208', 'A208'),
                        ('A224', 'P224'), ('P232', 'A232'),
                        ('A160', 'X160'), ('C224', 'D224'),
                        ('A185', 'X185'), ('C185', 'X185')]:
        # The D224 trial landed on C. B160 landed on A.
        _, u = record('trial', left)
        _, v = record('trial', right)
        gap = np.linalg.norm(align(u[None], v, 12)[0] - v) / np.linalg.norm(v)
        distances.append(dict(left=left, right=right, gap=gap))

    for n in (96, 128):
        ref = np.asarray(forecasts('B', n, 11)['matrix']['w'])
        ref = ref[:288] * np.exp(-T.LAM[:288] / 64)
        _, w = record('X', f'X{n}')
        delta = align(ref[None], w, 20)[0] - w
        gap = np.linalg.norm(delta) / np.linalg.norm(w)
        assert gap < 1e-5
        distances.append(dict(left=f'X{n}', right=f'archived{n}', gap=gap))

    df = pd.DataFrame(rows)
    df.to_csv(BASE / 'paths.csv', index=False)
    pd.DataFrame(distances).to_csv(BASE / 'links.csv', index=False)
    print(df.groupby('branch').change_from_previous.max(), distances)


def thresholds():
    rows = []

    for cutoff, mapping in ENDPOINTS.items():
        folder = BASE / f'L{cutoff}'

        for name, key in mapping.items():
            n = int(key[1:])
            lower = read(folder / f'fold_{key}_{n - 1}.json')
            upper = read(folder / f'fold_{key}_{n}.json')
            result, = [read(p) for p in folder.glob(f'{key}_from_*.json')
                       if read(p)['status'] == 'maximum']
            assert upper['force'] * upper['rate'] < 0
            assert lower['force'] * lower['rate'] > 0
            assert upper['curvature'] > 0 > upper['second']
            assert result['curvature'] < 0
            assert upper['residual'] < 1e-8

            check = read(folder / f'check_{key}.json')
            assert abs(check['top'] - result['curvature']) < 1e-7

            rows.append(dict(branch=name, cutoff=cutoff, first_N=n,
                             trial=key, kurtosis=result['kurt_mean'],
                             curvature=result['curvature'],
                             saddle_k=upper['saddle_k'],
                             saddle_curvature=upper['curvature'],
                             force_lower=lower['force'],
                             force_upper=upper['force']))

    frame = pd.DataFrame(rows)
    frame.to_csv(BASE / 'thresholds.csv', index=False)
    print(frame.to_string(index=False))


def gray_endpoint():
    rows = []

    for cutoff, reference in [(20, 184), (32, 185)]:
        folder = BASE / f'L{cutoff}'
        prefix = f'fold_X{reference}_'
        last = read(folder / f'{prefix}185.json')
        after = read(folder / f'{prefix}186.json')
        check = read(folder / 'check_X185.json')
        assert last['force'] * last['rate'] < 0
        assert after['force'] * after['rate'] > 0
        assert check['top'] < 0 < last['curvature']
        assert last['second'] < 0 and last['residual'] < 1e-8

        for n in (176, 180, 181, 182, 183, 184, 185):
            if cutoff == 32 and n == 181:
                continue

            name = 'U' if cutoff == 32 and n < 184 else 'X'
            data, = [read(p) for p in folder.glob(f'{name}{n}_from_*.json')]
            assert data['curvature'] < 0 and data['residual'] < 1e-8
            row = dict(cutoff=cutoff, N=n, maximum_k=data['kurt_mean'],
                       maximum_curvature=data['curvature'])

            if n == 185:
                assert abs(data['curvature'] - check['top']) < 1e-7
                row.update(force_185=last['force'], force_186=after['force'])

            if n >= reference:
                saddle = read(folder / f'{prefix}{n}.json')
                row.update(saddle_k=saddle['saddle_k'],
                           saddle_curvature=saddle['curvature'])
            elif cutoff == 20 and n >= 180:
                saddle, = [read(p) for p in folder.glob(f'SX{n}_from_*.json')
                           if read(p)['status'] == 'check']
                assert saddle['curvature'] > 0 > saddle['second']
                assert saddle['residual'] < 1e-8
                row.update(saddle_k=saddle['kurt_mean'],
                           saddle_curvature=saddle['curvature'])

            rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(BASE / 'gray_endpoint.csv', index=False)
    print(frame.to_string(index=False))


if __name__ == '__main__':
    series()
    thresholds()
    gray_endpoint()
