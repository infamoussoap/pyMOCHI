"""Continue the field 11 stationary flows to other matrix dimensions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
import time

import numpy as np

from field11_search import OUT, T, SearchModel

BASE = OUT.parent / 'field11_branches'
L = T.LMAX
FOLDER = BASE / f'L{L}'


def filename(branch, size):
    if size == 256 and branch in ('A', 'B', 'C', 'D', 'S'):
        peaks = json.loads((OUT / 'peaks.json').read_text())
        labels = dict(zip('ABCD', peaks, strict=True))
        labels['S'] = 'low_a'
        suffix = '_L20' if L == 20 else '_L20_L32'
        return OUT / f'{labels[branch]}{suffix}.npz'

    return FOLDER / f'{branch}{size}.npz'


def start(branch, size):
    if branch.startswith('@') and L > 20:
        with np.load(BASE / 'L20' / f'{branch[1:]}{size}.npz') as z:
            h = np.zeros_like(T.LAM)
            w = np.zeros_like(T.LAM)
            h[:len(z['h'])] = z['h']
            w[:len(z['w'])] = z['w']
            return h, float(z['b']), w

    with np.load(filename(branch, size)) as z:
        return z['h'], float(z['b']), z['w']


def model_at(size):
    z, lam, energy = T.problem(size, 11)
    model = SearchModel(z, lam)
    model.f.ctx.threads = 1
    model.bits = max(400, round(size * 6.55))
    return model, energy


def residual(h, b, w, energy):
    r = h - b * w / T.LAM
    r[:3] = w[:3]
    return np.r_[r, T.energy(w) / energy - 1]


def jacobian(b, w, C, energy):
    k = len(w)
    J = np.zeros((k + 1, k + 1))
    J[:k, :k] = np.eye(k) - b * C / T.LAM[:, None]
    J[:k, k] = -w / T.LAM
    J[:3, :k] = C[:3]
    J[:3, k] = 0
    J[k, :k] = (w / T.LAM) @ C / energy
    return J


def correct(model, energy, h, b, steps):
    best = np.inf
    bits = model.bits
    rotation = T.turns(h)
    rotation[:, :3] = 0
    gauge = np.pad(np.linalg.qr(rotation.T)[0], [(0, 1), (0, 0)])

    for i in range(steps):
        model.bits = max(bits, model.bits)
        _, w, C = model(h)
        r = residual(h, b, w, energy)
        norm = np.linalg.norm(r)
        print(i, norm, T.layout(w)['kurt_mean'], flush=True)

        if abs(r).max() < 3e-9:
            return h, b, w, C, abs(r).max()

        if i > 1 and norm > max(1e-4, best * 15):
            break

        best = min(best, norm)
        J = jacobian(b, w, C, energy)
        # Fix the orientation throughout this step. At a root the three
        # extra multipliers vanish by rotational symmetry.
        border = np.block([[J, gauge], [gauge.T, np.zeros((3, 3))]])
        d = -np.linalg.solve(border, np.r_[r, np.zeros(3)])[:-3]

        if np.linalg.norm(d[:-1]) > .11:
            break

        h = h + d[:-1]
        b = b + d[-1]


def classify(b, w, C):
    axes = np.column_stack((np.eye(len(w), 3), w / T.LAM, T.turns(w).T))
    q = np.linalg.qr(axes, mode='complete')[0][:, 7:]
    H = b * np.diag(1 / T.LAM) - np.linalg.inv(C)
    e, v = np.linalg.eigh(q.T @ H @ q)
    return e[::-1], q @ v[:, -1]


def trial(branch, origin, size, steps, target):
    t = time.time()
    h, b, ref = start(branch, origin)
    model, energy = model_at(size)
    solution = correct(model, energy, h, b, steps)
    row = dict(branch=target, seed=branch, origin=origin, N=size, L=L)

    if solution is None:
        row.update(status='unresolved')
    else:
        h, b, w, C, error = solution
        e, soft = classify(b, w, C)
        sm = np.exp(-T.LAM / 64)
        gap = np.linalg.norm((w - ref) * sm) / np.linalg.norm(sm * ref)
        status = 'maximum' if e[0] < -1e-6 else 'check'
        row.update(status=status, curvature=float(e[0]), second=float(e[1]),
                   residual=float(error), move=float(gap), b=float(b),
                   **T.layout(w))

        np.savez(filename(target, size), h=h, b=b, w=w, e=e, soft=soft)

    row.update(seconds=round(time.time() - t, 2))
    return row


def run(spec):
    branch, origin, size, steps, target = spec
    path = FOLDER / f'{target}{size}_from_{branch}{origin}'
    FOLDER.mkdir(parents=True, exist_ok=True)

    with path.with_suffix('.log').open('w') as f, redirect_stdout(f):
        row = trial(*spec)

    path.with_suffix('.json').write_text(json.dumps(row, indent=2))
    print(L, target, origin, size, row['status'],
          *(round(row.get(k, 0), 6) for k in
            ('kurt_mean', 'curvature', 'move', 'seconds')), flush=True)
    return row


def trace(spec):
    name, numbers, steps = spec
    branch, _, target = name.partition('=')
    target = target or branch
    origin = numbers[0]

    for size in numbers[1:]:
        if filename(target, size).exists():
            raise FileExistsError(filename(target, size))

        row = run((branch, origin, size, steps, target))

        if row['status'] != 'maximum' or row['move'] > .045:
            break

        branch, origin = target, size


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', help='A:256:224 or A=X:256:192')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=7)
    args = parser.parse_args()
    jobs = []

    for arg in args.paths:
        lead, *sizes = arg.split(':')

        for name in lead.split(','):
            jobs.append((name, list(map(int, sizes)), args.steps))

    with ProcessPoolExecutor(min(8, args.workers)) as pool:
        list(pool.map(trace, jobs))
