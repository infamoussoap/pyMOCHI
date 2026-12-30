"""Probe a local fold by fixing displacement along the softest mode."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json

import numpy as np

from field11_track import FOLDER, T, classify, correct, filename, jacobian
from field11_track import model_at, residual, start


def profile(model, energy, w0, basis, x, offset):
    k = len(w0)
    bits = model.bits

    for _ in range(9):
        model.bits = max(model.bits, bits)
        h, b = x[:k], x[k]
        _, w, C = model(h)
        r = residual(h, b, w, energy)
        r[:k] -= basis @ x[k + 1:]
        r = np.r_[r, basis.T @ (w - w0)]
        r[-1] -= offset

        J = jacobian(b, w, C, energy)
        U = np.vstack([basis, np.zeros((1, 4))])
        V = np.column_stack([basis.T @ C, np.zeros((4, 1))])
        matrix = np.block([[J, -U], [V, np.zeros((4, 4))]])

        if abs(r).max() < 1e-10:
            rhs = np.zeros_like(r)
            rhs[-1] = 1.
            tangent = np.linalg.solve(matrix, rhs)
            row = dict(offset=float(offset), force=float(x[-1]),
                       slope=float(tangent[-1]), error=float(abs(r).max()))
            print(row, flush=True)
            return row, x, tangent

        x = x - np.linalg.solve(matrix, r)

    raise ValueError('Constrained profile did not converge')


def scan(branch, size, other):
    h, b, w = start(branch, size)

    with np.load(filename(branch, size)) as data:
        soft = data['soft']

    turns = T.turns(w).T
    turns[:3] = 0
    basis = np.linalg.qr(np.column_stack([turns, soft]))[0]
    x = np.r_[h, b, np.zeros(4)]
    model, energy = model_at(other)
    points = []
    t = 0.

    # Find a turning point of the force using its analytic first derivative.
    # Its sign relative to the local curvature distinguishes a pair of
    # nearby stationary points from a local profile with no zero.
    for i in range(12):
        row, x, tangent = profile(model, energy, w, basis, x, t)
        points.append(row)
        slope = row['slope']

        if i == 0:
            delta = .001
        else:
            prev = points[-2]
            rate = (slope - prev['slope']) / (t - prev['offset'])

            if abs(slope) < 2e-5:
                break

            delta = np.clip(-slope / rate, -.004, .004)

        t += delta
        x = x + delta * tangent
    else:
        raise ValueError('No local turn')

    result = dict(branch=branch, origin=size, N=other, profile=points,
                  force=row['force'], rate=float(rate), offset=float(t))
    rad = -2 * row['force'] / rate

    if rad > 0:
        # Release the constraint near the second root. Test the full Hessian.
        trial = x - np.sign(rate) * np.sqrt(rad) * tangent
        q = correct(model, energy, trial[:len(w)], trial[len(w)], 7)

        if q is not None:
            h, b, w1, C, error = q
            e, _ = classify(b, w1, C)
            result.update(saddle_k=T.layout(w1)['kurt_mean'],
                          curvature=float(e[0]), second=float(e[1]),
                          residual=float(error))
            np.savez(FOLDER / f'pair_{branch}{size}_{other}.npz',
                     h=h, b=b, w=w1, e=e)

    return result


def run(arg):
    branch, base, target = arg.split(':')
    path = FOLDER / f'fold_{branch}{base}_{target}'

    with path.with_suffix('.log').open('w') as f, redirect_stdout(f):
        row = scan(branch, int(base), int(target))

    path.with_suffix('.json').write_text(json.dumps(row, indent=2))
    print(arg, {k: v for k, v in row.items() if k != 'profile'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+')
    args = parser.parse_args()

    with ProcessPoolExecutor(min(8, len(args.jobs))) as pool:
        list(pool.map(run, args.jobs))
