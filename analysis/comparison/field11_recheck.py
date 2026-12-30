"""Independently re-evaluate a branch endpoint with the HCIZ determinant."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from field11_search import lean_model
from field11_track import FOLDER, T, classify, residual, start


def check(spec):
    name, number = spec.split(':')
    size = int(number)
    h, b, old = start(name, size)
    z, lam, energy = T.problem(size, 11)
    model = lean_model()(z, lam)
    model.bits = 37 * size
    model.f.ctx.threads = 1
    G, w, C = model(h)
    e, _ = classify(b, w, C)
    tangent, _ = T.curvature(b, w, C)
    r = residual(h, b, w, energy)
    row = dict(N=size, branch=name, precision=model.f.ctx.prec,
               residual=float(abs(r).max()), diff=float(abs(w - old).max()),
               rotations=tangent[:3].tolist(), top=float(e[0]),
               min_response=float(np.linalg.eigvalsh(C)[0]),
               entropy=float(size ** 2 * (G - h @ w)), **T.layout(w))
    print(row, flush=True)
    assert row['diff'] < 1e-9 and row['residual'] < 1e-8
    assert abs(tangent[:3]).max() < 1e-7 and e[0] < -1e-5
    assert row['min_response'] > 0
    path = FOLDER / f'check_{name}{size}.json'
    path.write_text(json.dumps(row, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()

    with ProcessPoolExecutor(min(8, args.workers)) as pool:
        list(pool.map(check, args.jobs))
