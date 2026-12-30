"""Validate field 11 stationary points with the original HCIZ evaluator."""

import argparse
import json
import time

import numpy as np

from field11_search import T, OUT, lean_model


def check(model, label, energy):
    start = time.time()
    name = f'{label}_L{T.LMAX}'

    with np.load(OUT / f'{name}.npz') as p:
        h, b = p['h'], float(p['b'])
        prior_w, prior_c = p['w'], p['C']

    model.bits = 7300
    G, w, C = model(h)
    d = T.layout(w)
    s = (G - h @ w) * model.N ** 2
    residual = h - b * w / T.LAM
    eigen, _ = T.curvature(b, w, C)
    turns = T.turns(w)
    a = np.column_stack((np.eye(len(w), 3), w / T.LAM, turns.T))
    q = np.linalg.qr(a, mode='complete')[0][:, 7:]
    hessian = b * np.diag(1 / T.LAM) - np.linalg.inv(C)
    transverse = np.linalg.eigvalsh(q.T @ hessian @ q)
    d.update(label=label, cutoff=T.LMAX, N=model.N, S=float(s), b=b,
             precision=model.f.ctx.prec, seconds=time.time() - start,
             field_error=float(abs(prior_w - w).max()),
             response_error=float(abs(prior_c - C).max()),
             residual=float(abs(residual[3:]).max()),
             momentum=float(abs(w[:3]).max()),
             energy_error=float(abs(T.energy(w) / energy - 1)),
             constraint_rank=int(np.linalg.matrix_rank(a)),
             min_response=float(np.linalg.eigvalsh(C).min()),
             tangent_top=eigen[:7].tolist(),
             transverse_top=float(transverse[-1]),
             rising=int((transverse > 1e-7).sum()),
             fluct=float(T.fluctuation(b, w, C)) if transverse[-1] < 0
             else None)
    print(json.dumps(d), flush=True)
    assert max(d[k] for k in ('residual', 'momentum', 'energy_error',
                              'field_error', 'response_error')) < 1e-7
    assert d['constraint_rank'] == 7 and d['min_response'] > 0
    d['w'] = w.tolist()
    (OUT / f'{name}.json').write_text(json.dumps(d, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', nargs='+')
    args = parser.parse_args()
    z, lam, E = T.problem(256, 11)
    model = lean_model()(z, lam)
    model.f.ctx.threads = 1

    for name in args.labels:
        check(model, name, E)
