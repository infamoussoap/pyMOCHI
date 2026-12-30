"""Find and classify stationary points for vortex field 11 at N = 256."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/field11_n256'
sys.path.insert(0, str(ROOT / 'python'))
import step6_theory as T


def lean_model():
    args = sys.argv

    try:
        sys.argv = ['step12_cutoff.py', 'report']
        from step12_cutoff import lean
    finally:
        sys.argv = args

    return lean(T)


class SearchModel(lean_model()):
    """Use a high-precision approximate solve only during root finding.

    Solve for T = D diag(s) D^-1 directly. The off-diagonal Hessian
    uses T_ij T_ji and its diagonal follows from translation invariance.
    The original evaluator checks the final entropy, gradient and Hessian.
    """

    def __init__(self, z, lam):
        import flint
        self.f, self.N, self.s = flint, z.N, np.sort(lam)
        self.bits = 2100
        self.D = []

        for l, m in T.LM:
            j = abs(m)
            d = z.V[j, :z.N - j, l - j] * (1 if m >= 0 else -1j)
            d = d * np.sqrt(z.N / (np.vdot(d, d).real * (2 if m else 1)))
            self.D.append((j, d))

    def _derivatives(self, a, hess):
        timer = time.time()
        fl = self.f
        n = self.N
        x = [fl.arb(n * float(v)) for v in a]
        s = [fl.arb(float(v)) for v in self.s]
        # Equilibrate the exponential matrix by diagonal scalings. This
        # conjugates T, leaving its diagonal and T_ij T_ji unchanged.
        r = [fl.arb(0)]

        for i in range(1, n):
            r.append(r[-1] + (x[i] - x[i - 1]) * (s[i] + s[i - 1]) / 2)

        c = [u * v - t for u, v, t in zip(x, s, r)]
        d = fl.arb_mat([[(u * v - p - q).exp() for v, p in zip(x, r)]
                        for u, q in zip(s, c)])
        first = fl.arb_mat([[d[i, j] * s[i] for j in range(n)]
                            for i in range(n)])
        t = d.solve(first, algorithm='approx').transpose()
        g = np.empty(n)
        h = np.zeros((n, n))

        for i in range(n):
            u = t[i, i]

            for j in range(n):
                if i == j:
                    continue

                inv = 1 / (x[i] - x[j])
                u -= inv

                if j < i:
                    h[i, j] = h[j, i] = float(-t[i, j] * t[j, i] - inv ** 2)

            g[i] = float(u)

        np.fill_diagonal(h, -h.sum(1))

        print('solver', self.bits, round(time.time() - timer, 2),
              'trace', g.sum(), 'max Hessian', abs(h).max(), flush=True)

        if (not np.isfinite(g).all() or not np.isfinite(h).all()
                or abs(g.sum() - sum(self.s)) > 1e-10
                or abs(h).max() > 1):
            return None

        value = self.log_partition(d, x, s)
        return None if value is None else (value, g, h)

    def log_partition(self, d, x, s):
        # Root searches need only the gradient and Hessian.
        return np.nan


def initialize(label, energy):
    seed_name = label.removesuffix('_matched')

    with np.load(OUT / f'{seed_name}.npz') as data:
        if 'h' in data:
            h = np.zeros_like(T.LAM)
            h[:len(data['h'])] = data['h']
            return h, float(data['b'])

        seed = data['w']

    w = np.zeros_like(T.LAM)
    w[:len(seed)] = seed
    w *= np.sqrt(energy / T.energy(w))
    b = 13.5
    return b * w / T.LAM, b


def run(label, bits):
    start = time.time()
    z, lam, energy = T.problem(256, 11)
    model = SearchModel(z, lam)
    model.bits = bits
    model.f.ctx.threads = 2
    h, b = initialize(label, energy)
    name = f'{label}_L{T.LMAX}'
    print(label, energy, b, time.time() - start, flush=True)

    def evaluate(h):
        model.bits = max(bits, model.bits)
        v = model(h)
        w = v[1]
        print('elapsed %.1f bits %d k %.7f energy %.2e L1 %.2e' %
              (time.time() - start, model.bits, T.layout(w)['kurt_mean'],
               T.energy(w) / energy - 1, abs(w[:3]).max()), flush=True)
        return v

    if label != 'low_c' and '_L' not in label:
        basis = np.zeros((len(h), 4))
        basis[:, 3] = h / b
        basis[:3, :3] = np.eye(3)
        x = np.array([0., 0., 0., b])

        for _ in range(3):
            _, w, C = evaluate(basis @ x)
            residual = basis.T @ w
            residual[3] -= 2 * energy
            x -= np.linalg.solve(basis.T @ C @ basis, residual)

        h, b = basis @ x, x[3]

    q = T.finish(evaluate, h, b, energy, n=18)

    if q is None:
        raise RuntimeError('No stationary point found')

    h, b, _, w, C = q
    e, v = T.curvature(b, w, C)
    np.savez(OUT / f'{name}.npz', h=h, b=b, w=w, C=C, modes=v[:, :10], e=e)
    print('root', b, T.layout(w), e[:10], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--bits', type=int, default=1700)
    args = parser.parse_args()
    run(args.label, args.bits)
