"""Step 6, theory: the most likely large-scale states with every vorticity invariant, the energy and zero angular momentum fixed.

  python3 python/step6_theory.py run      --workers W      all searches; finished ones are skipped, so repeat it to resume
  python3 python/step6_theory.py analyze                   prints the tables

Two versions of the entropy, both with the eigenvalues of the starting matrix as the vorticity values, each with the same share 1/N:
  mrs      Miller, Robert and Sommeria: independent mixing at every point.  Same problem as Ryono and Ishioka (2024, doi 10.1088/1873-7005/ad9a75), other solver.
  matrix   the same for matrices: the volume of the unitary orbit, from the Harish-Chandra-Itzykson-Zuber determinant at this N.  It is what
           Zeitlin's model has, and it differs from mrs from the fourth moment on.  Needs python-flint.

Method.  w = mean vorticity, in real spherical harmonics of degree 1..LMAX.  h = field conjugate to w.  G(h) = log-partition function per cell, so
w = dG/dh and S = G - <h, w>, with N^2 cells.  A most likely state solves  h = b (-Laplacian)^{-1} w + (c . x),  energy(w) = E,  no degree 1 part in w.
Each search starts from its own pattern and climbs in entropy (Turkington and Whitaker's iteration), then Newton's method finishes it.
A solution counts as a local maximum if the second variation of S on the constraint surface has no positive direction apart from the three rotations.
S is multiplied by N^2 for reporting: a difference of 1 is a factor e in probability, before fluctuation factors.
"""
import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeitlin import Zeitlin

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LMAX = int(os.environ.get('LMAX', 20))
_xg, _wg = np.polynomial.legendre.leggauss(64)


def harmonics(ct, ph, lmax):
    """real spherical harmonics with mean square 1 over the sphere, degrees 1..lmax; returns (points, modes) and the (l, m) list; m < 0 is the sine"""
    st = np.sqrt(1 - ct ** 2)
    Y, lm = [], []
    for m in range(lmax + 1):
        p = np.ones_like(ct)
        for q in range(1, m + 1):
            p = p * st * math.sqrt((2 * q + 1) / (2 * q))
        q0, q1 = np.zeros_like(ct), p
        for l in range(m, lmax + 1):
            if l > m:
                f = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                g = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1)) if l > m + 1 else 0
                q0, q1 = q1, f * (ct * q1 - g * q0)
            if l == 0:
                continue
            if m == 0:
                Y.append(q1); lm.append((l, 0))
            else:
                Y.append(q1 * np.cos(m * ph) * math.sqrt(2)); lm.append((l, m))
                Y.append(q1 * np.sin(m * ph) * math.sqrt(2)); lm.append((l, -m))
    o = sorted(range(len(lm)), key=lambda i: (lm[i][0], lm[i][1]))
    return np.stack([Y[i] for i in o], -1), [lm[i] for i in o]


CT, PH = [a.ravel() for a in np.meshgrid(_xg, np.arange(128) * 2 * np.pi / 128, indexing='ij')]
WT = np.repeat(_wg / 2 / 128, 128)
Y, LM = harmonics(CT, PH, LMAX)
DEG = np.array([l for l, m in LM])
LAM = DEG * (DEG + 1.0)


class TooFar(Exception):
    pass


class MRS:
    """G, w and dw/dh for independent mixing.  The chemical potentials of the levels are eliminated by Newton's method."""
    def __init__(self, z, lam):
        self.s, self.K, self.a = lam, len(lam), np.zeros(len(lam))

    def __call__(self, h, hess=True):
        s, K, f = self.s, self.K, Y @ h
        a = self.a
        def val(a):
            e = a + f[:, None] * s
            m = e.max(1); p = np.exp(e - m[:, None]); Z = p.sum(1)
            return WT @ (m + np.log(Z)) - a.mean(), p / Z[:, None]
        v, p = val(a)
        for _ in range(200):
            q = WT @ p
            g = q - 1 / K
            if np.abs(g).max() * K < 1e-12:
                break
            H = np.diag(q) - (p * WT[:, None]).T @ p
            d = -np.linalg.solve(H + np.ones((K, K)) / K + (1e-15 + min(.01 / K, np.abs(g).max())) * np.eye(K), g); d -= d.mean()   # last term: 0 at the solution, keeps far-off points solvable
            t = 1.0
            while True:
                v1, p1 = val(a + t * d)
                if v1 <= v + 1e-4 * t * (g @ d) + 1e-14 or t < 1e-6:
                    break
                t /= 2
            a, v, p = a + t * d, v1, p1
        self.a = a
        m1 = p @ s
        w = Y.T @ (WT * m1)
        if not hess:
            return v, w, None
        r = Y * np.sqrt(WT * np.maximum(p @ s ** 2 - m1 ** 2, 0))[:, None]; C = r.T @ r
        B = (Y * WT[:, None]).T @ (p * (s - m1[:, None]))                    # d w / d a
        H = np.diag(WT @ p) - (p * WT[:, None]).T @ p + np.ones((K, K)) / K + 1e-15 * np.eye(K)
        return v, w, C - B @ np.linalg.solve(H, B.T)


def basis_matrices(z):
    """the matrices of the harmonics Y, normalised to tr(M M) / N = 1, in the same order; the field of a matrix W has coefficients tr(M W) / N"""
    N, out = z.N, []
    for l, m in LM:
        c = np.zeros((N, N), complex)
        c[abs(m), l - abs(m)] = 1 if m == 0 else (1 if m > 0 else -1j)
        out.append(z.from_diagonals(np.einsum('mij,mj->mi', z.V, c)))
        out[-1] = out[-1] * math.sqrt(N / np.vdot(out[-1], out[-1]).real)
    return np.array(out)


class Matrix:
    """The same for the unitary orbit: G(h) = log of the integral of exp(N tr(A U diag(lam) U^dagger)) over U, divided by N^2, A = sum h M."""
    def __init__(self, z, lam):
        import flint
        self.f, self.N, self.s, self.M = flint, z.N, np.sort(lam), basis_matrices(z)
        self.bits = 1000

    def _derivatives(self, a, hess):
        """log of the integral / N^2, and the first and second derivatives of that log in x = N a; None if the working precision is too low"""
        fl, N = self.f, self.N
        x, s = [fl.arb(N * float(v)) for v in a], [fl.arb(float(v)) for v in self.s]
        D = fl.arb_mat([[(u * v).exp() for v in s] for u in x]); R = D.inv(); d = D.det()
        lg = (d if d > 0 else -d).log()
        for i in range(N):
            for j in range(i):
                lg -= (x[i] - x[j]).log() + (s[i] - s[j]).log()
        S1 = fl.arb_mat([[D[i, j] * s[j] for j in range(N)] for i in range(N)]); T = S1 * R
        inv = [[1 / (x[i] - x[j]) if i != j else fl.arb(0) for j in range(N)] for i in range(N)]
        g = [T[i, i] - sum(inv[i], fl.arb(0)) for i in range(N)]
        out = [lg] + g
        if hess:
            T2 = fl.arb_mat([[S1[i, j] * s[j] for j in range(N)] for i in range(N)]) * R
            H = [[-T[i, j] * T[j, i] - inv[i][j] ** 2 if i != j else T2[i, i] - T[i, i] ** 2 + sum((v * v for v in inv[i]), fl.arb(0)) for j in range(N)] for i in range(N)]
            out += [v for r in H for v in r]
        if not all(v.is_finite() for v in out) or max(float(v.rad()) for v in out) > 1e-13:
            return None
        cst = sum(math.lgamma(p + 1) for p in range(1, N))
        f = lambda v: float(v.mid())
        return (f(lg) + cst) / N ** 2, np.array([f(v) for v in g]), np.array([[f(v) for v in r] for r in H]) if hess else None

    def __call__(self, h, hess=True):
        fl, N = self.f, self.N
        A = np.einsum('k,kij->ij', h, self.M); a, V = np.linalg.eigh((A + A.conj().T) / 2)
        if np.diff(a).min() < 1e-13:
            a = a + 1e-12 * np.arange(N)
        b0 = self.bits
        while True:                                             # more digits until every entry is certain to 1e-13
            fl.ctx.prec = self.bits
            try:
                r = self._derivatives(a, hess)
            except (ZeroDivisionError, ValueError):
                r = None
            if r is not None:
                break
            self.bits = int(self.bits * 1.25)
            if self.bits > 12000:                               # only far from any solution: the caller takes a shorter step
                self.bits = b0; raise TooFar
        if self.bits == b0:
            self.bits = max(1000, int(.98 * b0))
        G, g, H2 = r
        X = np.einsum('ia,kij,jb->kab', V.conj(), self.M, V, optimize=True)    # M in the eigenbasis of A
        w = np.einsum('kaa,a->k', X, g).real / N
        if not hess:
            return G, w, None
        dg = np.einsum('kaa->ka', X).real
        df = a[:, None] - a[None]; np.fill_diagonal(df, 1)
        Q = (g[:, None] - g[None]) / df; near = abs(df) < 1e-6; hd = np.diag(H2)
        Q[near] = (N * ((hd[:, None] + hd[None]) / 2 - H2))[near]; np.fill_diagonal(Q, 0)
        # dW = V (diag(N H2 da) + Q * X) V^dagger for A -> A + dh M;  w = tr(M W) / N
        C = dg @ H2 @ dg.T + np.einsum('kab,ab,lab->kl', X.conj(), Q, X, optimize=True).real / N
        return G, w, (C + C.T) / 2


MODELS = {'mrs': MRS, 'matrix': Matrix}


def energy(w):
    return (w ** 2 / LAM).sum() / 2


def climb(model, w, E, n):
    """n rounds of: the state of highest entropy with <psi_old, w> = E + E(w_old), which has at least the energy E and never less entropy"""
    L1 = DEG == 1
    x = np.array([4.0 / math.sqrt(2 * E) * .3, 0, 0, 0])
    for k in range(n):
        psi = w / LAM
        D = np.zeros((len(LM), 4)); D[:, 0] = psi; D[L1, 1:] = np.eye(3)
        c = np.array([E + energy(w), 0, 0, 0])
        G, v, C = model(D @ x)
        for _ in range(60):                                     # Newton for the four multipliers, a convex problem
            r = D.T @ v - c
            if np.abs(r).max() < 1e-7:
                break
            d = -np.linalg.solve(D.T @ C @ D, r); t = min(1.0, 3 / max(np.abs(D @ d).max(), 1e-300))
            f0 = G - c @ x
            while True:
                try:
                    G1, v1, C1 = model(D @ (x + t * d))
                except TooFar:
                    t /= 2; continue
                if G1 - c @ (x + t * d) <= f0 + 1e-4 * t * (r @ d) + 1e-13 or t < 1e-8:
                    break
                t /= 2
            x = x + t * d; G, v, C = G1, v1, C1
        step = np.abs(v - w).max(); w = v
        if step < 1e-9:
            break
    return D @ x, x[0], w


def finish(model, h, b, E, n=40):
    """Newton's method for the stationary state nearby; returns (h, b, G, w, C) or None"""
    L1, K = DEG == 1, len(LM)
    G, w, C = model(h)
    def resid(h, b, w):
        r = h - b * w / LAM; r[L1] = w[L1]
        return np.r_[r, (energy(w) - E) / E]
    R = resid(h, b, w)
    for _ in range(n):
        if np.abs(R).max() < 1e-8:
            return h, b, G, w, C
        J = np.zeros((K + 1, K + 1))
        J[:K, :K] = np.eye(K) - b * C / LAM[:, None]; J[:K, K] = -w / LAM
        J[:3, :K] = C[L1]; J[:3, K] = 0                         # degree 1 comes first in LM
        J[K, :K] = (w / LAM) @ C / E
        d = -np.linalg.lstsq(J, R, rcond=1e-6)[0]
        t = min(1.0, .3 / max(np.abs(d[:K]).max(), 1e-300))
        while True:
            try:
                m = model(h + t * d[:K]); R1 = resid(h + t * d[:K], b + t * d[K], m[1])
                if np.linalg.norm(R1) < (1 - .1 * t) * np.linalg.norm(R):
                    break
            except TooFar:
                pass
            t /= 2
            if t < 1e-3:
                return None
        h, b, R = h + t * d[:K], b + t * d[K], R1
        G, w, C = m
    return None


def curvature(b, w, C):
    """eigenvalues and directions of the second variation of S at fixed energy and zero angular momentum, the largest first"""
    K = len(LM); P = np.linalg.inv(C)
    M = -P + b * np.diag(1 / LAM)
    A = np.zeros((K, 4)); A[:3, :3] = np.eye(3); A[:, 3] = w / LAM
    q = np.linalg.qr(A, mode='complete')[0][:, 4:]
    s = np.sqrt(LAM)                                            # any positive metric gives the same number of positive directions
    e, v = np.linalg.eigh(q.T @ M @ q)
    return e[::-1], (q @ v)[:, ::-1]


_fx, _fw = np.polynomial.legendre.leggauss(48)
_c, _p = [a.ravel() for a in np.meshgrid(_fx, np.arange(96) * 2 * np.pi / 96, indexing='ij')]
FW = np.repeat(_fw / 2 / 96, 96)
FX = np.stack([np.sqrt(1 - _c ** 2) * np.cos(_p), np.sqrt(1 - _c ** 2) * np.sin(_p), _c], -1)
_grid = {}


def fine(lmax):
    if lmax not in _grid:
        y, lm = harmonics(_c, _p, lmax); _grid[lmax] = y, np.array([l for l, m in lm])
    return _grid[lmax]


FY = fine(LMAX)[0]


def layout(w, lmax=LMAX):
    """rotation-free description of a field given by its harmonics of degree 1..lmax: shape of its l = 2 part, and the smoothed vorticity at both ends of
    the axes of that part.  shape = sqrt(6) tr Q^3 / (tr Q^2)^(3/2): +1 positive caps with a negative belt, 0 even quadrupole, -1 the reverse"""
    y, deg = fine(lmax); lam = deg * (deg + 1.0); g = w * np.exp(-lam / 64)
    f = y[:, deg == 2] @ g[deg == 2]
    S = (FX * (FW * f)[:, None]).T @ FX; S -= np.eye(3) * np.trace(S) / 3
    e, v = np.linalg.eigh(S); e, v = e[::-1], v[:, ::-1]
    u = np.r_[v.T, -v.T]
    q = harmonics(np.clip(u[:, 2], -1, 1), np.arctan2(u[:, 1], u[:, 0]), lmax)[0] @ g
    f = y @ g; share = [(w[deg == l] ** 2).sum() / (l * (l + 1)) / (w ** 2 / lam).sum() for l in (2, 3, 4)]
    d = dict(shape=math.sqrt(6) * (e ** 3).sum() / (e ** 2).sum() ** 1.5, pos1=max(q[0], q[3]), pos2=min(q[0], q[3]), neg1=min(q[2], q[5]), neg2=max(q[2], q[5]),
             mid=(q[1] + q[4]) / 2, share2=share[0], share3=share[1], share4=share[2], kurt_mean=(FW @ f ** 4) / (FW @ f ** 2) ** 2)
    return {k: float(x) for k, x in d.items()}


def turns(w):
    """d w / d angle for rotations about the three axes"""
    st = np.sqrt(1 - _c ** 2); X = np.stack([st * np.cos(_p), st * np.sin(_p), _c], -1); out = []
    for ax in np.eye(3):
        f = []
        for e in (1e-4, -1e-4):
            R = X * math.cos(e) + np.cross(ax, X) * math.sin(e) + np.outer(X @ ax, ax) * (1 - math.cos(e))
            f.append(harmonics(np.clip(R[:, 2], -1, 1), np.arctan2(R[:, 1], R[:, 0]), LMAX)[0] @ w)
        out.append(FY.T @ (FW * (f[0] - f[1])) / 2e-4)
    return np.array(out)


def fluctuation(b, w, C):
    """log of the Gaussian factor beside exp(N^2 S), up to a constant shared by all states: spread around the state, constraint surface, rotations"""
    e = curvature(b, w, C)[0]; e = e[np.argsort(abs(e))[3:]]    # without the three rotations
    if (e > 0).any():
        return math.nan
    r = turns(w)
    return -.5 * np.log(-e).sum() - .5 * np.linalg.slogdet(C)[1] - math.log(np.linalg.norm(w / LAM)) + .5 * np.linalg.slogdet(r @ r.T)[1]


# ---- searches ----
# (model, N, field, number of starts).  field 15 first.
PLAN = [('matrix', 128, 15, 8), ('matrix', 96, 15, 8), ('matrix', 64, 15, 8), ('matrix', 48, 15, 8)] + [('matrix', 96, s, 4) for s in range(1, 17) if s != 15] \
    + [('mrs', N, 15, 8) for N in (48, 64, 96, 128)] + [('mrs', 96, s, 4) for s in range(1, 17) if s != 15]


def problem(N, s):
    """eigenvalues and energy of family B's field s at size N"""
    from start_fields import blob_field
    z = Zeitlin(N); W = blob_field(z, 3000 + s)
    return z, np.linalg.eigvalsh(W), float(z.energy(W))


def pattern(k, E):
    """start 0 is an even quadrupole; the others are random, with more or less of degree 3 to make them lopsided"""
    r = np.random.default_rng([66, k]); a3 = (0, .3, .6, 1.)[k % 4]
    w = r.normal(size=len(LM)) * np.where(DEG == 2, 1, np.where(DEG == 3, a3, 0))
    return w * math.sqrt(E / energy(w))


def search(j, rounds=8, cycles=8):
    """climb, finish, and if the result is only a saddle, step off it along its rising direction and go on.  Returns every stationary state met."""
    kind, N, s, k = j; z, lam, E = problem(N, s); m = MODELS[kind](z, lam); found = []
    if kind == 'mrs':
        rounds = 15
    w = pattern(k, E)
    for c in range(cycles):
        h, b, w = climb(m, w, E, rounds)
        q = finish(m, h, b, E)
        if q is None:
            continue
        h1, b1, G, w1, C = q; e, v = curvature(b1, w1, C); up = int((e > 1e-6 * abs(e[-1])).sum())
        d = layout(w1); d.update(S=float((G - h1 @ w1) * N * N), rising=up, softest=float(e[np.argsort(abs(e))[3:]].max()), b=float(b1), fluct=float(fluctuation(b1, w1, C)), w=w1.tolist())
        found.append(d)
        if up == 0:
            break
        again = sum(abs(d['S'] - x['S']) < 1e-3 for x in found)   # back at the same saddle: step off it further
        w = w1 + .025 * 2 ** again * np.linalg.norm(w1) * v[:, 0]; w = w * math.sqrt(E / energy(w))
    return found


def path(a, j):
    return os.path.join(a.out, '%s_N%d_seed%d_start%d.json' % j)


def one(x):
    a, j = x; import json
    if os.path.exists(path(a, j)):
        return 'already done'
    t = time.time(); f = search(j)
    with open(path(a, j) + '.part', 'w') as h:
        json.dump(dict(seconds=time.time() - t, found=f), h)
    os.replace(path(a, j) + '.part', path(a, j))
    return '%s | %.0f s' % ('  '.join('S N^2 %.3f%s' % (d['S'], ' saddle' if d['rising'] else '') for d in f) or 'NOT CONVERGED', time.time() - t)


def jobs(a):
    J = [(m, N, s, k) for m, N, s, n in PLAN for k in range(n)]
    return [j for j in J if (not a.models or j[0] in a.models.split(',')) and (not a.sizes or str(j[1]) in a.sizes.split(',')) and (not a.fields or str(j[2]) in a.fields.split(','))]


def run(a):
    os.makedirs(a.out, exist_ok=True); J, ok, t0 = jobs(a), 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        F = {ex.submit(one, (a, j)): j for j in J}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%s%s | %s' % ('FAILED ' if e else '', os.path.basename(path(a, F[f]))[:-5], repr(e) if e else f.result()), flush=True)
    print('%d of %d searches finished, %.0f s' % (ok, len(J), time.time() - t0))
    if ok < len(J):
        sys.exit(1)
    print('ALL DONE')


KEYS = 'kurt_mean', 'share2', 'shape', 'pos1', 'pos2', 'neg1', 'neg2', 'mid'


def analyze(a):
    import json
    J = jobs(a); miss = [j for j in J if not os.path.exists(path(a, j))]
    if miss:
        sys.exit('STOP: %d searches are missing' % len(miss))
    rows = []
    print('Every different state found.  S is N^2 times the entropy, relative to the best state; odds also has the fluctuation factor, relative to the best local maximum.')
    for m, N, s in dict.fromkeys(j[:3] for j in J):
        R = [json.load(open(path(a, j))) for j in J if j[:3] == (m, N, s)]; U = []
        for r in R:
            for i, d in enumerate(r['found']):
                same = [u for u in U if abs(u['S'] - d['S']) < .02 and all(abs(u[q] - d[q]) < .02 for q in KEYS)]
                if same:
                    same[0]['hits'] += i == len(r['found']) - 1
                else:
                    d['hits'] = int(i == len(r['found']) - 1); U.append(d)
        U.sort(key=lambda d: -d['S']); top = [d for d in U if d['rising'] == 0]
        print('\n%s N=%d field %d: %d local maxima, %d saddles, %d starts%s' % (m, N, s, len(top), len(U) - len(top), len(R), ', %d WITHOUT A MAXIMUM' % sum(not r['found'] or r['found'][-1]['rising'] > 0 for r in R) if any(not r['found'] or r['found'][-1]['rising'] > 0 for r in R) else ''))
        for d in U:
            rel = d['S'] - U[0]['S']; od = d['S'] + d['fluct'] - top[0]['S'] - top[0]['fluct'] if d['rising'] == 0 else math.nan
            print('    %-8s S %+8.3f  odds %+7.2f  reached by %d  softest %+.4f | kurtosis of mean %.2f  l=2 share %.3f  shape %+.2f | positive %.2f %.2f  negative %.2f %.2f  middle %.2f' % (
                ('maximum' if d['rising'] == 0 else 'saddle%d' % d['rising'], rel, od, d['hits'], d['softest']) + tuple(d[q] for q in KEYS)))
            rows.append([m, N, s, d['rising'], '%.4f' % d['S'], '%.4f' % rel, '%.3f' % od, d['hits']] + ['%.4f' % d[q] for q in KEYS])
    with open(os.path.join(a.out, 'states.csv'), 'w', newline='') as f:
        c = csv.writer(f); c.writerow(['model', 'N', 'field', 'rising_directions', 'S_N2', 'S_N2_minus_best', 'log_odds', 'reached_by', *KEYS]); c.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['run', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--out', default=os.path.join(ROOT, 'results', 'step6', 'theory'))
    p.add_argument('--models', default='', help='only these, for example mrs'); p.add_argument('--sizes', default=''); p.add_argument('--fields', default='')
    a = p.parse_args()
    {'run': run, 'analyze': analyze}[a.what](a)
