"""Step 6, sampling: which large-scale shapes make up the exact equilibrium of the 16 random-vortex fields (family B) at N = 96.

  python3 python/step6_sampler.py pilot   --workers W --price P     time a move at full load, project hours and dollars, stop if over --budget
  python3 python/step6_sampler.py run     --workers W               40 chains; finished ones are skipped, so repeat it to resume
  python3 python/step6_sampler.py analyze

Each chain is the constrained sampler of steps 1 to 5: every eigenvalue, the energy and zero angular momentum are fixed.  It starts from a state that
has the field's eigenvalues and energy but none of its history: the eigenvalues are laid out in order along a simple pattern, then scrambled by a random
rotation until the energy is right.  The two patterns are opposite shapes of the degree 2 part, positive poles with a negative belt (l2prolate) and the reverse (l2oblate).
  short   16 fields, both patterns, 3,000 moves each                     long   field 15, 4 chains from each pattern, 7,000 moves each
Every chain first makes 300 moves that tune the step.  The large-scale vorticity (degrees 1 to 16) is saved every 10 moves, and the full matrix at the end.

Fixed on 26 December 2026, before any of these chains ran (the two states of field 15 had been seen in step 3 and in one trial chain):
  burn-in     the first 500 moves of every chain are left out
  measured    kurtosis (smoothing 64), share of energy in degree 2, shape, and the difference between the two vortices of each sign.
              shape = sqrt(6) tr Q^3 / (tr Q^2)^(3/2) for the degree 2 part Q: +1 positive caps and negative belt, 0 even quadrupole, -1 the reverse
  states      Hartigan's dip test per field and quantity, against 999 one-state random series with the same autocorrelation.
              TWO STATES if p <= 0.001 in at least one quantity.  With 80 tests, chance gives about 0.08 such results.
  starts      STARTS DISAGREE if the two patterns' means differ by more than 3 standard errors: a chain may be stuck, or too short
  field 15    high state = kurtosis averaged over 50 moves above 7.75.  Its share comes from the 8 long chains, with a standard error from the scatter between them.
              A switch counts when that average goes from below 7.6 to above 7.9, or back.
"""
import argparse
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeitlin import Zeitlin
from step6_theory import harmonics, layout

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
EXE = os.environ.get('ZEITLIN_DUMP', os.path.join(ROOT, 'fast', 'zeitlin_fast_dump.' + platform.system()))
N, L, EVERY, TUNE, BURN = 96, 16, 10, 300, 500
PATTERNS = {'l2prolate': 1.0, 'l2oblate': -1.0}
JOBS = [(15, p, k, 7000) for k in range(1, 5) for p in PATTERNS] + [(s, p, 0, 3000) for s in range(1, 17) for p in PATTERNS]
NAMES = 'kurtosis', 'share2', 'shape', 'pos_gap', 'neg_gap'
_z = None


def model():
    global _z
    _z = _z or Zeitlin(N)
    return _z


def original(a, s):
    return np.fromfile(os.path.join(a.step3, 'B_N%d_seed%d_start.bin' % (N, s)), complex).reshape(N, N)


def fresh_start(z, W, sign, rng):
    """the eigenvalues of W along +-Y20 with 2% noise, then rotated by exp(i s H), H random, until the energy is that of W"""
    E, lam = float(z.energy(W)), np.linalg.eigvalsh(W)
    A = z.field({(2, 0): complex(sign)})
    G = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); H = (G + G.conj().T) / 2 / math.sqrt(N)
    w, U = np.linalg.eigh(A + .01 * np.abs(np.linalg.eigvalsh(A)).max() * H)
    W0 = (U * lam) @ U.conj().T; e, V = np.linalg.eigh(H)
    def turned(s):
        Q = (V * np.exp(1j * s * e)) @ V.conj().T
        return Q @ W0 @ Q.conj().T
    lo, hi = 0., .02
    while z.energy(turned(hi)) > E:
        lo, hi = hi, hi * 1.5
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if z.energy(turned(mid)) > E else (lo, mid)
    X = turned(hi)
    return (X + X.conj().T) / 2, E


def large_scale(z, D):
    """coefficients of a stack of matrices in the harmonics of step6_theory.py, degrees 1..L"""
    out = {}
    for m in range(L + 1):
        i = np.arange(N - m); c = D[:, i, i + m] @ z.V[m, :N - m, :L + 1 - m]
        for l in range(max(m, 1), L + 1):
            if m == 0:
                out[l, 0] = c[:, l].real / math.sqrt(N)
            else:
                out[l, m] = c[:, l - m].real * math.sqrt(2 / N); out[l, -m] = -c[:, l - m].imag * math.sqrt(2 / N)
    return np.stack([out[k] for k in sorted(out)], -1)


def base(a, j):
    return os.path.join(a.out, 'B_N%d_seed%d_%s_%d' % (N, j[0], j[1], j[2]))


def chain(a, j, moves=None, tune=TUNE):
    s, pat, k, n = j; o = base(a, j)
    if os.path.exists(o + '.npz'):
        return 'already done'
    z = model()
    X, E = fresh_start(z, original(a, s), PATTERNS[pat], np.random.default_rng([6, s, k, len(pat)]))
    X.tofile(o + '_start.bin')
    if os.path.exists(o + '.part_dump.bin'):
        os.remove(o + '.part_dump.bin')                         # the program appends to this file
    r = subprocess.run([EXE, '--N', str(N), '--init', o + '_start.bin', '--E', repr(E), '--burn', str(tune), '--eps', repr(.1 / N), '--steps', '10', '--traj', str(moves or n),
                        '--cdump', str(EVERY), '--seed', str(60000 + 100 * s + 10 * k + (pat == 'l2oblate')), '--out', o + '.part'], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    D = np.fromfile(o + '.part_dump.bin', np.complex64).reshape(-1, N, N)
    c = np.concatenate([large_scale(z, D[i:i + 100]) for i in range(0, len(D), 100)])
    t = np.genfromtxt(o + '.part.csv', delimiter=',', names=True)
    os.replace(o + '.part_final.bin', o + '_final.bin')
    with open(o + '.part.npz', 'wb') as f:
        np.savez(f, coef=c.astype(np.float32), log=r.stdout.strip(), **{q: t[q] for q in ('kurt_fixed64', 'kurt_fixed32', 'share_l2', 'constraint_error', 'enstrophy_drift')})
    os.remove(o + '.part_dump.bin'); os.remove(o + '.part.csv')
    os.replace(o + '.part.npz', o + '.npz')                     # last, so a file with this name is always complete
    return r.stdout.strip()


def _one(x):
    a, j, moves, tune = x
    return j, chain(a, j, moves, tune)


def pilot(a):
    b = argparse.Namespace(**vars(a)); b.out = os.path.join(a.out, 'pilot'); os.makedirs(b.out, exist_ok=True)
    for f in os.listdir(b.out):
        os.remove(os.path.join(b.out, f))
    J = [(i % 16 + 1, 'l2prolate', i // 16, 0) for i in range(max(16, a.workers))]
    with ProcessPoolExecutor(a.workers) as ex:
        sec = np.array([float(r.split('seconds=')[1]) for _, r in ex.map(_one, [(b, j, 100, 150) for j in J])])[:16] / 100
    load = [0.] * a.workers
    for s, p, k, n in JOBS:
        i = load.index(min(load)); load[i] += sec[s - 1] * (n + TUNE) / 3600
    wall = max(load) * 1.1
    print('%.0f ms per move (slowest field %.0f)' % (1e3 * sec.mean(), 1e3 * sec.max()))
    print('projected: %.1f core-hours, about %.2f hours with %d workers%s' % (sum(load), wall, a.workers, ', $%.2f' % (wall * a.price) if a.price else ''))
    if a.price and wall * a.price > a.budget:
        sys.exit('STOP: over the budget of $%.2f.  Ask James before going on.' % a.budget)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    J, ok, t0 = JOBS[::a.thin], 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        F = {ex.submit(_one, (a, j, max(100, int(j[3] * a.scale)), TUNE)): j for j in J}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(base(a, F[f])), e or f.result()[1], time.time() - t0), flush=True)
    print('%d of %d chains finished' % (ok, len(J)))
    if ok < len(J):
        sys.exit(1)
    print('ALL DONE')


# ---- analysis ----
def act(x):
    """integrated autocorrelation time, in records"""
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2 * n); r = np.fft.irfft(f * f.conj())[:n]; r /= r[0]
    t = 2 * np.cumsum(r) - 1
    return max(t[np.argmax(np.arange(n) > 5 * t)], 1.)


def dip(x):
    """Hartigan's dip statistic: distance of the sample's distribution from the nearest one-peaked distribution"""
    X = np.sort(x); n = len(X); lo, hi, D, y = 0, n - 1, 1., X.tolist()
    def hull(i, j, low):
        h = [i]
        for k in range(i + 1, j + 1):
            while len(h) > 1:
                a, b = h[-2], h[-1]; cr = (y[b] - y[a]) * (k - a) - (b - a) * (y[k] - y[a])
                if (cr <= 0) if low else (cr >= 0):
                    h.pop()
                else:
                    break
            h.append(k)
        return np.array(h)
    while True:
        g, l, r = hull(lo, hi, True), hull(lo, hi, False), np.arange(lo, hi + 1)
        G, U = np.interp(X[r], X[g], g), np.interp(X[r], X[l], l)
        dg, dl = np.interp(X[g], X[l], l) - g, l - np.interp(X[l], X[g], g)
        d = max(dg.max(), dl.max())
        if dg.max() >= dl.max():
            i = np.argmax(dg); nl = g[i]; nh = l[np.searchsorted(l, g[i])]
        else:
            i = np.argmax(dl); nh = l[i]; nl = g[np.searchsorted(g, l[i], side='right') - 1]
        if d + 1 <= D:
            return D / 2 / n
        a, b = r <= nl, r >= nh
        D = max(D, (r[a] - G[a]).max() + 1 if a.any() else 0, (U[b] - r[b]).max() + 1 if b.any() else 0)
        if (nl, nh) == (lo, hi) or nl >= nh or d <= D:
            return D / 2 / n
        lo, hi = nl, nh


def surrogate(x, rng):
    n = len(x); f = np.fft.rfft(np.r_[x - x.mean(), np.zeros(n)])
    a = np.fft.irfft(abs(f) ** 2)[:n] / n * np.linspace(1, 0, n)
    S = np.maximum(np.fft.rfft(np.r_[a, 0, a[:0:-1]]).real, 0)
    return np.fft.irfft(np.sqrt(S) * np.fft.rfft(rng.normal(size=2 * n)), 2 * n)[:n]


def read(a, j):
    """one row per saved state after burn-in: the five quantities, then the four vortex values and the middle axis"""
    f = np.load(base(a, j) + '.npz'); c = f['coef'].astype(float); k = f['kurt_fixed64'][EVERY - 1::EVERY][:len(c)]
    keep = min(BURN, len(k) * EVERY // 3) // EVERY                # the second only matters in a rehearsal
    d = [layout(w, L) for w in c[keep:]]
    g = lambda q: np.array([x[q] for x in d])
    return np.c_[k[keep:], f['share_l2'][EVERY - 1::EVERY][keep:len(c)], g('shape'), g('pos1') - g('pos2'), g('neg2') - g('neg1'), g('pos1'), g('pos2'), g('neg1'), g('neg2'), g('mid')], f, keep


def _field(x):
    a, s = x
    xs = [read(a, (s, p, 0, 0))[0] for p in PATTERNS]; rng = np.random.default_rng([7, s]); out = []
    for q in range(5):
        y = [x[:, q] for x in xs]; pool = np.concatenate(y); d = dip(pool)
        sur = [dip(np.concatenate([surrogate(v, rng) for v in y])) for _ in range(a.surrogates)]
        se = math.sqrt(sum(v.var() * act(v) / len(v) for v in y))
        out.append((pool.mean(), pool.std(), y[0].mean() - y[1].mean(), (y[0].mean() - y[1].mean()) / se, max(act(v) for v in y) * EVERY, d, (1 + sum(v >= d for v in sur)) / (1 + a.surrogates)))
    return s, out, np.concatenate(xs).mean(0)


def analyze(a):
    J = JOBS[::a.thin]; miss = [os.path.basename(base(a, j)) for j in J if not os.path.exists(base(a, j) + '.npz')]
    if miss:
        sys.exit('STOP: %d chains are missing: %s' % (len(miss), ', '.join(miss)))
    worst = lambda q: max(np.abs(np.load(base(a, j) + '.npz')[q]).max() for j in J)
    acc = [float(str(np.load(base(a, j) + '.npz')['log']).split('accept=')[1].split()[0]) for j in J]
    print('%d chains | acceptance %.2f to %.2f | worst constraint error %.1e%s | worst enstrophy drift %.1e' % (len(J), min(acc), max(acc), worst('constraint_error'), ' TOO LARGE' if worst('constraint_error') > 1e-9 else '', worst('enstrophy_drift')))
    done = [s for s in range(1, 17) if all((s, p, 0, 3000) in J for p in PATTERNS)]
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(_field, [(a, s) for s in done]))
    print('\nshort chains, both patterns together.  gap = mean from l2prolate minus mean from l2oblate, z = gap / standard error, corr = autocorrelation time in moves, p = dip test')
    rows = []
    for s, out, m in R:
        print('field %2d | vortices at the ends of the axes: positive %.2f %.2f, negative %.2f %.2f, middle axis %.2f%s%s' % (s, *m[5:], '  TWO STATES' if min(o[6] for o in out) <= .001 else '', '  STARTS DISAGREE' if max(abs(o[3]) for o in out) > 3 else ''))
        for nm, o in zip(NAMES, out):
            print('    %-9s mean %7.3f  sd %.3f  gap %+.3f (z %+.1f)  corr %4.0f  dip %.4f  p %.3f' % ((nm,) + o)); rows.append((s, nm) + o)
    with open(os.path.join(a.out, 'fields.csv'), 'w') as f:
        f.write('field,quantity,mean,sd,gap,z,corr_moves,dip,p\n' + ''.join('%d,%s,%s\n' % (r[0], r[1], ','.join('%.6g' % v for v in r[2:])) for r in rows))
    long = [j for j in J if j[3] == 7000]
    if not long:
        return
    print('\nfield 15, long chains')
    X, high, share, switches = [], [], [], 0
    for j in long:
        x, f, keep = read(a, j); k = np.convolve(f['kurt_fixed64'][keep * EVERY:], np.ones(50) / 50, 'same')
        st = 0; n = 0
        for v in k[25:-25]:
            new = 1 if v > 7.9 else -1 if v < 7.6 else st
            n += new != st and st != 0; st = new
        h = k[EVERY - 1::EVERY][:len(x)] > 7.75
        X.append(x); high.append(h); share.append(h.mean()); switches += n
        print('    %-9s %d: share in the high state %.2f, %d switches' % (j[1], j[2], h.mean(), n))
    share, x, h = np.array(share), np.concatenate(X), np.concatenate(high)
    p, se = share.mean(), share.std(ddof=1) / math.sqrt(len(share)) if len(share) > 1 else math.nan
    print('share of the high state %.3f (standard error %.3f), %d switches in all' % (p, se, switches))
    if 0 < p < 1:
        print('log odds high : low = %+.2f (standard error %.2f); compare with the entropy difference in step6_theory.py' % (math.log(p / (1 - p)), se / p / (1 - p)))
    for nm, q in (('high', h), ('low', ~h)):
        if q.any():
            print('    %-4s ' % nm + '  '.join('%s %.3f (sd %.3f)' % (NAMES[i], x[q, i].mean(), x[q, i].std()) for i in range(5)))
            print('         positive %.2f %.2f, negative %.2f %.2f, middle axis %.2f' % tuple(x[q, 5:].mean(0)))
    np.savetxt(os.path.join(a.out, 'field15_long.csv'), np.c_[np.repeat(np.arange(len(X)), [len(v) for v in X]), h, x], delimiter=',', fmt='%.6g', comments='', header='chain,high,' + ','.join(NAMES) + ',pos1,pos2,neg1,neg2,mid')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['pilot', 'run', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, help='pilot: dollars per hour of the machine')
    p.add_argument('--budget', type=float, default=5)
    p.add_argument('--step3', default=os.path.join(ROOT, 'results', 'step3'))
    p.add_argument('--out', default=os.path.join(ROOT, 'results', 'step6'))
    p.add_argument('--surrogates', type=int, default=999)
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every chain')
    p.add_argument('--thin', type=int, default=1, help='rehearsal only: every n-th chain')
    a = p.parse_args()
    if (a.scale != 1 or a.thin != 1) and os.path.basename(os.path.normpath(a.out)) == 'step6':
        p.error('a rehearsal needs its own --out, or its short files would pass for finished chains')
    {'pilot': pilot, 'run': run, 'analyze': analyze}[a.what](a)
