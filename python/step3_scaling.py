"""Step 3: how the relaxation time tau grows with N, for two families of starting fields at N = 32, 48, 64 and 96.

Definitions of the smoothed excess and of the ensemble tau are those of step2_relaxation.py. This file does not change that one.
  family A    random fields, degrees 2..8, seeds 1..32.  N = 32 and 64 are finished runs, read from --old.
  family B    30 random Gaussian vortices (start_fields.py), seeds 1..16
  P           the published field of Dritschel, Qi and Marston (2015), one field
  noise       family A, seeds 1..16, at N = 96 with the background noise of N = 48 (see NOISE below)
  half        half the time step: seeds 1..32 at N = 48, 1..16 at N = 96      ext   a finished flow continued from its last state to a longer time
Fixed on 24 December 2026, before any N = 48 or N = 96 run existed (N = 32 and 64 of family A had been seen):
  tau          of the average over fields: excess = smoothed kurtosis minus equilibrium; from its highest point, the first time it is
               at or below 1/e of that.  Smoothing 64.  This is the step 2 definition, unchanged.
  PRIMARY      the ratio tau(96) / tau(48) in family A, all new data.  Relaxation slows with N if its 95% interval is above 1.
  exponent     p in tau ~ N^p from all four sizes, family A; then the same for family B, thresholds 1/2 and 1/5, and smoothing 32.
  one field    a late fluctuation can be a field's highest point and spoil its time.  So for single fields the highest point is searched
               only up to tau of the average, at that N and in that family.  The unrestricted version is printed beside it.
  noise test   with tau of the average over the same 16 fields: if N acts only through the noise level, noisy tau(96) / tau(48) is
               near 1; if the noise does not matter, noisy tau(96) / plain tau(96) is near 1.
  time step    for each N, tau(half) / tau(full) over the same fields; then tau(96) / tau(48) with both at the half step.  Enlarged on
               24 December 2026, still before any N = 48 or 96 run, because tau(32) came out about 20% shorter at the half step.

  python3 python/step3_scaling.py pilot   --price 2.54 --workers 60     time a step under full load; stop if the projected cost is over --budget
  python3 python/step3_scaling.py run     --workers 60                  every job; finished jobs are skipped, so repeat it to resume
  python3 python/step3_scaling.py analyze
Two machines: give each its own groups with --only, then put both results folders together before analyze.  The groups are
  main (family A at N = 48 and 96, and the longer N = 96 runs), noise, half, B, P (published field), ext64 (the longer N = 64 runs).
Rehearsal: add  --scale 0.001 --fields 2 --out results/step3_rehearsal   (very short runs; the numbers mean nothing)
"""
import argparse
import heapq
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import numpy as np
from zeitlin import Zeitlin
from start_fields import blob_field, published_field

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
EXE = os.environ.get('ZEITLIN_MC', os.path.join(ROOT, 'cpp', 'zeitlin_mc.' + platform.system()))
RECORD, W = 5, 20                                            # W records = a window of 100 time units
DT = {32: 1 / 20, 48: 1 / 30, 64: 1 / 40, 96: 1 / 60}
COST = {32: .2, 48: .6, 64: 1., 96: 3.5}                     # time of a step relative to N = 64, measured on 24 December 2026
CHAINS = {32: .04, 48: .09, 64: .17, 96: .5}                 # core-hours for a field's two equilibrium chains, approximate
# (family, N, number of fields, T, tag); most valuable first
PLAN = [('A', 96, 32, 60000, ''), ('A', 48, 32, 20000, ''), ('noise', 96, 16, 20000, ''), ('A', 48, 32, 20000, 'half'), ('A', 96, 16, 30000, 'half'),
        ('B', 96, 16, 60000, ''), ('B', 64, 16, 40000, ''), ('B', 48, 16, 30000, ''), ('B', 32, 16, 20000, ''),
        ('P', 96, 1, 60000, ''), ('P', 64, 1, 40000, ''), ('P', 48, 1, 20000, '')]
# Enstrophy of white noise added in degrees 9..N-1, as in why-tau-grows/noise_test.py.  A family A field makes a noise variance of about
# 0.75 / N^2 per mode by itself, so (0.75 + NOISE) / 96^2 = 0.75 / 48^2.
NOISE = 0.75 * ((96 / 48) ** 2 - 1)
EXT = [('A', 96, 8, 60000, 120000), ('A', 64, 32, 20000, 60000)]    # (family, N, fields, from, to)


GROUPS = 'main', 'noise', 'half', 'B', 'P', 'ext64'


def group(fam, N, tag=''):
    return 'half' if tag == 'half' else 'ext64' if (tag, N) == ('ext', 64) else 'main' if fam == 'A' else fam


def start(z, fam, s):
    A = lambda: z.random_field(np.random.default_rng(s), 2, 8)
    return {'A': A, 'noise': lambda: A() + math.sqrt(NOISE) * z.random_field(np.random.default_rng(1000 + s), 9, z.N - 1), 'B': lambda: blob_field(z, 3000 + s), 'P': lambda: published_field(z)}[fam]()


def base(a, fam, N, s):
    """Family A at N = 32 and 64 lives in the step 2 folder, under its step 2 names."""
    return os.path.join(a.old, 'N%d_seed%d' % (N, s)) if fam == 'A' and N in (32, 64) else os.path.join(a.out, '%s_N%d_seed%d' % (fam, N, s))


def ext_base(a, fam, N, s):
    return os.path.join(a.out, '%s_N%d_seed%d_ext' % (fam, N, s))


def call(out, args):
    """One single-threaded C++ job.  It writes under a temporary name, so a file with the final name is always complete."""
    if os.path.exists(out + '_final.bin'):
        return 'already done'
    r = subprocess.run([EXE] + [str(x) for x in args] + ['--out', out + '.part'], capture_output=True, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    os.replace(out + '.part.csv', out + '.csv')
    os.replace(out + '.part_final.bin', out + '_final.bin')
    return r.stdout.strip()


def jobs(a):
    """{name: (priority, output, arguments, name of the job it waits for)}"""
    J, zs = {}, {}
    T_ = lambda T: max(150, round(T * a.scale / 5) * 5) if a.scale != 1 else T
    burn, traj = (2000, 3000) if a.scale == 1 else (100, 100)
    pr = -1
    for fam, N, n, T, tag in PLAN:
        pr += 1
        if group(fam, N, tag) not in a.only:
            continue
        z = zs.setdefault(N, Zeitlin(N))
        for s in range(1, min(n, a.fields) + 1):
            b = base(a, fam, N, s)
            f = b + ('_' + tag if tag else '') + '_flow'
            w = start(z, fam, s)
            if not os.path.exists(b + '_start.bin'):
                w.tofile(b + '_start.bin')
            dt = DT[N] / (2 if tag else 1)
            J[f] = (pr, f, ('--N', N, '--init', b + '_start.bin', '--flow', T_(T), '--dt', repr(dt), '--record', RECORD), None)
            if not tag:
                for j, (init, dep) in enumerate(((b + '_start.bin', None), (f + '_final.bin', f))):
                    q = b + '_eq%d' % j
                    J[q] = (pr + .5, q, ('--N', N, '--init', init, '--E', repr(float(z.energy(w))), '--burn', burn, '--eps', 0.1 / N, '--steps', 10,
                                                           '--traj', traj, '--seed', 100 * s + j), dep)
    for fam, N, n, T0, T1 in EXT:
        if group(fam, N, 'ext') not in a.only:
            continue
        for s in range(1, min(n, a.fields) + 1):
            f, e = base(a, fam, N, s) + '_flow', ext_base(a, fam, N, s)
            dep = f if f in J else None
            if dep is None and not os.path.exists(f + '_final.bin'):
                sys.exit('missing ' + f + '_final.bin: copy the step 2 results (--old) first')
            J[e] = (0 if N == 96 else 50, e, ('--N', N, '--init', f + '_final.bin', '--flow', T_(T1 - T0), '--dt', repr(DT[N]), '--record', RECORD), dep)
    return J


def run(a):
    os.makedirs(a.out, exist_ok=True)
    J, t0, failed, done = jobs(a), time.time(), {}, set()
    kids = {}
    for k, j in J.items():
        kids.setdefault(j[3], []).append(k)
    ready = [(J[k][0], i, k) for i, k in enumerate(J) if J[k][3] is None]
    heapq.heapify(ready)
    count = len(J)
    with ThreadPoolExecutor(a.workers) as ex:
        live = {}
        while ready or live:
            while ready and len(live) < a.workers:
                k = heapq.heappop(ready)[2]
                live[ex.submit(call, J[k][1], J[k][2])] = k
            for f in wait(live, return_when=FIRST_COMPLETED)[0]:
                k = live.pop(f)
                if f.exception():
                    failed[k] = str(f.exception())
                    print('FAILED %s | %s' % (os.path.basename(k), failed[k]), flush=True)
                    continue                               # what waits for this job is not run
                done.add(k)
                print('%s | %s | %.0f s' % (os.path.basename(k), f.result(), time.time() - t0), flush=True)
                for c in kids.get(k, []):
                    count += 1
                    heapq.heappush(ready, (J[c][0], count, c))
    print('%d of %d jobs finished, %d failed, %d not started because the job before them failed' % (len(done), len(J), len(failed), len(J) - len(done) - len(failed)))
    if len(done) < len(J):
        sys.exit(1)


def work(a):
    """Units of one N = 64 step, for all flows, and core-hours of all chains."""
    u = sum(n * T / DT[N] * (2 * .68 if tag else 1) * COST[N] * (1.15 if fam == 'B' else 1) for fam, N, n, T, tag in PLAN if group(fam, N, tag) in a.only)
    u += sum(n * (T1 - T0) / DT[N] * COST[N] for fam, N, n, T0, T1 in EXT if group(fam, N, 'ext') in a.only)
    return u, sum(n * CHAINS[N] for fam, N, n, _, tag in PLAN if not tag and group(fam, N) in a.only)


def pilot(a):
    d = os.path.join(a.out, 'pilot')
    os.makedirs(d, exist_ok=True)
    z = Zeitlin(96)
    start(z, 'A', 1).tofile(d + '/start.bin')
    T = 100
    def one(i):
        o = '%s/p%d' % (d, i)
        if os.path.exists(o + '_final.bin'):
            os.remove(o + '_final.bin')                     # always time it again
        return float(call(o, ('--N', 96, '--init', d + '/start.bin', '--flow', T, '--dt', repr(DT[96]), '--record', RECORD)).split('seconds=')[1])
    with ThreadPoolExecutor(a.workers) as ex:
        ms = 1e3 * max(ex.map(one, range(a.workers))) / (T / DT[96])
    u, ch = work(a)
    ch *= ms / 4.75                                        # chains were timed on a machine at about this speed
    h = u * ms / COST[96] / 3.6e6 + ch
    longest = max([n / DT[96] for g, n in (('main', 120000), ('half', 60000), ('B', 60000), ('P', 60000), ('noise', 20000)) if g in a.only] + [0]) * ms / 3.6e6
    wall = max(h / a.workers * 1.1, longest + .5)
    cost = wall * a.price
    print('N = 96: %.2f ms per step with %d processes at once\nprojected: %.0f core-hours, about %.1f hours on this machine, $%.0f at $%.2f per hour' % (ms, a.workers, h, wall, cost, a.price))
    if cost > a.budget:
        sys.exit('STOP: over the budget of $%.0f.  Ask James before going on.' % a.budget)
    print('within the budget of $%.0f' % a.budget)


# ---------------------------------------------------------------- analysis
def read(p):
    return np.genfromtxt(p, delimiter=',', names=True)


def smooth(x):
    return np.convolve(x, np.ones(W) / W, 'valid')


def tau(t, m, frac, until=np.inf):
    """until: look for the highest point only up to this time"""
    p = int(np.argmax(m[t <= until]))
    h = np.nonzero(m[p:] <= frac * m[p])[0]
    return t[p + h[0]] if len(h) else np.inf


def field(a, fam, N, s, tag='', ext=False):
    """(times, {column: smoothed excess}, late-half check, |energy error|, difference between the two chains) or None if a file is missing"""
    b = base(a, fam, N, s)
    need = [b + ('_' + tag if tag else '') + '_flow.csv', b + '_eq0.csv', b + '_eq1.csv'] + ([ext_base(a, fam, N, s) + '.csv'] if ext else [])
    if not all(map(os.path.exists, need)):
        return None
    f, e = read(need[0]), [read(p) for p in need[1:3]]
    t, err = f['time'], np.abs(f['energy_error']).max()
    g = read(need[3]) if ext else None
    if ext:
        t = np.r_[t, t[-1] + g['time'][1:]]
        err += np.abs(g['energy_error']).max()               # the continuation measures from its own start
    out = {}
    for c in ('kurt_fixed64', 'kurt_fixed32'):
        k = np.r_[f[c], g[c][1:]] if ext else f[c]
        q = np.r_[e[0][c], e[1][c]]
        out[c] = smooth(k) - q.mean()
        if c == 'kurt_fixed64':
            late = k[t >= t[-1] * .75]
            chk = (late.mean() - q.mean(), late.std() / q.std(), q.std())
            gap = e[0][c].mean() - e[1][c].mean()
    return t[W // 2:][:len(out[c])], out, chk, err, gap


def fit(x, y, sd):
    """weighted line; returns slope, its standard error, chi-square"""
    A = np.c_[np.ones(len(x)), x]
    w = 1 / np.asarray(sd) ** 2
    C = np.linalg.inv(A.T * w @ A)
    b = C @ (A.T * w @ y)
    return b[1], math.sqrt(C[1, 1]), float((w * (y - A @ b) ** 2).sum())


def scaling(a, fam, n, B=2000):
    R = {N: {s: field(a, fam, N, s) for s in range(1, n + 1)} for N in DT}
    R = {N: r for N, r in R.items() if any(r.values())}
    if not R:
        return print('family %s: nothing finished yet' % fam)
    seeds = [s for s in range(1, n + 1) if all(r[s] for r in R.values())]
    print('\n=== family %s: N = %s, %d fields finished at all of these sizes' % (fam, list(R), len(seeds)))
    if len(seeds) < 2:
        return
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(seeds), (B, len(seeds)))     # the same resample of fields at every N
    for c in ('kurt_fixed64', 'kurt_fixed32'):
        for nm, frac in (('1/2', .5), ('1/e', math.exp(-1)), ('1/5', .2)):
            v, bt = [], []
            for N, r in R.items():
                t, X = r[seeds[0]][0], np.array([r[s][1][c] for s in seeds])
                v.append(tau(t, X.mean(0), frac))
                bt.append([tau(t, X[i].mean(0), frac) for i in idx])
            v, bt, Ns = np.array(v), np.array(bt), np.array(list(R), float)
            line = '  '.join('N=%d %s [%s, %s]' % ((N,) + tuple('%.0f' % q for q in (v[i], *np.percentile(bt[i], [2.5, 97.5], method='nearest')))) for i, N in enumerate(R))
            print('smoothing %s, threshold %s%s | %s' % (c[-2:], nm, ' (MAIN)' if (c[-2:], nm) == ('64', '1/e') else '', line))
            if (c[-2:], nm) == ('64', '1/e'):
                main = dict(zip(R, v))
                for M, N in ((48, 96), (32, 64)):
                    if M in R and N in R and np.isfinite(v).all():
                        i, j = list(R).index(M), list(R).index(N)
                        f = np.isfinite(bt[i])
                        print('    %stau(%d) / tau(%d) = %.2f [%.2f, %.2f]' % ('PRIMARY: ' if (fam, N) == ('A', 96) else '', N, M, v[j] / v[i], *np.percentile(bt[j][f] / bt[i][f], [2.5, 97.5], method='nearest')))
            ok = np.isfinite(bt).all(0)
            if len(Ns) < 3 or not np.isfinite(v).all() or ok.mean() < .9:
                print('    no fit: %s' % ('needs three sizes' if len(Ns) < 3 else 'some averages do not fall that far within the run'))
                continue
            sd = np.maximum(np.log(bt[:, ok]).std(1), 1e-3)
            p, _, chi = fit(np.log(Ns), np.log(v), sd)
            ps = [fit(np.log(Ns), np.log(q), sd)[0] for q in bt[:, ok].T]
            g, _, che = fit(Ns, np.log(v), sd)
            print('    tau ~ N^p: p = %.2f [%.2f, %.2f], chi2 %.1f | tau ~ exp(N/%.0f): chi2 %.1f | %d degrees of freedom' % (p, *np.percentile(ps, [2.5, 97.5]), chi, 1 / g, che, len(Ns) - 2))
            if ok.mean() < 1:
                print('    warning: %.1f%% of resamples never fell that far and were left out, so the interval is too narrow at the top' % (100 * (1 - ok.mean())))
    for M, N in ((48, 96), (32, 64)):
        if M not in R or N not in R:
            continue
        for nm, lim in (('highest point up to tau of the average', main), ('unrestricted, as in step 2', {M: np.inf, N: np.inf})):
            x, y = (np.array([tau(R[n][s][0], R[n][s][1]['kurt_fixed64'], math.exp(-1), lim[n]) for s in seeds]) for n in (M, N))
            up, down = int((y > x).sum()), int((y < x).sum())
            pv = min(1, 2 * sum(math.comb(up + down, k) for k in range(max(up, down), up + down + 1)) / 2 ** (up + down))
            print('single fields, %s: longer at N=%d than at N=%d in %d, shorter in %d, sign test p = %.2g' % (nm, N, M, up, down, pv))
    for N, r in R.items():
        q = [r[s] for s in seeds]
        m, z = np.array([x[2][0] for x in q]), np.array([abs(x[2][0]) / x[2][2] for x in q])
        print('check N=%d: last quarter minus equilibrium %+.3f (se %.3f), %d of %d fields more than 1 SD off, median SD ratio %.2f | worst energy error %.1e%s | worst chain gap %.3f%s' % (
            N, m.mean(), m.std(ddof=1) / math.sqrt(len(m)), (z > 1).sum(), len(m), np.median([x[2][1] for x in q]),
            max(x[3] for x in q), ' TOO LARGE' if max(x[3] for x in q) > .005 else '', max(abs(x[4]) for x in q), ' TOO LARGE' if max(abs(x[4]) for x in q) > .05 else ''))


def noise(a):
    c, frac = 'kurt_fixed64', math.exp(-1)
    print('\n=== noise test: N = 96 with the background noise of N = 48, the same fields in all three')
    R = [[field(a, fam, N, s) for s in range(1, 17)] for fam, N in (('noise', 96), ('A', 48), ('A', 96))]
    ok = [i for i in range(16) if all(r[i] for r in R)]
    if len(ok) < 2:
        return print('not finished')
    X = [(r[ok[0]][0], np.array([r[i][1][c] for i in ok])) for r in R]
    v = [tau(t, x.mean(0), frac) for t, x in X]
    b = np.array([[tau(t, x[i].mean(0), frac) for t, x in X] for i in np.random.default_rng(0).integers(0, len(ok), (2000, len(ok)))])
    for nm, q, u in zip(('noisy N=96', 'plain N=48', 'plain N=96'), v, b.T):
        print('%s, %d fields: tau %.0f [%.0f, %.0f]' % (nm, len(ok), q, *np.percentile(u, [2.5, 97.5], method='nearest')))
    for k, nm in ((1, 'plain tau(48), near 1 if N acts only through the noise'), (2, 'plain tau(96), near 1 if the noise does not matter')):
        f = np.isfinite(b[:, k])
        if np.isfinite(v[k]):
            print('noisy tau(96) / %s: %.2f [%.2f, %.2f]' % (nm, v[0] / v[k], *np.percentile(b[f, 0] / b[f, k], [2.5, 97.5], method='nearest')))
    e, g = max(R[0][i][3] for i in ok), max(abs(R[0][i][4]) for i in ok)
    print('check: worst energy error %.1e%s | worst chain gap %.3f%s' % (e, ' TOO LARGE' if e > .005 else '', g, ' TOO LARGE' if g > .05 else ''))


def analyze(a):
    scaling(a, 'A', 32)
    scaling(a, 'B', 16)
    noise(a)
    c, frac = 'kurt_fixed64', math.exp(-1)
    print('\n=== half time step, family A, the same fields')
    H = {}
    for N in (48, 96):
        P = {s: (field(a, 'A', N, s), field(a, 'A', N, s, 'half')) for s in range(1, 33)}
        P = {s: p for s, p in P.items() if all(p)}
        if len(P) < 2:
            print('N=%d: not finished' % N)
            continue
        t = next(iter(P.values()))[1][0]                    # the half step runs may be shorter: compare over their length
        X, Y = (np.array([p[i][1][c][:len(t)] for p in P.values()]) for i in (0, 1))
        H[N] = t, dict(zip(P, Y))
        I = np.random.default_rng(0).integers(0, len(P), (2000, len(P)))
        for nm, fr in (('1/2', .5), ('1/e', frac)):
            u, v = tau(t, X.mean(0), fr), tau(t, Y.mean(0), fr)
            b = np.array([(tau(t, X[i].mean(0), fr), tau(t, Y[i].mean(0), fr)) for i in I])
            b = b[np.isfinite(b[:, 0])]
            print('N=%d, %d fields, threshold %s: tau %.0f full, %.0f half' % (N, len(P), nm, u, v) + (
                ', half / full = %.2f [%.2f, %.2f]' % (v / u, *np.percentile(b[:, 1] / b[:, 0], [2.5, 97.5], method='nearest')) if len(b) > 1900 and np.isfinite(u) else ', too short to compare'))
        print('    worst energy error at the half step %.1e' % max(p[1][3] for p in P.values()))
    if len(H) == 2:
        k = [s for s in H[48][1] if s in H[96][1]]
        (t, X), (u, Y) = ((H[N][0], np.array([H[N][1][s] for s in k])) for N in (48, 96))
        g = lambda i: (tau(t, X[i].mean(0), frac), tau(u, Y[i].mean(0), frac))
        b = np.array([g(i) for i in np.random.default_rng(0).integers(0, len(k), (2000, len(k)))])
        b, v = b[np.isfinite(b[:, 0])], g(np.arange(len(k)))
        if len(b) > 1900 and np.isfinite(v[0]):
            print('both at the half step, %d fields: tau(96) / tau(48) = %.2f [%.2f, %.2f]' % (len(k), v[1] / v[0], *np.percentile(b[:, 1] / b[:, 0], [2.5, 97.5], method='nearest')))
    print('\n=== longer runs: mean excess over equilibrium, by quarter of the run')
    for fam, N, n, _, _ in EXT:
        q = [x for x in (field(a, fam, N, s, ext=True) for s in range(1, n + 1)) if x]
        if len(q) > 1:
            t, X = q[0][0], np.array([x[1][c] for x in q])
            parts = [X[:, (t >= t[-1] * i / 4) & (t <= t[-1] * (i + 1) / 4)].mean(1) for i in range(4)]
            print('%s N=%d, %d fields to t = %.0f: %s | median SD ratio in the last quarter %.2f | worst energy error %.1e' % (
                fam, N, len(q), t[-1], '  '.join('%+.3f (se %.3f)' % (v.mean(), v.std(ddof=1) / math.sqrt(len(v))) for v in parts), np.median([x[2][1] for x in q]), max(x[3] for x in q)))
        else:
            print('%s N=%d: not finished' % (fam, N))
    print('\n=== published field (one field: an example, not a scaling law)')
    for N in (48, 64, 96):
        x = field(a, 'P', N, 1)
        print('N=%d: %s' % (N, 'not finished' if not x else 'peak excess %.2f (equilibrium SD %.2f), time to 1/e of it %.0f, last quarter minus equilibrium %+.2f' % (x[1][c].max(), x[2][2], tau(x[0], x[1][c], frac), x[2][0])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['pilot', 'run', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, help='pilot: price of the machine, dollars per hour')
    p.add_argument('--budget', type=float, default=40)
    p.add_argument('--old', default=os.path.join(ROOT, 'results', 'step2_gcp_preliminary'), help='finished family A runs at N = 32 and 64')
    p.add_argument('--out', default=os.path.join(ROOT, 'results', 'step3'))
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every run')
    p.add_argument('--fields', type=int, default=99, help='rehearsal only: at most this many fields')
    p.add_argument('--only', default=','.join(GROUPS), help='groups of runs for this machine, separated by commas')
    a = p.parse_args()
    a.only = a.only.split(',')
    if set(a.only) - set(GROUPS):
        p.error('--only takes ' + ', '.join(GROUPS))
    if (a.scale != 1 or a.fields < 99) and a.what == 'run' and os.path.basename(os.path.normpath(a.out)) == 'step3':
        p.error('a rehearsal needs its own --out, or its short files would pass for finished runs')
    if a.what == 'pilot' and not a.price:
        p.error('pilot needs --price')
    {'pilot': pilot, 'run': run, 'analyze': analyze}[a.what](a)
