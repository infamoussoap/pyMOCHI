"""Step 4: predict the relaxation time at N = 128, then test it.  Family A, seeds 1..96; 1..32 are the fields used at every other N.

  python3 python/n128.py predict > results/step4/PREDICTION.txt      BEFORE any N = 128 flow is analyzed: laws fitted to steps 2 and 3
  python3 python/n128.py pilot   --workers W                         time one step of each kind under full load, project the hours
  python3 python/n128.py run     --workers W                         every job; finished jobs are skipped, so repeat it to resume
  python3 python/n128.py extend  --workers W                         only if analyze says so: every N = 128 flow on to twice the length
  python3 python/n128.py analyze

Jobs, all with ONE program (fast/zeitlin_fast), named by the environment variable ZEITLIN_MC:
  flow128   96 fields, N = 128, dt = 1/80, to t = 60,000          eq128   two equilibrium chains per field, from the start and from the flow's end
  flow96    the same 96 fields, N = 96, dt = 1/60, to t = 30,000  (step 3 used the older program, so tau(96) is measured again with this one)
  eq96      two chains per field for seeds 33..96; for 1..32 they are taken from step 3, because the sampler's answer does not depend on the program
The number of fields was raised from 32 to 96 on 25 December 2026, before any of these runs, when James raised the budget to $50.
Definitions, fixed before any N = 128 flow was analyzed:
  tau       the step 2 and step 3 definition, unchanged: average the excess over fields, smoothing 64, first time at or below 1/e of the peak
  PRIMARY   R = tau(128) / tau(96), both from this step, over the same fields; 95% interval from resampling fields (the same ones at both N)
  checks    R from seeds 33..96 alone (the prediction was fitted to 1..32, so these fields are new to it); R against tau(96) of step 3; smoothing 32; thresholds 1/2 and 1/5
Rehearsal:  --scale 0.002 --fields 2 --out results/step4_rehearsal     (very short runs; the numbers mean nothing)
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_scaling as S

E1, C = math.exp(-1), 'kurt_fixed64'
DT = {96: 1 / 60, 128: 1 / 80}
T = {96: 30000, 128: 60000}
NF, NEW = 96, 32                                           # fields; seeds above NEW have no step 3 chains


def base(a, N, s):
    return os.path.join(a.out, 'A_N%d_seed%d' % (N, s))


def jobs(a, extend=False):
    """[(output, arguments, output of the job it waits for)], most valuable first"""
    L = lambda t: max(150, round(t * a.scale / 5) * 5) if a.scale != 1 else t
    burn, traj = (2000, 3000) if a.scale == 1 else (20, 20)
    J, ch, zs = [], [], {N: S.Zeitlin(N) for N in ((128,) if extend else (128, 96))}
    for N, z in zs.items():
        for s in ([a.only] if a.only else range(1, min(NF, a.fields) + 1)):
            b, w = base(a, N, s), S.start(z, 'A', s)
            if extend:
                if not os.path.exists(b + '_flow_final.bin'):
                    sys.exit('missing ' + b + '_flow_final.bin')
                J.append((b + '_ext', ('--N', N, '--init', b + '_flow_final.bin', '--flow', L(T[N]), '--dt', repr(DT[N]), '--record', S.RECORD), None))
                continue
            if not os.path.exists(b + '_start.bin'):
                w.tofile(b + '_start.bin')
            J.append((b + '_flow', ('--N', N, '--init', b + '_start.bin', '--flow', L(T[N]), '--dt', repr(DT[N]), '--record', S.RECORD), None))
            if N == 128 or s > NEW:
                for j, (init, dep) in enumerate(((b + '_start.bin', None), (b + '_flow_final.bin', b + '_flow'))):
                    ch.append((b + '_eq%d' % j, ('--N', N, '--init', init, '--E', repr(float(z.energy(w))), '--burn', burn, '--eps', 0.1 / N,
                                                 '--steps', 10, '--traj', traj, '--seed', 100 * s + j), dep))
    return J + ch


def run(a, extend=False):
    os.makedirs(a.out, exist_ok=True)
    todo, done, bad, t0 = jobs(a, extend), set(), set(), time.time()
    n = len(todo)
    with ThreadPoolExecutor(a.workers) as ex:
        live = {}
        while todo or live:
            for j in [j for j in todo if j[2] in bad]:
                todo.remove(j); bad.add(j[0]); print('not started, the job before it failed: ' + os.path.basename(j[0]), flush=True)
            for j in [j for j in todo if j[2] is None or j[2] in done][:a.workers - len(live)]:
                todo.remove(j); live[ex.submit(S.call, j[0], j[1])] = j[0]
            if not live:
                continue
            for f in wait(live, return_when=FIRST_COMPLETED)[0]:
                k = live.pop(f)
                (bad if f.exception() else done).add(k)
                print('%s%s | %s | %.0f s' % ('FAILED ' if f.exception() else '', os.path.basename(k), f.exception() or f.result(), time.time() - t0), flush=True)
    print('%d of %d jobs finished' % (len(done), n))
    if len(done) < n:
        sys.exit(1)
    print('ALL DONE')


def pilot(a):
    d = os.path.join(a.out, 'pilot'); os.makedirs(d, exist_ok=True)
    ms = {}
    for N, t in ((128, 60), (96, 100)):
        z = S.Zeitlin(N)
        # white noise like that of a developed flow, so that a step costs what it will cost in the long runs
        w = S.start(z, 'A', 1) + math.sqrt(3) * z.random_field(np.random.default_rng(1), 9, N - 1)
        w /= math.sqrt(np.vdot(w, w).real / N)
        w.tofile(d + '/s%d.bin' % N)

        def one(i):
            o = '%s/p%d_%d' % (d, N, i)
            if os.path.exists(o + '_final.bin'):
                os.remove(o + '_final.bin')
            return float(S.call(o, ('--N', N, '--init', d + '/s%d.bin' % N, '--flow', t, '--dt', repr(DT[N]), '--record', S.RECORD)).split('seconds=')[1])
        with ThreadPoolExecutor(a.workers) as ex:
            ms[N] = 1e3 * max(ex.map(one, range(a.workers))) / (t / DT[N])
    f = {N: T[N] / DT[N] * ms[N] / 3.6e6 for N in ms}
    chain = CHAIN * ms[128]                                # hours; see CHAIN
    c96 = chain * ms[96] / ms[128]
    h = NF * (f[128] + f[96] + 2 * chain) + (NF - NEW) * 2 * c96
    wall = max(h / a.workers * 1.1, (f[128] + chain) * math.ceil(NF / a.workers))
    print('N = 128: %.2f ms per step, %.1f h per flow | N = 96: %.2f ms, %.1f h | chains %.2f and %.2f h' % (ms[128], f[128], ms[96], f[96], chain, c96))
    print('projected: %.0f core-hours, about %.1f hours with %d workers%s' % (h, wall, a.workers, ', $%.0f' % (wall * a.price) if a.price else ''))
    if a.price and wall * a.price > a.budget:
        sys.exit('STOP: over the budget of $%.0f.  Ask James before going on.' % a.budget)


CHAIN = 0.2                                                # hours per chain for each ms per N = 128 step, from four chains in the container


# ---------------------------------------------------------------- laws
# Added on 25 December 2026, before any N = 128 production run: the finished N = 64 test with white noise of enstrophy 2.25 added in degrees 9-63 (32 fields),
# which gives the noise of N = 32.  tau relative to plain 0.16 [0.11, 0.27].  The laws are descriptions of tau against the noise level: the same runs showed that
# switching off the velocity of degrees 9-63 leaves tau unchanged, so no law here stands for mixing by the noise's own motion.
ADDED = math.log(0.16), math.log(0.27 / 0.11) / 3.92       # log ratio and its standard error
LAWS = {                                                   # log tau up to a constant, given N, noise variance v (1 at N = 32) and one parameter
    'no growth beyond N = 96': None,
    'v^-1/2 = N': (lambda N, v, q: -.5 * np.log(v), [0], True),
    'v^-1 = N^2': (lambda N, v, q: -np.log(v), [0], True),
    'two powers of the noise, rate a v + b v^2': (lambda N, v, q: -np.log((1 - q) * v + q * v * v), np.linspace(0, 1, 401), True),
    'PREDICTION: free power of the noise, v^-q': (lambda N, v, q: -q * np.log(v), np.linspace(0, 3, 601), True),
    'v^-2 = N^4': (lambda N, v, q: -2 * np.log(v), [0], True),
    'free power of N, N^q': (lambda N, v, q: q * np.log(N), np.linspace(0, 6, 601), False),
    'exponential in N': (lambda N, v, q: q * N, np.linspace(0, .12, 601), False),
}                                                          # True: the law is about the noise, so the noise test counts; False: fitted to the plain runs only


def tau(t, X, frac=E1):
    return S.tau(t, X.mean(0), frac)


def predict(a):
    """Fit every law to log tau at N = 32, 48, 64, 96 and to the noise test at N = 96, with the covariance from resampling fields."""
    F = {}
    for fam, N in (('A', 32), ('A', 48), ('A', 64), ('A', 96), ('noise', 96)):
        r = {s: S.field(a, fam, N, s) for s in range(1, 33)}
        F[fam, N] = {s: x for s, x in r.items() if x}
    A = [N for N in (32, 48, 64, 96) if len(F['A', N]) > 1]
    seeds = [s for s in range(1, 33) if all(s in F['A', N] for N in A)]
    nz = [s for s in F['noise', 96] if s in seeds]
    print('sizes %s, %d fields; noise test at N = 96 with %d fields' % (A, len(seeds), len(nz)))

    def data(pick):
        y = [math.log(tau(F['A', N][seeds[0]][0], np.array([F['A', N][s][1][C] for s in pick]))) for N in A]
        p = [s for s in pick if s in nz]
        if len(p) > 1:                                     # noisy over plain, the same fields
            y.append(math.log(tau(F['noise', 96][nz[0]][0], np.array([F['noise', 96][s][1][C] for s in p])) / tau(F['A', 96][nz[0]][0], np.array([F['A', 96][s][1][C] for s in p]))))
        return np.array(y)
    y = data(seeds)
    if not np.isfinite(y).all():
        sys.exit('some average never falls to 1/e of its peak within the run; the laws cannot be fitted')
    rng = np.random.default_rng(0)
    B = [data([seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]) for _ in range(2000)]
    B = np.array([b for b in B if len(b) == len(y) and np.isfinite(b).all()])
    n, noise = len(A), len(y) > len(A)
    v = lambda N: (32 / N) ** 2
    print('tau: ' + '  '.join('N=%d %.0f' % (N, math.exp(q)) for N, q in zip(A, y)) + ('  noisy(96)/plain(96) %.2f' % math.exp(y[-1]) if noise else ''))

    def fit(f, grid, ys, use):
        """best parameter for every row of ys: generalized least squares, the constant solved exactly"""
        m1 = len(y) if use else n                          # use: count the noise test, whose noise variance is that of N = 48
        ys, cov, one = ys[:, :m1], np.cov(B[:, :m1].T), np.r_[np.ones(n), np.zeros(m1 - n)]
        if use:                                            # the N = 64 added-noise ratio, independent of the rest
            e = ADDED[1] * np.random.default_rng(1).normal(size=len(ys)) if len(ys) > 1 else np.zeros(1)
            ys, one = np.c_[ys, ADDED[0] + e], np.r_[one, 0]
            cov = np.block([[cov, np.zeros((m1, 1))], [np.zeros((1, m1)), np.full((1, 1), ADDED[1] ** 2)]])
        W = np.linalg.inv(cov)
        best, q0 = np.full(len(ys), np.inf), np.zeros(len(ys))
        for q in grid:
            r = ys - np.array([f(N, v(N), q) for N in A] + ([f(96, v(48), q) - f(96, v(96), q)] if m1 > n else []) + ([f(64, v(32), q) - f(64, v(64), q)] if use else []))
            r = r - np.outer(r @ W @ one / (one @ W @ one), one)
            c = np.einsum('ij,jk,ik->i', r, W, r)
            k = c < best
            best[k], q0[k] = c[k], q
        return q0, best, len(one) - 1 - (len(grid) > 1)
    print('\n%-46s %-22s %-24s %s' % ('law', 'R = tau(128)/tau(96)', 'tau(128)', 'misfit chi2 (degrees of freedom)'))
    t96 = math.exp(y[A.index(96)])
    for nm, law in LAWS.items():
        if law is None:
            print('%-46s %-22s %-24s' % (nm, '1.00', '%.0f' % t96)); continue
        f, grid, use = law
        q, chi, dof = fit(f, grid, y[None], use)
        g = lambda q: np.exp(f(128, v(128), q) - f(96, v(96), q))
        R = [g(u) for u in fit(f, grid, B, use)[0]] if len(grid) > 1 else [g(0)] * 2
        r, lo, hi = g(q[0]), *np.percentile(R, [2.5, 97.5])
        print('%-46s %-22s %-24s %.1f (%d)%s' % (nm, '%.2f [%.2f, %.2f]' % (r, lo, hi), '%.0f' % (r * t96), chi[0], dof, '  q = %.2f' % q[0] if len(grid) > 1 else ''))


# ---------------------------------------------------------------- the test
def fields(a, N, old=False):
    """{seed: (times, {column: smoothed excess}, energy error, chain gap, last quarter minus equilibrium)}"""
    R = {}
    for s in range(1, NEW + 1 if old else NF + 1):
        if old:
            x = S.field(a, 'A', N, s)
            if x:
                R[s] = x[0], x[1], x[3], x[4], x[2][0]
            continue
        b = base(a, N, s)
        e = [(b if N == 128 or s > NEW else os.path.join(a.step3, 'A_N96_seed%d' % s)) + '_eq%d.csv' % j for j in (0, 1)]
        if not all(map(os.path.exists, [b + '_flow.csv'] + e)):
            continue
        f, q = S.read(b + '_flow.csv'), [S.read(p) for p in e]
        t, err, col = f['time'], np.abs(f['energy_error']).max(), {c: f[c] for c in (C, 'kurt_fixed32')}
        if os.path.exists(b + '_ext_final.bin'):
            g = S.read(b + '_ext.csv')
            t, err, col = np.r_[t, t[-1] + g['time'][1:]], err + np.abs(g['energy_error']).max(), {c: np.r_[col[c], g[c][1:]] for c in col}
        m = {c: np.r_[q[0][c], q[1][c]].mean() for c in col}
        X = {c: S.smooth(col[c]) - m[c] for c in col}
        R[s] = t[S.W // 2:][:len(X[C])], X, err, q[0][C].mean() - q[1][C].mean(), col[C][t >= t[-1] * .75].mean() - m[C]
    return R


def ratio(P, Q, k, c=C, frac=E1, B=4000):
    t, u = P[k[0]][0], Q[k[0]][0]
    X, Y = np.array([P[s][1][c] for s in k]), np.array([Q[s][1][c] for s in k])
    I = np.random.default_rng(0).integers(0, len(k), (B, len(k)))
    a, b = (np.array([tau(w, Z[i], frac) for i in I]) for w, Z in ((t, X), (u, Y)))
    ok = np.isfinite(b)
    pc = lambda x: np.percentile(x, [2.5, 97.5], method='nearest') if len(x) else np.full(2, np.nan)
    return (tau(t, X, frac), pc(a)), (tau(u, Y, frac), pc(b)), pc(a[ok] / b[ok]), 1 - np.isfinite(a).mean()


def analyze(a):
    P, Q, O = fields(a, 128), fields(a, 96), fields(a, 96, True)
    k = [s for s in P if s in Q]
    print('%d fields finished at N = 128, %d at N = 96 with this program, %d in both' % (len(P), len(Q), len(k)))
    if len(k) < 2:
        return
    if len(k) < NF:
        print('PRELIMINARY: the test uses all %d fields' % NF)
    for nm, D in (('N=128', P), ('N=96', Q)):
        e, g, l = (np.array([D[s][i] for s in k]) for i in (2, 3, 4))
        print('check %s: worst energy error %.1e%s | worst chain gap %.3f%s | last quarter minus equilibrium %+.3f (se %.3f)' % (
            nm, e.max(), ' TOO LARGE' if e.max() > .005 else '', np.abs(g).max(), ' TOO LARGE' if np.abs(g).max() > .05 else '', l.mean(), l.std(ddof=1) / math.sqrt(len(k))))
    for D, kk, nm in ((Q, k, 'PRIMARY'), (Q, [s for s in k if s > NEW], 'check, only the fields new to the prediction'), (O, [s for s in k if s in O], 'check, tau(96) from step 3')):
        for c, fr, w in ((C, E1, 'smoothing 64, 1/e'), ('kurt_fixed32', E1, 'smoothing 32, 1/e'), (C, .5, 'smoothing 64, 1/2'), (C, .2, 'smoothing 64, 1/5')):
            if len(kk) < 2:
                continue
            x, y, r, miss = ratio(P, D, kk, c, fr)
            tag = nm if (c, fr) == (C, E1) else '   ' + 'also'
            print('%s | %s, %d fields: tau(128) = %.0f [%.0f, %.0f], tau(96) = %.0f [%.0f, %.0f], R = %.2f [%.2f, %.2f]' % (
                tag, w, len(kk), x[0], *x[1], y[0], *y[1], x[0] / y[0], *r))
            if (nm, c, fr) == ('PRIMARY', C, E1):
                T1 = P[k[0]][0][-1]
                if miss > 0 or x[1][1] > T1 / 2:
                    print('    EXTEND: %.1f%% of resamples never reach 1/e, or the upper end is past half the run.  Run  extend  for all fields.' % (100 * miss))
                for law, R in (('no growth', 1), ('N', 4 / 3), ('N^2', 16 / 9), ('N^4', (4 / 3) ** 4), ('exponential', 3.46)):          # 3.46 from predict
                    print('    %-11s R = %.2f: %s' % (law, R, 'no interval' if not np.isfinite(r).all() else 'inside the interval' if r[0] <= R <= r[1] else 'RULED OUT'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['predict', 'pilot', 'run', 'extend', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, help='pilot: dollars per hour of the machine')
    p.add_argument('--budget', type=float, default=50)
    p.add_argument('--old', default=os.path.join(S.ROOT, 'results', 'step2_gcp_preliminary'))
    p.add_argument('--step3', default=os.path.join(S.ROOT, 'results', 'step3'))
    p.add_argument('--out', default=os.path.join(S.ROOT, 'results', 'step4'))
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every run')
    p.add_argument('--only', type=int, default=0, help='rehearsal only: this one seed')
    p.add_argument('--fields', type=int, default=99, help='rehearsal only: at most this many fields')
    a = p.parse_args()
    if (a.scale != 1 or a.fields < 99 or a.only) and a.what in ('run', 'extend') and os.path.basename(os.path.normpath(a.out)) == 'step4':
        p.error('a rehearsal needs its own --out, or its short files would pass for finished runs')
    if a.what in ('predict', 'analyze'):                   # step3_scaling.field looks for step 3 files in a.out
        out4, a.out = a.out, a.step3
        if a.what == 'predict':
            predict(a)
        else:
            _b, base = base, lambda a, N, s: os.path.join(out4, 'A_N%d_seed%d' % (N, s))
            analyze(a)
    else:
        {'pilot': pilot, 'run': run, 'extend': lambda a: run(a, True)}[a.what](a)
