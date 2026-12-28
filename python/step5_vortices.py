"""Step 5: the 16 family B (random vortex) flows of step 3, continued to twice their length.  N = 64: t = 40,000 to 80,000.  N = 96: t = 60,000 to 120,000.

  python3 python/step5_vortices.py pilot   --workers W --price P     time a step at full load, project hours and dollars, stop if over --budget
  python3 python/step5_vortices.py run     --workers W               the 32 flows; finished ones are skipped, so repeat it to resume
  python3 python/step5_vortices.py analyze                           needs all of results/step3, so run it on the Mac

Why: in step 3 the family B average never fell to 1/e of its peak at N = 96.  The step 3 plan says that such flows are continued to twice the length.
Each flow restarts from its saved final matrix, results/step3/B_N*_seed*_flow_final.bin, with the step 3 time step and recording interval.  The program is
fast/zeitlin_fast (environment variable ZEITLIN_MC); step 3 used the older one.  Same method and tolerance.

Fixed on 26 December 2026, before any continuation ran:
  tau      the step 2, 3 and 4 definition, unchanged, over the joined flow: average the excess over the 16 fields, smoothing 64, first time at or below 1/e of the peak.
           Equilibrium is the mean of the two step 3 chains.  N = 32 and 48 are used as they are.
  MAIN     tau(96) / tau(48) for family B.  Resamples in which the N = 96 average never gets to 1/e count as infinitely long, so the interval can be open at the top.
  fit      p in tau ~ N^p from all four sizes, by the unchanged step 3 rule: no fit if any average, or over 10% of the resamples, does not get to 1/e.
  checks   thresholds 1/2 and 1/5, smoothing 32
  If the N = 96 average is still above 1/e at t = 120,000, report tau(96) > 120,000 as a lower limit.  A further extension is a new decision for James.
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step3_scaling as S

FROM = {96: 60000, 64: 40000}                              # where step 3 stopped, and how much further to go
SEEDS = range(1, 17)


def init(a, N, s):
    return os.path.join(a.step3, 'B_N%d_seed%d_flow_final.bin' % (N, s))


def out(a, N, s):
    return os.path.join(a.ext, 'B_N%d_seed%d_ext' % (N, s))


def flow(a, N, s, o, t):
    return S.call(o, ('--N', N, '--init', init(a, N, s), '--flow', t, '--dt', repr(S.DT[N]), '--record', S.RECORD))


def need(a):
    bad = [init(a, N, s) for N in FROM for s in SEEDS if not os.path.exists(init(a, N, s)) or os.path.getsize(init(a, N, s)) != 16 * N * N]
    if bad:
        sys.exit('STOP: restart files missing or of the wrong size: ' + ', '.join(bad))


def pilot(a):
    need(a)
    d = os.path.join(a.ext, 'pilot'); os.makedirs(d, exist_ok=True)
    h = {}
    for N, t in ((96, 100), (64, 200)):
        def one(i):
            o = '%s/p%d_%d' % (d, N, i)
            if os.path.exists(o + '_final.bin'):
                os.remove(o + '_final.bin')
            return float(flow(a, N, i % 16 + 1, o, t).split('seconds=')[1])
        with ThreadPoolExecutor(a.workers) as ex:
            sec = list(ex.map(one, range(max(a.workers, 16))))
        h[N] = np.array(sec[:16]) * FROM[N] / t / 3600
        print('N = %d: %.2f ms per step, %.2f h per flow, longest %.2f h' % (N, 1e3 * np.mean(sec) / (t / S.DT[N]), h[N].mean(), h[N].max()))
    load = [0.] * a.workers                                # the same order as run
    for x in [*h[96], *h[64]]:
        i = load.index(min(load)); load[i] += x
    wall = max(load) * 1.1
    print('projected: %.0f core-hours, about %.1f hours with %d workers%s' % (h[96].sum() + h[64].sum(), wall, a.workers, ', $%.2f' % (wall * a.price) if a.price else ''))
    if a.price and wall * a.price > a.budget:
        sys.exit('STOP: over the budget of $%.2f.  Ask James before going on.' % a.budget)


def run(a):
    need(a)
    os.makedirs(a.ext, exist_ok=True)
    J, ok, t0 = [(N, s) for N in FROM for s in SEEDS], 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        F = {ex.submit(flow, a, N, s, out(a, N, s), max(100, round(FROM[N] * a.scale / 5) * 5)): (N, s) for N, s in J}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%sB_N%d_seed%d_ext | %s | %.0f s' % (('FAILED ' if e else '',) + F[f] + (e or f.result(), time.time() - t0)), flush=True)
    print('%d of %d jobs finished' % (ok, len(J)))
    if ok < len(J):
        sys.exit(1)
    print('ALL DONE')


def analyze(a):
    a.out, old = a.step3, S.field
    miss = [os.path.basename(out(a, N, s)) for N in FROM for s in SEEDS if not os.path.exists(out(a, N, s) + '_final.bin')]
    if miss:
        sys.exit('STOP: %d of 32 continuations are missing: %s' % (len(miss), ', '.join(miss)))
    S.ext_base = lambda a, fam, N, s: out(a, N, s)
    S.field = lambda a, fam, N, s, tag='', ext=False: old(a, fam, N, s, tag, N in FROM)
    R = {N: [S.field(a, 'B', N, s) for s in SEEDS] for N in (32, 48, 64, 96)}
    for N in FROM:                                         # the record at the joint must be the same state
        d = [abs(S.read(os.path.join(a.step3, 'B_N%d_seed%d_flow.csv' % (N, s)))['kurt_fixed64'][-1] - S.read(out(a, N, s) + '.csv')['kurt_fixed64'][0]) for s in SEEDS]
        print('joint N=%d: largest difference between the end of step 3 and the start of the continuation %.1e%s | runs end at t = %.0f' % (N, max(d), ' TOO LARGE' if max(d) > 1e-6 else '', R[N][0][0][-1] + 5 * (S.W - S.W // 2 - 1)))
    I = np.random.default_rng(0).integers(0, 16, (4000, 16))
    pc = lambda x: np.percentile(x, [2.5, 97.5], method='nearest')
    for c, fr, nm in (('kurt_fixed64', math.exp(-1), 'MAIN, smoothing 64, 1/e'), ('kurt_fixed64', .5, 'check, smoothing 64, 1/2'), ('kurt_fixed64', .2, 'check, smoothing 64, 1/5'), ('kurt_fixed32', math.exp(-1), 'check, smoothing 32, 1/e')):
        X = {N: (r[0][0], np.array([x[1][c] for x in r])) for N, r in R.items()}
        v = {N: S.tau(t, x.mean(0), fr) for N, (t, x) in X.items()}
        b = {N: np.array([S.tau(t, x[i].mean(0), fr) for i in I]) for N, (t, x) in X.items()}
        print('\n%s: ' % nm + '  '.join('N=%d %.0f [%.0f, %.0f]' % (N, v[N], *pc(b[N])) for N in v))
        for M, N in ((48, 96), (32, 64), (32, 96)):
            k = np.isfinite(b[M])
            print('    tau(%d) / tau(%d) = %.2f [%.2f, %.2f], %.1f%% of resamples never get there at N = %d' % (N, M, v[N] / v[M] if np.isfinite(v[M]) else np.nan, *pc(b[N][k] / b[M][k]), 100 * np.isinf(b[N]).mean(), N))
    for N in FROM:
        t, X = R[N][0][0], np.array([x[1]['kurt_fixed64'] for x in R[N]])
        m = X.mean(0)
        print('\nN=%d, average excess / its peak at the end of each eighth of the run: %s' % (N, ' '.join('%.2f' % (m[int(q * (len(t) - 1))] / m.max()) for q in np.arange(1, 9) / 8)))
        print('    last quarter minus equilibrium, field by field: ' + ' '.join('%d:%+.2f' % (s, x[t >= t[-1] * .75].mean()) for s, x in zip(SEEDS, X)))
    S.scaling(a, 'B', 16)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['pilot', 'run', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, help='pilot: dollars per hour of the machine')
    p.add_argument('--budget', type=float, default=5)
    p.add_argument('--step3', default=os.path.join(S.ROOT, 'results', 'step3'))
    p.add_argument('--old', default=os.path.join(S.ROOT, 'results', 'step2_gcp_preliminary'))
    p.add_argument('--ext', default=os.path.join(S.ROOT, 'results', 'step5'))
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every run')
    a = p.parse_args()
    if a.scale != 1 and os.path.basename(os.path.normpath(a.ext)) == 'step5':
        p.error('a rehearsal needs its own --ext, or its short files would pass for finished runs')
    {'pilot': pilot, 'run': run, 'analyze': analyze}[a.what](a)
