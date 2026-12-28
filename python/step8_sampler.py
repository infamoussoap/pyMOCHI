"""Step 8: the exact equilibrium of the 16 random-vortex fields (family B) at N = 256, to compare with two theories.  Their method is fixed (step8_theory.py),
and their predictions are saved before anyone looks at the results of these chains.

  python3 python/step8_sampler.py pilot   --workers W --price P     time a move at full load, project hours and dollars, stop if over --budget
  python3 python/step8_sampler.py run     --workers W               48 chains; finished ones are skipped, so repeat it to resume
  python3 python/step8_sampler.py check                             health of the finished chains only: no kurtosis, so it is safe before the predictions are in
  python3 python/step8_sampler.py analyze --workers W               prints the report and writes fields.csv; stops if cloud/step8_prediction.csv is not there yet

Same sampler, starting patterns and quantities as step 7 (N = 128).  Every eigenvalue, the energy and zero angular momentum are fixed; 10 leapfrog steps per move.
New: the step size is tuned by dual averaging (Hoffman and Gelman 2014) aimed at 80% acceptance during 1,000 warm-up moves, then frozen.
After the warm-up:
  field 15                 4 chains from each of the two patterns, 14,000 moves, the first 3,000 left out
  fields 4, 8, 10, 11, 13  2 chains from each pattern, 7,000 moves, the first 1,000 left out (the slowest at N = 128 after field 15, and at N = 96)
  the other 10             1 chain from each pattern, 4,000 moves, the first 1,000 left out

Fixed on 26 December 2026, before any of these chains ran.  kurtosis = smoothing exp(-l(l+1)/64), mean over all moves kept.
  A  matrix theory      FAILS if the mean over fields of |predicted - sampled| kurtosis is above 0.10 (it was 0.031 at N = 128)
  B  lasting gap        change = mean of (sampled - standard theory) minus 2.727 (se 0.003), its value at N = 128.  CLOSING if it is below -0.10 and more than
                        2 standard errors below zero, GROWING if above +0.10 and more than 2 standard errors above zero, otherwise LEVEL
  C  one state in 15    FAILS if Hartigan's dip test gives p <= 0.001 in at least one of five quantities, as in steps 6 and 7.
                        NOT DECIDED if the two patterns' means differ by more than 3 standard errors in any of them
"""
import argparse
import csv
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step6_sampler as S
import step7_sampler as Q
from start_fields import blob_field

N = int(os.environ.get('STEP8_N', 256))                      # another value for a rehearsal only
TUNE, TARGET, REST = 1000, .8, (4000, 1, 1000)
LENGTH = {15: (14000, 4, 3000), **{s: (7000, 2, 1000) for s in (4, 8, 10, 11, 13)}}      # moves, chains per pattern, moves left out
JOBS = [(s, p, k, LENGTH.get(s, REST)[0]) for s in list(LENGTH) + [i for i in range(1, 17) if i not in LENGTH] for k in range(LENGTH.get(s, REST)[1]) for p in S.PATTERNS]
GAP128, SE128, LIMIT, MARGIN = 2.727, .003, .10, .10
EXE = os.environ.get('ZEITLIN_DA', os.path.join(S.ROOT, 'fast', 'zeitlin_fast_da.' + os.uname().sysname))
S.N = Q.N = N; Q.JOBS = JOBS; Q.LENGTH = {s: LENGTH.get(s, REST) for s in range(1, 17)}     # step 7's analysis of one field reads them from there


def chain(a, j, moves, tune):
    """step6_sampler.chain with the new tuning; the saved matrices (up to 0.7 GB per chain) are read piece by piece"""
    s, pat, k, _ = j; o = S.base(a, j); z = S.model()
    if os.path.exists(o + '.npz'):
        return 'already done'
    X, E = S.fresh_start(z, blob_field(z, 3000 + s), S.PATTERNS[pat], np.random.default_rng([8, s, k, len(pat)]))
    X.tofile(o + '_start.bin')
    if os.path.exists(o + '.part_dump.bin'):
        os.remove(o + '.part_dump.bin')                         # the program appends to this file
    r = subprocess.run([EXE, '--N', str(N), '--init', o + '_start.bin', '--E', repr(E), '--burn', str(tune), '--target', str(TARGET), '--eps', repr(.1 / N), '--steps', '10',
                        '--traj', str(moves), '--cdump', str(S.EVERY), '--seed', str(80000 + 100 * s + 10 * k + (pat == 'l2oblate')), '--out', o + '.part'], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip() or 'the sampler ended with code %d' % r.returncode)
    D = np.memmap(o + '.part_dump.bin', np.complex64, 'r').reshape(-1, N, N)
    c = np.concatenate([S.large_scale(z, np.array(D[i:i + 20])) for i in range(0, len(D), 20)]); del D
    t = np.genfromtxt(o + '.part.csv', delimiter=',', names=True)
    os.replace(o + '.part_final.bin', o + '_final.bin')
    with open(o + '.part.npz', 'wb') as f:
        np.savez(f, coef=c.astype(np.float32), log=r.stdout.strip(), **{q: t[q] for q in ('kurt_fixed64', 'kurt_fixed32', 'share_l2', 'constraint_error', 'enstrophy_drift')})
    os.remove(o + '.part_dump.bin'); os.remove(o + '.part.csv')
    os.replace(o + '.part.npz', o + '.npz')                     # last, so a file with this name is always complete
    return r.stdout.strip()


def one(x):
    a, j, moves, tune = x
    return j, chain(a, j, moves, tune)


def lengths(a, j):
    return max(100, int(j[3] * a.scale)), max(50, int(TUNE * a.scale))


def pilot(a):
    b = argparse.Namespace(**vars(a)); b.out = os.path.join(a.out, 'pilot'); os.makedirs(b.out, exist_ok=True)
    for f in os.listdir(b.out):
        os.remove(os.path.join(b.out, f))
    n = max(8, a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        sec = np.array([float(r.split('seconds=')[1]) for _, r in ex.map(one, [(b, (i % 16 + 1, 'l2prolate', i // 16, 0), 40, 100) for i in range(n)])]) / 40
    t = 1.15 * sec.mean(); load = [0.] * a.workers              # 15% more: the step is not fully tuned after 100 moves
    for j in JOBS:
        i = load.index(min(load)); load[i] += t * sum(lengths(a, j)) / 3600
    wall = max(load) + .5                                       # half an hour for the analysis and uneven chains
    print('%.0f ms per move (slowest %.0f), %d at once' % (1e3 * sec.mean(), 1e3 * sec.max(), a.workers))
    print('projected: %.1f core-hours, about %.1f hours with %d workers, $%.2f' % (sum(load), wall, a.workers, wall * a.price))
    if wall * a.price > a.budget:
        sys.exit('STOP: over the budget of $%.2f.  Ask James before going on.' % a.budget)


def run(a):
    os.makedirs(a.out, exist_ok=True); ok, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        F = {ex.submit(one, (a, j, *lengths(a, j))): j for j in JOBS}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(S.base(a, F[f])), repr(e) if e else f.result()[1], time.time() - t0), flush=True)
    print('%d of %d chains finished' % (ok, len(JOBS)))
    if ok < len(JOBS):
        sys.exit(1)
    print('ALL DONE')


def check(a):
    miss = [os.path.basename(S.base(a, j)) for j in JOBS if not os.path.exists(S.base(a, j) + '.npz')]
    if miss:
        sys.exit('STOP: %d chains are missing: %s' % (len(miss), ', '.join(miss)))
    logs = [dict(v.split('=') for v in str(np.load(S.base(a, j) + '.npz')['log']).split() if '=' in v) for j in JOBS]
    worst = lambda q: max(np.abs(np.load(S.base(a, j) + '.npz')[q]).max() for j in JOBS)
    acc = np.array([float(l['accept']) for l in logs]); c = worst('constraint_error')
    print('%d chains at N = %d | acceptance %.2f to %.2f, mean %.2f (target %.2f) | failed solves %d, failed reversals %d | worst constraint error %.1e%s | worst enstrophy drift %.1e' % (
        len(JOBS), N, acc.min(), acc.max(), acc.mean(), TARGET, sum(int(l['solve_fail']) for l in logs), sum(int(l['reverse_fail']) for l in logs), c, ' TOO LARGE' if c > 1e-9 else '', worst('enstrophy_drift')))


def analyze(a):
    if not os.path.exists(a.prediction):
        sys.exit('STOP: %s is not there yet.  Save the predictions before looking at the results.' % os.path.relpath(a.prediction))
    check(a)
    with open(a.prediction) as f:
        P = {int(r['field']): (float(r['matrix_theory']), float(r['standard_theory'])) for r in csv.DictReader(f)}
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(Q.field, [(a, s, q) for s in range(1, 17) for q in range(5)]))
    T = {s: [r for r in R if r['s'] == s] for s in range(1, 17)}; rows = []
    print('\nfield  sampled (se)     matrix theory   standard theory   notes')
    for s, r in T.items():
        k, (m, t) = r[0], P[s]; note = []
        if max(abs(v['z']) for v in r) > 3: note.append('STARTS DISAGREE in ' + ', '.join(S.NAMES[v['q']] for v in r if abs(v['z']) > 3))
        if min(v['p'] for v in r) <= .001: note.append('TWO STATES by the dip test in ' + ', '.join(S.NAMES[v['q']] for v in r if v['p'] <= .001))
        n = LENGTH.get(s, REST); long = max(v['corr'] for v in r)
        if long > (n[0] - n[2]) * a.scale / 5: note.append('SLOW: autocorrelation %.0f moves' % long)
        print('%4d   %6.3f (%.3f)   %6.3f (%+.3f)   %6.3f (%+.3f)   %s' % (s, k['K'], k['se'], m, m - k['K'], t, t - k['K'], '; '.join(note)))
        rows.append([s, k['K'], k['se'], m, t] + [v[q] for v in r for q in ('mean', 'sd', 'z', 'corr', 'p')])
    with open(os.path.join(a.out, 'fields.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['field', 'kurtosis', 'se', 'matrix_theory', 'standard_theory'] + ['%s_%s' % (n, q) for n in S.NAMES for q in ('mean', 'sd', 'z', 'corr_moves', 'p')])
        w.writerows([['%.6g' % v for v in r] for r in rows])
    K, SE, M, D = np.array([r[1:5] for r in rows]).T; err, gap = np.abs(M - K), K - D
    print('\nA  matrix theory:    mean error %.3f, largest %.3f (field %d)   -> %s' % (err.mean(), err.max(), rows[err.argmax()][0], 'FAILS' if err.mean() > LIMIT else 'holds'))
    change, e = gap.mean() - GAP128, math.hypot(np.linalg.norm(SE) / len(SE), SE128)
    v = 'CLOSING' if change < -max(MARGIN, 2 * e) else 'GROWING' if change > max(MARGIN, 2 * e) else 'LEVEL'
    print('B  lasting gap:      sampled - standard theory %.3f on average, change from N = 128 %+.3f (se %.3f); the matrix theory predicts %+.3f   -> %s' % (gap.mean(), change, e, (M - D).mean() - GAP128, v))
    r = T[15]; v = 'NOT DECIDED, the starts disagree' if max(abs(x['z']) for x in r) > 3 else 'FAILS' if min(x['p'] for x in r) <= .001 else 'holds'
    print('C  one state in 15:  smallest p %.3f, largest gap between starts %.1f standard errors   -> %s' % (min(x['p'] for x in r), max(abs(x['z']) for x in r), v))
    print('\nfield 15, every quantity')
    for x in r:
        print('    %-9s mean %7.3f  sd %.3f  z %+.1f  corr %4.0f moves  dip %.4f  p %.3f' % (S.NAMES[x['q']], x['mean'], x['sd'], x['z'], x['corr'], x['dip'], x['p']))
    print('    vortices: positive %.2f %.2f, negative %.2f %.2f, middle axis %.2f' % tuple(r[0]['layout']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); R = S.ROOT
    p.add_argument('what', choices=['pilot', 'run', 'check', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, default=0, help='pilot: dollars per hour of the machine')
    p.add_argument('--budget', type=float, default=0, help='pilot: the amount James agreed to')
    p.add_argument('--out', default=os.path.join(R, 'results', 'step8'))
    p.add_argument('--prediction', default=os.path.join(R, 'cloud', 'step8_prediction.csv'))
    p.add_argument('--surrogates', type=int, default=999)
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every chain')
    a = p.parse_args()
    if (a.scale != 1 or N != 256) and os.path.basename(os.path.normpath(a.out)) == 'step8':
        p.error('a rehearsal needs its own --out, or its short files would pass for finished chains')
    {'pilot': pilot, 'run': run, 'check': check, 'analyze': analyze}[a.what](a)
