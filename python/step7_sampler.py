"""Step 7: the exact equilibrium of the 16 random-vortex fields (family B) at N = 128, to compare with two theories whose predictions were saved first.

  python3 python/step7_sampler.py pilot   --workers W --price P     time a move at full load, project hours and dollars, stop if over --budget
  python3 python/step7_sampler.py run     --workers W               42 chains; finished ones are skipped, so repeat it to resume
  python3 python/step7_sampler.py analyze --workers W               prints the report and writes fields.csv

The sampler, the starting patterns, the program and the quantities are those of step6_sampler.py, at N = 128 instead of 96:
every eigenvalue, the energy and zero angular momentum are fixed, and the first 300 moves only tune the step.
  field 15          4 chains from each of the two patterns, 28,000 moves, the first 5,000 left out
  fields 4 and 11   2 chains from each pattern, 7,000 moves, the first 500 left out (the slowest at N = 96 after field 15)
  the other 13      1 chain from each pattern, 3,000 moves, the first 500 left out

Fixed on 26 December 2026, before any of these chains ran.  kurtosis = smoothing exp(-l(l+1)/64), mean over all moves kept.
  A  matrix theory      FAILS if the mean over fields of |predicted - sampled| kurtosis is above 0.10 (it was 0.05 at N = 96)
  B  growing gap        change = mean of (sampled - standard theory) minus 2.717 (se 0.01), its value at N = 96.  GREW above +2 standard errors,
                        FAILS below -2, otherwise NO CLEAR CHANGE.  The matrix theory predicts only +0.03, so the gap is levelling off, not closing
  C  one state in 15    FAILS if Hartigan's dip test gives p <= 0.001 in at least one of five quantities, as in step 6.
                        NOT DECIDED if the two patterns' means differ by more than 3 standard errors in any of them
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
import step6_sampler as S
from start_fields import blob_field

N = int(os.environ.get('STEP7_N', 128))                      # another value for a rehearsal only
S.N = N                                                         # every function of step6_sampler.py reads it from there
LENGTH = {15: (28000, 4, 5000), 4: (7000, 2, 500), 11: (7000, 2, 500)}
JOBS = [(s, p, k, LENGTH.get(s, (3000, 1, 500))[0]) for s in [15, 4, 11] + [i for i in range(1, 17) if i not in LENGTH] for k in range(LENGTH.get(s, (0, 1, 0))[1]) for p in S.PATTERNS]
GAP96, SE96, LIMIT = 2.717, .01, .10


def original(a, s):
    """family B's field s; only its eigenvalues and energy are used"""
    return blob_field(S.model(), 3000 + s)


S.original = original


def one(x):
    a, j, moves, tune = x
    return j, S.chain(a, j, moves, tune)


def moves_of(a, j):
    return max(100, int(j[3] * a.scale))


def pilot(a):
    b = argparse.Namespace(**vars(a)); b.out = os.path.join(a.out, 'pilot'); os.makedirs(b.out, exist_ok=True)
    for f in os.listdir(b.out):
        os.remove(os.path.join(b.out, f))
    n = max(8, a.workers)
    with ProcessPoolExecutor(a.workers) as ex:
        sec = np.array([float(r.split('seconds=')[1]) for _, r in ex.map(one, [(b, (i % 16 + 1, 'l2prolate', i // 16, 0), 40, 200) for i in range(n)])]) / 40
    t = 1.15 * sec.mean(); load = [0.] * a.workers              # 15% more: the step is not fully tuned after 200 moves
    for j in JOBS:
        i = load.index(min(load)); load[i] += t * (j[3] + S.TUNE) / 3600
    wall = max(load) + .25                                      # a quarter of an hour for the analysis and uneven chains
    print('%.0f ms per move (slowest %.0f), %d at once' % (1e3 * sec.mean(), 1e3 * sec.max(), a.workers))
    print('projected: %.1f core-hours, about %.1f hours with %d workers, $%.2f' % (sum(load), wall, a.workers, wall * a.price))
    if wall * a.price > a.budget:
        sys.exit('STOP: over the budget of $%.2f.  Ask James before going on.' % a.budget)


def run(a):
    os.makedirs(a.out, exist_ok=True); ok, t0 = 0, time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        F = {ex.submit(one, (a, j, moves_of(a, j), S.TUNE)): j for j in JOBS}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(S.base(a, F[f])), repr(e) if e else f.result()[1], time.time() - t0), flush=True)
    print('%d of %d chains finished' % (ok, len(JOBS)))
    if ok < len(JOBS):
        sys.exit(1)
    print('ALL DONE')


def field(x):
    """per field: kurtosis with its standard error, then for each quantity the gap between the patterns in standard errors, and the dip test"""
    a, s, q = x; J = [j for j in JOBS if j[0] == s]; skip = LENGTH.get(s, (0, 0, 500))[2]
    X = []
    for j in J:
        x, f, keep = S.read(a, j); more = max(0, min(skip, moves_of(a, j) // 3) // S.EVERY - keep); X.append((x[more:], f['kurt_fixed64'][(keep + more) * S.EVERY:]))
    se = lambda v: v.std() * math.sqrt(S.act(v) / len(v))
    pat = np.array([list(S.PATTERNS).index(j[1]) for j in J]); y = [x[:, q] for x, k in X]
    m, e = np.array([v.mean() for v in y]), np.array([se(v) for v in y]); u, w = pat == 0, pat == 1
    z = (m[u].mean() - m[w].mean()) / math.sqrt((e[u] ** 2).sum() / u.sum() ** 2 + (e[w] ** 2).sum() / w.sum() ** 2)
    rng = np.random.default_rng([9, s, q]); d = S.dip(np.concatenate(y))
    p = (1 + sum(S.dip(np.concatenate([S.surrogate(v, rng) for v in y])) >= d for _ in range(a.surrogates))) / (1 + a.surrogates)
    out = dict(s=s, q=q, mean=m.mean(), sd=np.concatenate(y).std(), z=z, corr=max(S.act(v) for v in y) * S.EVERY, dip=d, p=p)
    if q == 0:
        k = [v for x, v in X]; out.update(K=np.mean([v.mean() for v in k]), se=math.sqrt(sum(se(v) ** 2 for v in k)) / len(k), layout=np.concatenate([x[:, 5:] for x, v in X]).mean(0))
    return out


def analyze(a):
    miss = [os.path.basename(S.base(a, j)) for j in JOBS if not os.path.exists(S.base(a, j) + '.npz')]
    if miss:
        sys.exit('STOP: %d chains are missing: %s' % (len(miss), ', '.join(miss)))
    with open(a.prediction) as f:
        P = {int(r['field']): (float(r['matrix_theory']), float(r['standard_theory'])) for r in csv.DictReader(f)}
    logs = [dict(v.split('=') for v in str(np.load(S.base(a, j) + '.npz')['log']).split() if '=' in v) for j in JOBS]
    worst = lambda q: max(np.abs(np.load(S.base(a, j) + '.npz')[q]).max() for j in JOBS)
    acc = [float(l['accept']) for l in logs]; c = worst('constraint_error')
    print('%d chains at N = %d | acceptance %.2f to %.2f | failed solves %d, failed reversals %d | worst constraint error %.1e%s | worst enstrophy drift %.1e' % (
        len(JOBS), N, min(acc), max(acc), sum(int(l['solve_fail']) for l in logs), sum(int(l['reverse_fail']) for l in logs), c, ' TOO LARGE' if c > 1e-9 else '', worst('enstrophy_drift')))
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(field, [(a, s, q) for s in range(1, 17) for q in range(5)]))
    T = {s: [r for r in R if r['s'] == s] for s in range(1, 17)}; rows = []
    print('\nfield  sampled (se)     matrix theory   standard theory   notes')
    for s, r in T.items():
        k, (m, t) = r[0], P[s]; note = []
        if max(abs(v['z']) for v in r) > 3: note.append('STARTS DISAGREE in ' + ', '.join(S.NAMES[v['q']] for v in r if abs(v['z']) > 3))
        if min(v['p'] for v in r) <= .001: note.append('TWO STATES by the dip test in ' + ', '.join(S.NAMES[v['q']] for v in r if v['p'] <= .001))
        print('%4d   %6.3f (%.3f)   %6.3f (%+.3f)   %6.3f (%+.3f)   %s' % (s, k['K'], k['se'], m, m - k['K'], t, t - k['K'], '; '.join(note)))
        rows.append([s, k['K'], k['se'], m, t] + [v[q] for v in r for q in ('mean', 'sd', 'z', 'corr', 'p')])
    with open(os.path.join(a.out, 'fields.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['field', 'kurtosis', 'se', 'matrix_theory', 'standard_theory'] + ['%s_%s' % (n, q) for n in S.NAMES for q in ('mean', 'sd', 'z', 'corr_moves', 'p')])
        w.writerows([['%.6g' % v for v in r] for r in rows])
    K, SE, M, D = np.array([r[1:5] for r in rows]).T; err, gap = np.abs(M - K), K - D
    print('\nA  matrix theory:    mean error %.3f, largest %.3f (field %d)   -> %s' % (err.mean(), err.max(), rows[err.argmax()][0], 'FAILS' if err.mean() > LIMIT else 'holds'))
    change, e = gap.mean() - GAP96, math.hypot(np.linalg.norm(SE) / len(SE), SE96)
    print('B  growing gap:      sampled - standard theory %.3f on average, change from N = 96 %+.3f (se %.3f)   -> %s' % (gap.mean(), change, e, 'GREW' if change > 2 * e else 'FAILS' if change < -2 * e else 'NO CLEAR CHANGE'))
    r = T[15]; v = 'NOT DECIDED, the starts disagree' if max(abs(x['z']) for x in r) > 3 else 'FAILS' if min(x['p'] for x in r) <= .001 else 'holds'
    print('C  one state in 15:  smallest p %.3f, largest gap between starts %.1f standard errors   -> %s' % (min(x['p'] for x in r), max(abs(x['z']) for x in r), v))
    print('\nfield 15, every quantity')
    for x in r:
        print('    %-9s mean %7.3f  sd %.3f  z %+.1f  corr %4.0f moves  dip %.4f  p %.3f' % (S.NAMES[x['q']], x['mean'], x['sd'], x['z'], x['corr'], x['dip'], x['p']))
    print('    vortices: positive %.2f %.2f, negative %.2f %.2f, middle axis %.2f' % tuple(r[0]['layout']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); R = S.ROOT
    p.add_argument('what', choices=['pilot', 'run', 'analyze'])
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once: the number of physical cores')
    p.add_argument('--price', type=float, default=0, help='pilot: dollars per hour of the machine')
    p.add_argument('--budget', type=float, default=5)
    p.add_argument('--out', default=os.path.join(R, 'results', 'step7'))
    p.add_argument('--prediction', default=os.path.join(R, 'cloud', 'step7_prediction.csv'))
    p.add_argument('--surrogates', type=int, default=999)
    p.add_argument('--scale', type=float, default=1, help='rehearsal only: shortens every chain')
    a = p.parse_args()
    if (a.scale != 1 or N != 128) and os.path.basename(os.path.normpath(a.out)) == 'step7':
        p.error('a rehearsal needs its own --out, or its short files would pass for finished chains')
    {'pilot': pilot, 'run': run, 'analyze': analyze}[a.what](a)
