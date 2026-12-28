"""Step 2: does the time to reach equilibrium grow with N?

Definitions, fixed on 24 December 2026 before any N = 64 result was seen:
  fields       eight random fields, degrees 2..8, seeds 1..8, the same physical field at every N; the pilot fields are not reused
  k(t)         kurtosis of the vorticity with fixed smoothing exp(-l(l+1)/64), averaged over a window of 100 time units
  k_eq         its microcanonical mean for that field and N, from the constrained sampler (two starts)
  excess       k(t) - k_eq
  PRIMARY tau  first time after the peak of the excess at which it is at most 1/e of the peak; censored at the end of the run
  robustness   the same with 1/2 and 1/5 of the peak, with the smoothing exp(-l(l+1)/32), and with half the time step
  comparison   paired by field: ratio tau(64)/tau(32), its median, and an exact sign test (seeds 1..8)
  ensemble tau added after the N = 32 results and before any N = 64 result: field 8 starts near equilibrium, so its peak
               is a late random fluctuation and its primary tau is meaningless.  The excess is averaged over the eight
               fields first; ensemble tau is the time after the peak of that average at which it is 1/e of the peak.
               Intervals: bootstrap over fields, the same resample at both N.
Stop rule: if the conclusion changes with the smoothing or the time step, the effect is numerical.

Run:  python3 python/step2_relaxation.py run --N 32 --dt 0.05 [--tag half] [--seeds 1-32] [--workers 16] [--out results/step2_gcp]
then  python3 python/step2_relaxation.py analyze [--seeds 1-32] [--out results/step2_gcp]
Every job is one single-threaded process.  Finished jobs are skipped, so an interrupted run is resumed by repeating the command.
"""
import argparse
import csv
import math
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from zeitlin import Zeitlin

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
EXE = os.environ.get('ZEITLIN_MC', os.path.join(ROOT, 'cpp', 'zeitlin_mc.' + platform.system()))
OUT = os.path.join(ROOT, 'results', 'step2')     # --out
SEEDS = range(1, 9)                              # --seeds
SIZES = (32, 64)                                 # --sizes, the two values of N that analyze compares
WINDOW, RECORD = 100, 5


def call(out, *a):
    """Run one single-threaded C++ job.  It writes under a temporary name, so a file with the final name is always complete."""
    if os.path.exists(out + '_final.bin'):
        return 'already done'
    r = subprocess.run([EXE] + [str(x) for x in a] + ['--out', out + '.part'], capture_output=True, text=True, env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
    assert r.returncode == 0, r.stderr
    os.replace(out + '.part.csv', out + '.csv')
    os.replace(out + '.part_final.bin', out + '_final.bin')
    return r.stdout.strip()


def run(a):
    os.makedirs(OUT, exist_ok=True)
    t, z = time.time(), Zeitlin(a.N)
    flows, starts, lates = [], [], []
    for s in SEEDS:
        base = os.path.join(OUT, 'N%d_seed%d' % (a.N, s))
        name = base + ('_' + a.tag if a.tag else '')
        W = z.random_field(np.random.default_rng(s), 2, 8)
        W.tofile(name + '_start.bin')
        flows.append((name + '_flow', '--N', a.N, '--init', name + '_start.bin', '--flow', a.T, '--dt', a.dt, '--record', RECORD))
        for j, (init, jobs) in enumerate(((base + '_start.bin', starts), (base + '_flow_final.bin', lates))):
            jobs.append((base + '_eq%d' % j, '--N', a.N, '--init', init, '--E', repr(float(z.energy(W))), '--burn', 2000, '--eps', 0.1 / a.N, '--steps', 10,
                         '--traj', a.traj, '--seed', 100 * s + j))
    # flows first (longest); the equilibrium chains that start from a finished flow go last
    for batch in ([flows] if a.tag else [flows + starts, lates]):
        with ThreadPoolExecutor(a.workers) as ex:
            todo = {ex.submit(call, *j): j[0] for j in batch}
            for f in as_completed(todo):
                print('%s | %s | %.0f s' % (os.path.basename(todo[f]), f.result(), time.time() - t), flush=True)


def smooth(x):
    w = WINDOW // RECORD
    return np.convolve(x, np.ones(w) / w, 'valid')


def tau(time_, k, keq, frac):
    """(relaxation time, censored?, peak excess)"""
    w = WINDOW // RECORD
    x, t = smooth(k) - keq, time_[w // 2:][:len(k) - w + 1]
    p = int(np.argmax(x))
    hit = np.nonzero(x[p:] <= frac * x[p])[0]
    return (t[p + hit[0]], False, x[p]) if len(hit) else (t[-1], True, x[p])


def load(N, seed, tag=''):
    base = os.path.join(OUT, 'N%d_seed%d' % (N, seed))
    f = np.genfromtxt(base + ('_' + tag if tag else '') + '_flow.csv', delimiter=',', names=True)
    e = [np.genfromtxt(base + '_eq%d.csv' % j, delimiter=',', names=True) for j in (0, 1)]
    return f, e


def sign_test(up, n):
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(up, n - up), n + 1)) / 2 ** n)


def ensemble(N, tag, col):
    """Smoothed excess of every field, shape (fields, times), and the window-centered times."""
    X = []
    for s in SEEDS:
        f, e = load(N, s, tag)
        X.append(smooth(f[col]) - np.r_[e[0][col], e[1][col]].mean())
    w = WINDOW // RECORD
    return f['time'][w // 2:][:len(X[0])], np.array(X)


def ensemble_tau(t, m, frac=math.exp(-1)):
    p = int(np.argmax(m))
    hit = np.nonzero(m[p:] <= frac * m[p])[0]
    return t[p + hit[0]] if len(hit) else np.inf


def analyze_ensemble(tags):
    for tag in tags:
        for col in ('kurt_fixed64', 'kurt_fixed32'):
            (t, A), (_, B) = (ensemble(N, tag, col) for N in SIZES)
            rng = np.random.default_rng(0)
            n = len(SEEDS)
            idx = rng.integers(0, n, (4000, n))
            bt = np.array([[ensemble_tau(t, X[i].mean(0)) for X in (A, B)] for i in idx])
            with np.errstate(invalid='ignore'):
                ra = bt[:, 1] / bt[:, 0]
            ra[np.isnan(ra)] = np.inf
            pc = lambda v: tuple(np.percentile(v, [2.5, 97.5], method='nearest'))
            print('ENSEMBLE dt=%-4s smoothing %s | tau(N1) %.0f [%.0f, %.0f] | tau(N2) %.0f [%.0f, %.0f] | ratio %.2f [%.2f, %.2f] (95%% bootstrap over fields)' % (
                (tag or 'full', col[-2:], ensemble_tau(t, A.mean(0))) + pc(bt[:, 0]) + (ensemble_tau(t, B.mean(0)),) + pc(bt[:, 1])
                + (ensemble_tau(t, B.mean(0)) / ensemble_tau(t, A.mean(0)),) + pc(ra)))


def analyze(a):
    rows = []
    n = len(SEEDS)
    print('N1 = %d, N2 = %d, fields %d to %d\n' % (SIZES + (SEEDS[0], SEEDS[-1])))
    sets = [(N, '') for N in SIZES] + [(N, 'half') for N in SIZES if all(os.path.exists(os.path.join(OUT, 'N%d_seed%d_half_flow.csv' % (N, s))) for s in SEEDS)]
    for N, tag in sets:
        for s in SEEDS:
            f, e = load(N, s, tag)
            for col in ('kurt_fixed64', 'kurt_fixed32'):
                m = [x[col].mean() for x in e]
                both = np.r_[e[0][col], e[1][col]]
                late = f[col][f['time'] >= f['time'][-1] / 2]
                for name, frac in (('half', .5), ('e', math.exp(-1)), ('fifth', .2)):
                    v, c, p = tau(f['time'], f[col], both.mean(), frac)
                    rows.append(dict(N=N, dt=tag or 'full', seed=s, smoothing=col[-2:], threshold=name, tau=v, censored=int(c), peak_excess=p, k_eq=both.mean(), sd_eq=both.std(),
                                     eq_start_difference=m[0] - m[1], flow_late_mean=late.mean(), flow_late_sd=late.std(), max_energy_error=np.abs(f['energy_error']).max()))
    with open(os.path.join(OUT, 'table.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows({k: ('%.6g' % v if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    get = lambda **q: [r for r in rows if all(r[k] == v for k, v in q.items())]
    for dt in sorted({r['dt'] for r in rows}):
        for sm in ('64', '32'):
            for th in ('half', 'e', 'fifth'):
                A, B = (get(N=N, dt=dt, smoothing=sm, threshold=th) for N in SIZES)
                if not (A and B):
                    continue
                x, y = (np.array([r['tau'] for r in q]) for q in (A, B))
                up = int((y > x).sum())
                print('%s dt=%-4s smoothing %s threshold %-5s | tau(N1) %s (censored %d) median %.0f | tau(N2) %s (censored %d) median %.0f | median ratio %.2f, longer in %d of %d, sign test p = %.3f' % (
                    'PRIMARY' if (dt, sm, th) == ('full', '64', 'e') and list(SEEDS) == list(range(1, 9)) and SIZES == (32, 64) else '       ', dt, sm, th, x.round().astype(int).tolist(), sum(r['censored'] for r in A), np.median(x),
                    y.round().astype(int).tolist(), sum(r['censored'] for r in B), np.median(y), np.median(y / x), up, n, sign_test(up, n)))
    analyze_ensemble([t for t in ('', 'half') if all((N, t) in sets for N in SIZES)])
    print('\nlate half of the run against equilibrium (smoothing 64)')
    for r in get(dt='full', smoothing='64', threshold='e'):
        print('N=%d seed %d: flow mean %.3f sd %.3f | equilibrium mean %.3f sd %.3f (two starts differ by %.3f)' % (
            r['N'], r['seed'], r['flow_late_mean'], r['flow_late_sd'], r['k_eq'], r['sd_eq'], r['eq_start_difference']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['run', 'analyze'])
    p.add_argument('--N', type=int, default=32)
    p.add_argument('--T', type=float, default=20000)
    p.add_argument('--dt', type=float, default=0.05)
    p.add_argument('--tag', default='')
    p.add_argument('--traj', type=int, default=3000)
    p.add_argument('--seeds', default='1-8', help='first-last')
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes at once; use the number of physical cores')
    p.add_argument('--sizes', default='32,64', help='analyze: the two values of N to compare')
    p.add_argument('--out', default=OUT)
    a = p.parse_args()
    first, last = map(int, a.seeds.split('-'))
    SEEDS, OUT, SIZES = range(first, last + 1), os.path.abspath(a.out), tuple(map(int, a.sizes.split(',')))
    run(a) if a.what == 'run' else analyze(a)
