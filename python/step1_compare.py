"""Step 1: does the energy mismatch of the pilot survive hard constraints?  (N = 32, about a minute on 4 cores)

For each of the four pilot fields the C++ sampler runs from two starts, the initial field and the
late state of the flow.  Writes results/step1_chains.npz and results/step1_summary.csv.
Run:  make -C cpp && python3 python/step1_compare.py
"""
import csv
import os
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
EXE = os.environ.get('ZEITLIN_MC', os.path.join(ROOT, 'cpp', 'zeitlin_mc.' + platform.system()))
BURN, MAIN = (2000, 0.012, 12), (4000, 0.025, 8)      # trajectories, step size, steps


def act(x):
    """Integrated autocorrelation time (Sokal window)."""
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    a = np.fft.irfft(f * f.conj())[:len(x)]
    t = 2 * np.cumsum(a / a[0]) - 1
    k = np.arange(len(t))
    return max(1.0, t[np.argmax(k > 5 * t)])


def chain(job):
    field, start, W, E, seed, tmp = job
    f = os.path.join(tmp, '%d_%s' % (field, start))
    W.astype(complex).tofile(f + '.bin')
    init = f + '.bin'
    for stage, (n, eps, k) in (('burn', BURN), ('main', MAIN)):
        r = subprocess.run([EXE, '--N', '32', '--init', init, '--E', repr(float(E)), '--traj', str(n), '--eps', str(eps), '--steps', str(k),
                            '--seed', str(seed), '--out', f + stage], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        init = f + stage + '_final.bin'
    return field, start, r.stdout.strip(), np.loadtxt(f + 'main.csv', delimiter=',', skiprows=1), np.fromfile(init, complex).reshape(32, 32)


def main():
    from zeitlin import Zeitlin
    z, d = Zeitlin(32), np.load(os.path.join(ROOT, 'data', 'pilot_fields_N32.npz'))
    keep, rows = {}, []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
        jobs = [(i, s, d['%s_%d' % (s, i)], z.energy(d['start_%d' % i]), 10 * i + j, tmp) for i in range(4) for j, s in enumerate(('start', 'late'))]
        for field, start, info, x, W in ex.map(chain, jobs):
            print('field', field + 1, 'from', start, '|', info, flush=True)
            keep['chain_%d_%s' % (field, start)], keep['final_%d_%s' % (field, start)] = x, W
    for i in range(4):
        flow = d['flow_%d' % i]
        late, soft = flow[flow[:, 0] >= 900], d['pilot_eq_%d' % i]
        for col, name in ((1, 'share_l2'), (2, 'kurtosis')):
            a, b = (keep['chain_%d_%s' % (i, s)][:, col] for s in ('start', 'late'))
            both = np.r_[a, b]
            se = [c.std() * np.sqrt(act(c) / len(c)) for c in (a, b)]
            rows.append(dict(field=i + 1, quantity=name, flow_late_mean=late[:, col].mean(), flow_late_sd=late[:, col].std(),
                             soft_pilot_mean=soft[:, col - 1].mean(), soft_pilot_sd=soft[:, col - 1].std(),
                             hard_mean=both.mean(), hard_sd=both.std(), hard_se=np.hypot(*se) / 2,
                             start_vs_late_z=(a.mean() - b.mean()) / np.hypot(*se)))
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, 'results', 'step1_chains.npz'), **keep)
    with open(os.path.join(ROOT, 'results', 'step1_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow({k: ('%.5g' % v if isinstance(v, float) else v) for k, v in r.items()})
            print({k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
