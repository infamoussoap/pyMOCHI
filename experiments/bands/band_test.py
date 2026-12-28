"""Which noise scales erode the vortices?  N = 64, the random fields of step 2 (degrees 2..8, unit rms), seeds 1..32.

Arms
  plain           the unmodified flow
  off_LO-HI       the velocity made by degrees LO..HI is switched off; their vorticity stays and is still carried around.
                  Flow and equilibrium sampler both use the energy without those degrees, so all eigenvalues are kept.
  add_LO-HI       white noise of enstrophy 2.25 added to the start in degrees LO..HI (this matches the noise of N = 32)
tau: ensemble definition of python/step2_relaxation.py, unchanged (window 100, smoothing 64, 1/e of the peak of the field-mean excess),
with paired bootstrap over fields for the ratio to the plain arm.

  python3 experiments/bands/band_test.py check                       compare this build with the reference files made on Linux
  python3 experiments/bands/band_test.py run --workers 8             all jobs; finished jobs are skipped, so repeat the command to resume
  python3 experiments/bands/band_test.py analyze [--seeds 1-32]
"""
import argparse, os, platform, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'python'))
import step2_relaxation as s2
from zeitlin import Zeitlin
EXE = os.environ.get('ZEITLIN_BAND', os.path.join(HERE, 'zeitlin_band.' + platform.system()))
N, DT, ADD = 64, 0.025, 2.25
ARMS = {'plain': (None, None, 12000), 'off_9-15': ((9, 15), None, 12000), 'off_16-31': ((16, 31), None, 12000), 'off_32-63': ((32, 63), None, 12000),
        'off_9-63': ((9, 63), None, 12000), 'add_9-63': (None, (9, 63), 6000), 'add_9-15': (None, (9, 15), 6000), 'add_32-63': (None, (32, 63), 6000)}


def call(out, *a):
    if os.path.exists(out + '_final.bin'):
        return 'already done'
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    r = subprocess.run([EXE] + [str(x) for x in a] + ['--out', out + '.part'], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(out + ': ' + r.stderr)
    os.replace(out + '.part.csv', out + '.csv')
    os.replace(out + '.part_final.bin', out + '_final.bin')
    return r.stdout.strip()


def check(a):
    os.makedirs(a.out, exist_ok=True)
    R = lambda f: np.fromfile(f, complex)
    for ref, extra in (('plain', []), ('off16-31', ['--band', '16,31,0'])):
        o = os.path.join(a.out, 'check_' + ref)
        if os.path.exists(o + '_final.bin'):
            os.remove(o + '_final.bin')
        print(call(o, '--N', N, '--init', os.path.join(HERE, 'check_start.bin'), '--flow', 50, '--dt', DT, '--record', 5, *extra))
        d = np.abs(R(o + '_final.bin') - R(os.path.join(HERE, 'check_%s_t50.bin' % ref))).max()
        print('%s: largest difference from the Linux result at t = 50: %.2g  %s' % (ref, d, 'OK' if d < 1e-6 else 'MISMATCH'))


def arm_job(arm, s, out, z, scale):
    """One field in one arm: the flow, then an equilibrium chain from each end of it."""
    off, add, T = ARMS[arm]
    b = os.path.join(out, '%s_s%d' % (arm, s))
    if not os.path.exists(b + '_start.bin'):
        W = z.random_field(np.random.default_rng(s), 2, 8)
        if add:
            W = W + np.sqrt(ADD) * z.random_field(np.random.default_rng(1000 + s), *add)
        W.tofile(b + '_start.bin')
    band = ['--band', '%d,%d,0' % off] if off else []
    msg = [call(b + '_flow', '--N', N, '--init', b + '_start.bin', '--flow', T * scale, '--dt', DT, '--record', 5, *band)]
    for j, init in enumerate((b + '_start.bin', b + '_flow_final.bin')):
        msg.append(call(b + '_eq%d' % j, '--N', N, '--init', init, '--burn', int(2000 * scale), '--eps', 0.1 / N, '--steps', 10, '--traj', int(3000 * scale),
                        '--seed', 100 * s + j, *band))
    return ' | '.join(msg)


def run(a):
    os.makedirs(a.out, exist_ok=True)
    t0, z = time.time(), Zeitlin(N)
    with ThreadPoolExecutor(a.workers) as ex:      # field by field, so every prefix of the seeds is a complete set
        todo = {ex.submit(arm_job, arm, s, a.out, z, a.scale): (arm, s) for s in a.seeds for arm in ARMS}
        for k, f in enumerate(as_completed(todo)):
            print('%d/%d %s seed %d | %s | %.0f s' % ((k + 1, len(todo)) + todo[f] + (f.result(), time.time() - t0)), flush=True)
    print('ALL DONE', flush=True)


def analyze(a):
    read = lambda f: np.genfromtxt(f, delimiter=',', names=True)
    seeds = [s for s in a.seeds if all(os.path.exists(os.path.join(a.out, '%s_s%d_eq1_final.bin' % (m, s))) for m in ARMS)]
    print('fields with every arm finished: %d (%s)' % (len(seeds), ' '.join(map(str, seeds))))
    w = s2.WINDOW // s2.RECORD
    idx = np.random.default_rng(0).integers(0, len(seeds), (4000, len(seeds)))
    for col in ('kurt_fixed64', 'kurt_fixed32'):
        X, info = {}, {}
        for m in ARMS:
            x, keq, d, err = [], [], [], 0
            for s in seeds:
                b = os.path.join(a.out, '%s_s%d' % (m, s))
                f, e = read(b + '_flow.csv'), [read(b + '_eq%d.csv' % j)[col] for j in (0, 1)]
                k = np.r_[e[0], e[1]].mean()
                x.append(s2.smooth(f[col]) - k); keq.append(k); d.append(e[0].mean() - e[1].mean()); err = max(err, np.abs(f['energy_error']).max())
            X[m] = (f['time'][w // 2:][:len(x[0])], np.array(x)); info[m] = (np.mean(keq), np.mean(d), err)
        for name, frac in (('1/e', np.exp(-1)), ('1/2', .5), ('1/5', .2)):
            T = {m: (s2.ensemble_tau(t, A.mean(0), frac), np.array([s2.ensemble_tau(t, A[i].mean(0), frac) for i in idx])) for m, (t, A) in X.items()}
            print('\nsmoothing %s, threshold %s%s' % (col[-2:], name, '   PRIMARY' if (col, name) == ('kurt_fixed64', '1/e') else ''))
            for m in ARMS:
                with np.errstate(invalid='ignore'):
                    r = T[m][1] / T['plain'][1]
                r[np.isnan(r)] = np.inf
                q = lambda v: tuple(np.percentile(v, [2.5, 97.5], method='nearest'))
                t, A = X[m]
                print('  %-10s tau %6.0f [%.0f, %.0f]  ratio to plain %.2f [%.2f, %.2f]  | peak %.2f at %.0f, end excess %.2f, k_eq %.2f (two starts differ by %.3f), energy error %.4f' % (
                    (m, T[m][0]) + q(T[m][1]) + (T[m][0] / T['plain'][0],) + q(r) + (A.mean(0).max(), t[A.mean(0).argmax()], A.mean(0)[-400:].mean()) + info[m]))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['check', 'run', 'analyze'])
    p.add_argument('--seeds', default='1-32')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--scale', type=float, default=1, help='shorten every job, for a trial only')
    p.add_argument('--out', default=os.path.join(HERE, '..', '..', 'results', 'bands'))
    a = p.parse_args()
    lo, hi = map(int, a.seeds.split('-'))
    a.seeds = range(lo, hi + 1)
    dict(check=check, run=run, analyze=analyze)[a.what](a)
