"""Compare the control (energy, enstrophy, angular momentum fixed) with the exact sampler and the late flow.

Run:  python3 experiments/control/run_control.py [--draws 10000]        (needs NumPy; a few minutes on one core; reads results/, writes experiments/control/control_vs_exact.csv)
Fields and kurtosis are those of python/step2_relaxation.py: seeds 1..16, degrees 2..8, smoothing exp(-l(l+1)/64).
"""
import argparse, csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..', '..')
sys.path[:0] = [HERE, os.path.join(ROOT, 'python')]
from zeitlin import Zeitlin
from control_sampler import ControlSampler, FastKurtosis

def dirs(N, s):
    """folders of the exact chains and of the flow"""
    return ('step2_laptop_eq', 'step2_gcp_preliminary') if N == 64 else ('step2', 'step2') if s <= 8 else ('step2_laptop_N32', 'step2_laptop_N32')


read = lambda d, f: np.genfromtxt(os.path.join(ROOT, 'results', d, f), delimiter=',', names=True)['kurt_fixed64']
blocks = lambda x, n=10: [b.mean() for b in np.array_split(x, n)]

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--draws', type=int, default=10000); a = p.parse_args()
    rows = []
    for N in (32, 64):
        z = Zeitlin(N); K = FastKurtosis(z, 64)
        for s in range(1, 17):
            S = ControlSampler(z, z.random_field(np.random.default_rng(s), 2, 8))
            rng = np.random.default_rng([N, s])
            k = np.concatenate([K(S.draw(rng, 1000)) for _ in range(max(1, a.draws // 1000))])
            b = np.concatenate([blocks(read(dirs(N, s)[0], 'N%d_seed%d_eq%d.csv' % (N, s, j))) for j in (0, 1)])
            f = read(dirs(N, s)[1], 'N%d_seed%d_flow.csv' % (N, s)); f = f[len(f) // 2:]
            rows.append(dict(N=N, seed=s, control=k.mean(), control_se=k.std() / len(k) ** .5, exact=b.mean(), exact_se=b.std(ddof=1) / len(b) ** .5,
                             flow_late=f.mean(), flow_se=np.std(blocks(f), ddof=1) / 10 ** .5))
            print('N=%d field %d: control %.4f (%.4f) | exact %.4f (%.4f) | late flow %.4f (%.4f)' % tuple(rows[-1].values()), flush=True)
        d = np.array([r['exact'] - r['control'] for r in rows if r['N'] == N])
        print('N=%d: exact minus control, mean over fields %.3f (se %.3f), rms %.3f' % (N, d.mean(), d.std(ddof=1) / len(d) ** .5, (d * d).mean() ** .5))
    with open(os.path.join(HERE, 'control_vs_exact.csv'), 'w', newline='') as h:
        w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows(rows)
