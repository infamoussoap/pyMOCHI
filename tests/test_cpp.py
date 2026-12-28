"""Checks the C++ sampler against Python (same steps, same numbers) and against brute force at N = 4.

Run:  make -C cpp && python3 tests/test_cpp.py
"""
import os
import platform
import subprocess
import sys
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
sys.path.insert(0, HERE)
from zeitlin import Zeitlin
from cmc import ConstrainedSampler
from test_python import herm, start_state, zscores

EXE = os.environ.get('ZEITLIN_MC', os.path.join(HERE, '..', 'cpp', 'zeitlin_mc.' + platform.system()))


def run(*a):
    r = subprocess.run([EXE] + [str(x) for x in a], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_same_steps(tmp):
    for N in (5, 16, 33, 64):
        rng = np.random.default_rng(N)
        z = Zeitlin(N)
        W = z.random_field(rng, 2, min(8, N - 1))
        p = herm(rng, N)
        W.tofile(tmp + '/W.bin'); p.astype(complex).tofile(tmp + '/p.bin')
        s = ConstrainedSampler(z, z.energy(W))
        st = s.prepare(W)
        q = s.tangent(p, st[1], st[2])
        for _ in range(5):
            st, q = s.step(st, q, 0.03)
        out = [float(v) for v in run('--N', N, '--init', tmp + '/W.bin', '--check', tmp + '/p.bin', '--eps', 0.03, '--steps', 5, '--out', tmp + '/c').split()]
        W1, p1 = (np.fromfile(tmp + f, complex).reshape(N, N) for f in ('/c_W.bin', '/c_p.bin'))
        ref = np.r_[z.observables(st[0]), z.fixed_kurtosis(st[0], 64), z.fixed_kurtosis(st[0], 32), np.linalg.slogdet(st[2])[1]]
        e = (np.abs(W1 - st[0]).max(), np.abs(p1 - q).max(), np.abs(np.array(out) - ref).max())
        print('N = %2d: after 5 steps, largest difference in W %.0e, momentum %.0e, observables %.0e' % ((N,) + e))
        assert max(e) < 1e-7


def test_flow(tmp):
    """C++ flow against the independent Python iteration, and conservation laws."""
    for N, dt in ((16, 0.1), (32, 0.05), (64, 0.025)):
        z = Zeitlin(N)
        W = z.random_field(np.random.default_rng(N), 2, 8)
        W.tofile(tmp + '/f.bin')
        run('--N', N, '--init', tmp + '/f.bin', '--flow', 5, '--dt', dt, '--record', 1, '--out', tmp + '/f')
        X = W
        for _ in range(round(5 / dt)):
            X = z.flow_step(X, dt)
        C = np.fromfile(tmp + '/f_final.bin', complex).reshape(N, N)
        d = np.genfromtxt(tmp + '/f.csv', delimiter=',', names=True)
        spec = np.abs(np.linalg.eigvalsh(C) - np.linalg.eigvalsh(W)).max()
        print('flow N = %2d: difference from Python at t = 5 %.0e, moved %.1f, spectrum drift %.0e, energy error %.0e, momentum error %.0e' % (
            N, np.abs(C - X).max(), np.abs(C - W).max(), spec, np.abs(d['energy_error']).max(), d['momentum_error'].max()))
        assert np.abs(C - X).max() < 1e-7 and spec < 1e-10


def test_same_field(tmp):
    """One seed must give one physical field: energy and fixed-smoothing kurtosis agree between sizes."""
    a = [(lambda z, W: (z.energy(W), z.fixed_kurtosis(W, 64)))(z, z.random_field(np.random.default_rng(3), 2, 8)) for z in map(Zeitlin, (32, 64))]
    print('same field at N = 32 and 64: energy %.6f %.6f, kurtosis %.6f %.6f' % (a[0][0], a[1][0], a[0][1], a[1][1]))
    assert np.allclose(a[0], a[1], rtol=1e-8)


def test_measure(tmp, name, n):
    d = np.load(os.path.join(HERE, '..', 'data', 'reference_N4.npz'))
    ref, E = d['samples_' + name], float(d['E_' + name])
    s = ConstrainedSampler(Zeitlin(4), E, use_L=name == 'full')
    start_state(np.random.default_rng(8), d['lam'], s).tofile(tmp + '/W.bin')
    for gram in (True, False):
        a = ['--N', 4, '--init', tmp + '/W.bin', '--E', repr(E), '--traj', n, '--eps', 0.2, '--steps', 4, '--seed', 3, '--out', tmp + '/m']
        info = run(*a, *(['--energy-only'] if name == 'energy' else []), *([] if gram else ['--no-gram']))
        x = np.genfromtxt(tmp + '/m.csv', delimiter=',', names=True)['share_l2' if name == 'energy' else 'kurtosis'][200:]
        zs, m = zscores(x, ref, name, 100)
        print('measure, constraints %-6s Gram factor %-5s: mean %.4f, brute force %.4f, z-scores %.1f %.1f | %s' % (name, gram, x.mean(), m, zs[0], zs[1], info))
        if gram:
            assert max(map(abs, zs)) < 4


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test_same_steps(tmp)
        test_same_field(tmp)
        test_flow(tmp)
        if '--no-reference' not in sys.argv:
            test_measure(tmp, 'energy', 400000)
            test_measure(tmp, 'full', 400000)
    print('all tests passed')
