"""Correctness tests for the Python prototype.  Run:  python3 tests/test_python.py  [--fast]

The decisive test is the last one: at N = 4 the sampler is compared with brute-force draws
from the microcanonical measure (data/reference_N4.npz, made by make_reference.py).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from zeitlin import Zeitlin
from cmc import ConstrainedSampler

FAST = '--fast' in sys.argv


def herm(rng, N):
    B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    return (B + B.conj().T) / 2


def test_model():
    rng = np.random.default_rng(0)
    z = Zeitlin(9)
    W = herm(rng, 9)
    W -= np.eye(9) * np.trace(W).real / 9
    P = z.stream(W)
    lap = sum(a @ (a @ P - P @ a) - (a @ P - P @ a) @ a for a in z.X)
    assert np.allclose(lap, W, atol=1e-11), 'stream matrix does not invert the Laplacian'
    assert abs(z.energy_spectrum(W).sum() - z.energy(W)) < 1e-12
    print('model: Laplacian inverse and energy spectrum OK')


def test_gradients_and_step():
    rng = np.random.default_rng(1)
    z = Zeitlin(12)
    W = z.random_field(rng, 2, 6)
    s = ConstrainedSampler(z, z.energy(W))
    A = herm(rng, 12)
    st = s.prepare(W)
    h = 1e-5
    f = lambda t: (lambda X: s.constraint(X, z.stream(X)))(s.rotate(W, A, t))
    err = np.abs((f(h) - f(-h)) / (2 * h) - s.dots(st[1], A)).max()
    assert err < 1e-8, err
    p = s.tangent(herm(rng, 12), st[1], st[2])
    a, q, ev = st, p, np.linalg.eigvalsh(W)
    for _ in range(20):
        a, q = s.step(a, q, 0.03)
    drift = np.abs(np.linalg.eigvalsh(a[0]) - ev).max()
    c = np.abs(s.constraint(a[0], z.stream(a[0]))).max()
    moved = np.abs(a[0] - W).max()
    b, q = a, -q
    for _ in range(20):
        b, q = s.step(b, q, 0.03)
    back = np.abs(b[0] - W).max()
    assert drift < 1e-11 and c < 1e-12 and back < 1e-9 and moved > 0.1
    print('step: gradient error %.0e, spectrum drift %.0e, constraint error %.0e, reversal error %.0e' % (err, drift, c, back))


def start_state(rng, lam, sampler):
    """A random point of the orbit, moved onto the constraint surface."""
    N = len(lam)
    while True:
        Q, _ = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
        try:
            return sampler.settle((Q * lam) @ Q.conj().T)
        except (RuntimeError, np.linalg.LinAlgError):
            continue


def zscores(x, ref, name, blocks=50):
    """z-scores of the first two moments of a chain x against brute force.

    ref has columns (l=2 share, kurtosis, |L|^2).  With momentum constrained, the draws come from
    a shell |L| < 0.05, so their moments are extrapolated linearly in |L|^2 to zero.
    """
    y = ref[:, 0 if name == 'energy' else 1]
    b = x[:len(x) // blocks * blocks].reshape(blocks, -1)
    out, means = [], []
    for q in (1, 2):
        A = np.c_[np.ones(len(y)), ref[:, 2]] if name == 'full' else np.ones((len(y), 1))
        c, *_ = np.linalg.lstsq(A, y ** q, rcond=None)
        var = ((y ** q - A @ c) ** 2).mean() * np.linalg.inv(A.T @ A)[0, 0]
        out.append(((x ** q).mean() - c[0]) / np.sqrt((b ** q).mean(1).var(ddof=1) / blocks + var))
        means.append(c[0])
    return out, means[0]


def test_measure(name, n_mc):
    d = np.load(os.path.join(HERE, '..', 'data', 'reference_N4.npz'))
    ref, lam, E = d['samples_' + name], d['lam'], float(d['E_' + name])
    col = 0 if name == 'energy' else 1            # with zero momentum the l=2 share is fixed at N=4, so use the kurtosis
    z = Zeitlin(4)
    for gram in (True, False):
        rng = np.random.default_rng(5)
        s = ConstrainedSampler(z, E, use_L=name == 'full', gram=gram)
        st = s.prepare(start_state(rng, lam, s))
        x = []
        for i in range(n_mc):
            st = s.trajectory(st, rng, 0.2 * rng.uniform(0.7, 1.3), 4)
            x.append(z.observables(st[0])[col])
        x = np.array(x[200:])
        zs, m = zscores(x, ref, name)
        t = s.stats
        print('measure, constraints %-6s Gram factor %-5s: mean %.4f, brute force %.4f, z-scores of two moments %.1f %.1f | accept %.2f, solver failures %.2f, reversal failures %.2f' % (
            name, gram, x.mean(), m, zs[0], zs[1], t['accept'] / t['traj'], t['fail_solve'] / t['traj'], t['fail_reverse'] / t['traj']))
        if gram:
            assert max(map(abs, zs)) < 4, 'sampler disagrees with brute force'


if __name__ == '__main__':
    test_model()
    test_gradients_and_step()
    if '--no-reference' not in sys.argv:
        n = 8000 if FAST else 40000
        test_measure('energy', n)
        test_measure('full', n)
    print('all tests passed')
