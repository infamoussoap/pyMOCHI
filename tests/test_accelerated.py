"""Check the accelerated HMC solver and its delayed reverse tests.

Run make samplers and then python tests/test_accelerated.py.
Set ZEITLIN_DA to test a particular build.
"""

from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from cmc import ConstrainedSampler
from zeitlin import Zeitlin


DEFAULT = ROOT / 'fast' / ('zeitlin_fast_da.' + platform.system())
EXE = os.environ.get('ZEITLIN_DA', DEFAULT)


def run(folder, n, out, *options):
    cmd = [EXE, '--N', n, '--init', folder / 'W.bin', '--out', folder / out,
           '--accelerated', *options]
    proc = subprocess.run(list(map(str, cmd)), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    return proc.stdout.strip()


def integrate(folder, W, p, eps, steps):
    n = len(W)
    W.tofile(folder / 'W.bin')
    p.tofile(folder / 'p.bin')
    run(folder, n, 'path', '--steps', steps, '--eps', eps,
        '--check', folder / 'p.bin')

    def read(name):
        data = np.fromfile(folder / name, complex)
        return data.reshape(n, n)

    return read('path_W.bin'), read('path_p.bin')


def check_trajectory(folder, n):
    rng = np.random.default_rng(n)
    z = Zeitlin(n)
    W = z.random_field(rng, 2, min(8, n - 1))
    solver = ConstrainedSampler(z, z.energy(W))
    state = solver.prepare(W)
    A = rng.normal(size=W.shape) + 1j * rng.normal(size=W.shape)
    p = solver.tangent((A + A.conj().T) / 2, state[1], state[2])
    eps = min(.025, .8 / n)
    steps = 10

    W1, p1 = integrate(folder, W, p, eps, steps)
    W2, p2 = integrate(folder, W1, -p1, eps, steps)
    assert np.max(abs(W2 - W)) < 1e-8
    assert np.max(abs(p2 + p)) < 1e-8
    assert np.max(abs(W1 - W)) > 1e-3

    q = p.copy()

    for _ in range(steps):
        state, q = solver.step(state, q, eps)

    assert np.max(abs(W1 - state[0])) < 1e-8
    assert np.max(abs(p1 - q)) < 1e-8
    assert np.max(abs(np.linalg.eigvalsh(W1) - np.linalg.eigvalsh(W))) < 1e-10


def check_screening(folder, energy_only):
    n = 12
    z = Zeitlin(n)
    W = z.random_field(np.random.default_rng(37), 2, 7)
    W.tofile(folder / 'W.bin')
    steps, draws = 6, 240
    args = ['--steps', steps, '--traj', draws, '--eps', .01, '--seed', 631,
            '--burn', 90, '--target', .75]

    if energy_only:
        args.append('--energy-only')

    logs = []

    for out, flags in [('fast', []), ('audit', ['--audit-reversibility'])]:
        result = run(folder, n, out, *args, *flags)
        log = dict(t.split('=') for t in result.split())
        logs.append(log)
        assert 0 < float(log['accept']) < 1
        assert 0 < float(log['max_return_W']) < 1e-8
        assert 0 < float(log['max_return_p']) < 1e-8

    fast, audit = logs
    assert int(audit['screened']) == 0 < int(fast['screened'])
    assert int(audit['reverse_steps']) > int(fast['reverse_steps'])

    for suffix in ['.csv', '_final.bin']:
        a = (folder / ('fast' + suffix)).read_bytes()
        b = (folder / ('audit' + suffix)).read_bytes()
        assert a == b

    rows = np.genfromtxt(folder / 'fast.csv', delimiter=',', names=True)
    assert len(rows) == draws
    assert np.max(rows['constraint_error']) <= 1e-13
    assert np.max(abs(rows['enstrophy_drift'])) < 1e-10


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        for size in (8, 17, 32, 64):
            check_trajectory(Path(tmp), size)

        for energy_only in (False, True):
            check_screening(Path(tmp), energy_only)

    print('Accelerated HMC checks passed.')
