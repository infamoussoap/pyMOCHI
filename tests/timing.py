"""Seconds per 8-step trajectory, C++ against Python (one core each)."""
import os
import platform
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'python'))
from zeitlin import Zeitlin
from cmc import ConstrainedSampler

with tempfile.TemporaryDirectory() as T:
    for N, eps, n in ((32, .01, 20), (64, .005, 10), (128, .0025, 4)):
        z = Zeitlin(N)
        W = z.random_field(np.random.default_rng(1), 2, 8)
        W.tofile(T + '/w.bin')
        r = subprocess.run([ROOT + '/cpp/zeitlin_mc.' + platform.system(), '--N', str(N), '--init', T + '/w.bin', '--traj', '20', '--every', '20', '--eps', str(eps), '--steps', '8', '--out', T + '/q'],
                           capture_output=True, text=True, check=True).stdout
        c = float(r.split('seconds=')[1]) / 20
        s, rng = ConstrainedSampler(z, z.energy(W)), np.random.default_rng(0)
        st, t = s.prepare(W), time.time()
        for _ in range(n):
            st = s.trajectory(st, rng, eps, 8)
        p = (time.time() - t) / n
        print('N = %3d: C++ %.4f s, Python %.4f s, ratio %.1f' % (N, c, p, p / c), flush=True)
