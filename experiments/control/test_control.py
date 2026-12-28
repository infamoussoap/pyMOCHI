"""Tests of control_sampler.py: constraints, the project's kurtosis, and an exact integral at N = 5.   python3 experiments/control/test_control.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..', 'python')]
from zeitlin import Zeitlin
from control_sampler import ControlSampler, FastKurtosis

rng = np.random.default_rng(1)
z = Zeitlin(32); W0 = z.random_field(np.random.default_rng(1), 1, 8); S = ControlSampler(z, W0); c = S.draw(rng, 10); k = FastKurtosis(z, 64)(c)
for x, kx in zip(c, k):
    W = S.matrix(x)
    assert abs(z.energy(W) / z.energy(W0) - 1) < 1e-11 and abs(np.vdot(W, W).real / np.vdot(W0, W0).real - 1) < 1e-11
    assert np.abs(z.momentum(W) - z.momentum(W0)).max() < 1e-12 and abs(np.trace(W)) < 1e-10
    assert abs(kx - z.fixed_kurtosis(W, 64)) < 1e-11
z = Zeitlin(5); S = ControlSampler(z, z.random_field(np.random.default_rng(3), 1, 4))   # one free variable is left: s_3
s3 = np.linspace(0, S.A, 2000001)[1:-1]; a = S.A - s3; b = S.B - s3 / 12; s2 = (b - a / 20) / (1 / 6 - 1 / 20); s4 = a - s2; ok = (s2 > 0) & (s4 > 0)
p = s2[ok] ** 1.5 * s3[ok] ** 2.5 * s4[ok] ** 3.5; p /= p.sum(); m = (p * s2[ok]).sum(); sd = ((p * s2[ok] ** 2).sum() - m * m) ** .5
e = S.shells(rng, 400000)[:, 0]; t = (e.mean() - m) / (sd / len(e) ** .5)
print('N = 5: sampler %.5f, integral %.5f, z = %.2f; sd %.5f and %.5f' % (e.mean(), m, t, e.std(), sd))
assert abs(t) < 4 and abs(e.std() / sd - 1) < .01
print('all tests passed')
