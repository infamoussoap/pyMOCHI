"""Brute-force microcanonical samples for N = 4, saved to data/reference_N4.npz (a few minutes).

Haar matrices are kept when energy (and momentum) fall in a thin shell around the target.
Nothing here uses the sampler, so it is an independent reference for both implementations.
"""
import os
import sys
import time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'python'))
from zeitlin import Zeitlin

N = 4
LAM = np.array([-1.3, -0.4, 0.2, 1.5])


def haar_orbit(rng, n):
    Z = rng.normal(size=(n, N, N)) + 1j * rng.normal(size=(n, N, N))
    Q, R = np.linalg.qr(Z)
    d = np.einsum('nii->ni', R)
    Q = Q * (d / np.abs(d))[:, None, :]
    return np.einsum('nij,j,nkj->nik', Q, LAM, Q.conj())


def degree_projectors(z):
    P = np.zeros((N, N * N, N * N), complex)
    for k, B in enumerate(np.eye(N * N).reshape(-1, N, N)):
        for m in range(-(N - 1), N):
            dg, am = np.diagonal(B, m), abs(m)
            v = z.V[am, :N - am, :N - am]
            for a in range(N - am):
                P[am + a, :, k] += np.diag(v[:, a] * (v[:, a] @ dg), m).ravel()
    return P


def batch_stats(z, Pl, W):
    F = W.reshape(len(W), -1)
    e = np.stack([(np.abs(F @ Pl[l].T) ** 2).sum(1) / (2 * N * l * (l + 1)) for l in range(1, N)], 1)
    L = np.stack([(F @ a.conj().ravel()).real for a in z.x], 1) / N
    return e.sum(1), L, e[:, 1] / e.sum(1)


def kurtosis(z, W):
    C, w = z.coherent_grid()
    q = np.einsum('gi,nij,gj->ng', C.conj(), W, C, optimize=True).real
    return (q ** 4 @ w) / (q ** 2 @ w) ** 2


def draw(job):
    """Shell draws from one seed: (l=2 share, kurtosis, |L|^2) of the kept matrices."""
    name, E, dE, total, seed = job
    z = Zeitlin(N)
    Pl, rng, keep = degree_projectors(z), np.random.default_rng(seed), [np.zeros((0, 3))]
    for _ in range(total // 200000):
        W = haar_orbit(rng, 200000)
        H, L, share = batch_stats(z, Pl, W)
        k = np.abs(H - E) < dE
        if name == 'full':
            k &= np.linalg.norm(L, axis=1) < 0.05      # the tests extrapolate to |L| = 0
        if k.any():
            keep.append(np.c_[share[k], kurtosis(z, W[k]), (L[k] ** 2).sum(1)])
    return np.concatenate(keep)


def main():
    z, out = Zeitlin(N), dict(lam=LAM)
    H, L, _ = batch_stats(z, degree_projectors(z), haar_orbit(np.random.default_rng(10), 400000))
    near = np.linalg.norm(L, axis=1) < 0.1
    with Pool(4) as pool:
        for name, total, E, dE in (('energy', 40_000_000, np.quantile(H, 0.35), 0.01 * H.std()),
                                   ('full', 160_000_000, np.quantile(H[near], 0.35), 0.05 * H.std())):
            t = time.time()
            keep = np.concatenate(pool.map(draw, [(name, E, dE, total // 4, 100 + i) for i in range(4)]))
            out['E_' + name], out['samples_' + name] = E, keep
            print(name, 'E = %.6f' % E, len(keep), 'samples', 'means', keep.mean(0), '%.0f s' % (time.time() - t), flush=True)
    folder = os.path.join(HERE, '..', 'data')
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(os.path.join(folder, 'reference_N4.npz'), **out)


if __name__ == '__main__':
    main()
