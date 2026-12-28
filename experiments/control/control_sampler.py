"""Control ensemble for Zeitlin's model: fixes ONLY energy, enstrophy and angular momentum (and the zero mean).

Target: flat (Lebesgue, = Liouville) measure on Hermitian W, conditioned on
    H(W) = E,   tr W^2 = tr W0^2,   L(W) = L(W0),   tr W = 0.
This is the control for python/cmc.py and cpp/zeitlin_mc.cpp, which also fix every eigenvalue of W.  The flat measure
is (measure on eigenvalues) x (Haar measure on U), so the control is exactly a mixture, over spectra, of the ensembles
those samplers draw from.

No Markov chain is needed.  In spherical-harmonic coordinates (degree l has 2l+1 real ones) let s_l be the squared norm
of degree l.  Angular momentum is the l = 1 part, so it is simply held fixed.  What is left is
    sum_l s_l = A,    sum_l s_l / (l(l+1)) = B,    density prod_l s_l^(k_l - 1),   k_l = (2l+1)/2,   l = 2..N-1,
with a uniform direction inside each degree.  Draw s_l for all but two degrees from Gamma(k_l, rate r_l), with
r_l = a (1 + g/(l(l+1))), solve the two constraints for s_2 and s_(N-1), and accept with probability proportional to the
density of those two.  sum r_l s_l is constant on the constraint set, so a and g change the acceptance rate, not the
target.  Every accepted draw is independent and exact.
"""
import math
import numpy as np


class ControlSampler:
    def __init__(self, model, W0):
        z = self.z = model
        N = self.N = z.N
        assert N >= 5
        c = self.coefficients(W0[None])[0]
        w = np.abs(c) ** 2
        w[1:] *= 2
        s = np.array([w[z.ell == l].sum() for l in range(N)])
        assert s[0] < 1e-20 * s.sum(), 'the mean vorticity must be zero'
        self.c1 = [c[0, 1].real, c[1, 0]]                    # l = 1: the angular momentum
        self.l = np.arange(2, N)
        self.lam = self.l * (self.l + 1.0)
        self.k = self.l + 0.5
        self.A, self.B = s[2:].sum(), (s[2:] / self.lam).sum()
        self.s0 = s
        ratio = lambda g: (self.k / (self.lam + g)).sum() / (self.k * self.lam / (self.lam + g)).sum() - self.B / self.A
        lo, hi = -6 + 1e-12, 1e9                              # ratio falls as g rises
        assert ratio(lo) > 0 > ratio(hi), 'energy/enstrophy outside the range of this parametrization'
        x, y = math.log(lo + 6), math.log(hi + 6)
        for _ in range(200):
            m = (x + y) / 2
            x, y = (m, y) if ratio(math.exp(m) - 6) > 0 else (x, m)
        g = math.exp(x) - 6
        t = 1 + g / self.lam
        self.r = (self.k / t).sum() / self.A * t
        self.tried = self.kept = 0

    def coefficients(self, W):
        """W (n, N, N) -> c (n, m, l-m)"""
        D = np.zeros(W.shape, complex)
        D[:, self.z._m, self.z._i] = W[:, self.z._i, self.z._j]
        return np.einsum('mji,nmj->nmi', self.z.V, D)

    def matrix(self, c):
        return self.z.from_diagonals(np.einsum('mij,mj->mi', self.z.V, c))

    def shells(self, rng, n):
        """n independent draws of (s_2, ..., s_(N-1))"""
        k, r, lam = self.k, self.r, self.lam
        logf = lambda i, s: (k[i] - 1) * np.log(s) - r[i] * s
        top = lam[0] * self.B                                 # s_2 cannot exceed this
        bound = logf(0, min(top, (k[0] - 1) / r[0])) + logf(-1, (k[-1] - 1) / r[-1])
        out, have = [], 0
        while have < n:
            m = 4 * n + 1000
            s = np.zeros((m, len(k)))
            s[:, 1:-1] = rng.gamma(k[1:-1], 1 / r[1:-1], (m, len(k) - 2))
            a, b = self.A - s.sum(1), self.B - (s / lam).sum(1)
            s[:, 0] = (b - a / lam[-1]) / (1 / lam[0] - 1 / lam[-1])
            s[:, -1] = a - s[:, 0]
            ok = (s[:, 0] > 0) & (s[:, -1] > 0)
            s = s[ok]
            keep = np.log(rng.random(len(s))) < logf(0, s[:, 0]) + logf(-1, s[:, -1]) - bound
            self.tried += m
            self.kept += int(keep.sum())
            out.append(s[keep]); have += int(keep.sum())
        return np.concatenate(out)[:n]

    def draw(self, rng, n):
        """n independent fields as coefficients c (n, m, l-m)"""
        s = self.shells(rng, n)
        c = np.zeros((n, self.N, self.N), complex)
        c[:, 0, 1], c[:, 1, 0] = self.c1
        for i, l in enumerate(self.l):
            x = rng.normal(size=(n, 2 * l + 1))
            x *= np.sqrt(s[:, i] / (x * x).sum(1))[:, None]
            c[:, 0, l] = x[:, 0]
            m = np.arange(1, l + 1)
            c[:, m, l - m] = (x[:, 1:l + 1] + 1j * x[:, l + 1:]) / math.sqrt(2)
        return c


class FastKurtosis:
    """Zeitlin.fixed_kurtosis (same smoothing, same 48 x 96 grid) for many fields at once."""
    def __init__(self, model, scale, nlat=48, nlon=96):
        N, self.nlon = model.N, nlon
        xg, wg = np.polynomial.legendre.leggauss(nlat)
        th = np.arccos(xg)
        self.w = wg / 2 / nlon
        lg = np.vectorize(math.lgamma)
        i = np.arange(N)
        amp = np.exp((math.lgamma(N) - lg(i + 1.0) - lg(N - i + 0.0)) / 2 + (N - 1 - i) * np.log(np.cos(th / 2))[:, None] + i * np.log(np.sin(th / 2))[:, None])
        l = np.arange(N)
        b = 0.5 * (math.lgamma(N) + math.lgamma(N + 1) - lg(N - l + 0.0) - lg(N + l + 1.0))
        f = np.exp(-l * (l + 1) / scale - b)
        self.M = min(N, nlon // 2)
        self.K = np.zeros((self.M, nlat, N))
        for m in range(self.M):
            n = N - m
            self.K[m, :, :n] = (amp[:, :n] * amp[:, m:]) @ model.V[m, :n, :n] * f[m:]

    def __call__(self, c):
        a = np.einsum('mtj,nmj->ntm', self.K, c[:, :self.M])
        q = np.fft.irfft(a, self.nlon, axis=2) * self.nlon
        q2 = q * q
        return np.einsum('t,ntf->n', self.w, q2 * q2) / np.einsum('t,ntf->n', self.w, q2) ** 2
