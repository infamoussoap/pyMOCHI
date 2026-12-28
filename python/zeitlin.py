"""Zeitlin's matrix model of 2D ideal flow on the sphere.

Vorticity is an N x N Hermitian matrix W.  Conventions used everywhere:
    x_i  = hbar X_i,  hbar = 2/sqrt(N^2-1),  X_i the spin-(N-1)/2 generators
    P    = (-Laplacian)^{-1} W            (stream matrix, up to sign)
    H(W) = tr(W P) / 2N                   (energy)
    L_i  = tr(x_i W) / N                  (angular momentum)
Orbit moves are W -> e^{iA} W e^{-iA} with A Hermitian, which keeps every
eigenvalue of W, i.e. every Casimir.
"""
import math
import numpy as np


class Zeitlin:
    def __init__(self, N):
        self.N = N
        j = (N - 1) / 2
        mz = j - np.arange(N)
        cc = j * (j + 1)
        r = np.sqrt(cc - mz[1:] * (mz[1:] + 1))
        Xp = np.diag(r, 1).astype(complex)
        self.X = [(Xp + Xp.conj().T) / 2, (Xp - Xp.conj().T) / 2j, np.diag(mz).astype(complex)]
        self.hbar = 2 / math.sqrt(N * N - 1)
        self.x = [self.hbar * a for a in self.X]
        # -Laplacian acts on each diagonal m as a real tridiagonal matrix with eigenvalues l(l+1), l >= m
        self.V = np.zeros((N, N, N))          # V[m, :, l-m] = eigenvector for degree l on diagonal m
        self.ell = np.full((N, N), -1)        # ell[m, l-m] = l
        c = lambda q: np.sqrt(np.maximum(cc - q * (q - 1), 0))
        for m in range(N):
            n = N - m
            a, b = mz[:n], mz[m:]
            T = np.diag(2 * cc - 2 * a * b)
            if n > 1:
                off = -c(a[:-1]) * c(b[:-1])
                T = T + np.diag(off, 1) + np.diag(off, -1)
            w, v = np.linalg.eigh(T)
            l = np.arange(m, N)
            assert np.allclose(w, l * (l + 1), atol=1e-7 * N * N)
            self.V[m, :n, :n] = v * np.sign(v[0])   # positive at the north pole: the same field for every N
            self.ell[m, :n] = l
        lam = self.ell * (self.ell + 1.0)
        self.inv = np.where(self.ell > 0, 1 / np.where(self.ell > 0, lam, 1), 0)
        self.G = np.einsum('mik,mk,mjk->mij', self.V, self.inv, self.V)
        M, I = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
        ok = I + M < N
        self._m, self._i = M[ok], I[ok]
        self._j = self._i + self._m

    # -- linear maps ------------------------------------------------------
    def diagonals(self, W):
        D = np.zeros((self.N, self.N), complex)
        D[self._m, self._i] = W[self._i, self._j]
        return D

    def from_diagonals(self, D):
        R = np.zeros((self.N, self.N), complex)
        R[self._i, self._j] = D[self._m, self._i]
        U = np.triu(R, 1)
        return U + U.conj().T + np.diag(R.diagonal().real)

    def stream(self, W):
        return self.from_diagonals(np.einsum('mij,mj->mi', self.G, self.diagonals(W)))

    # -- conserved quantities ---------------------------------------------
    def energy(self, W, P=None):
        P = self.stream(W) if P is None else P
        return np.vdot(W, P).real / (2 * self.N)

    def momentum(self, W):
        return np.array([np.vdot(a, W).real / self.N for a in self.x])

    # -- observables --------------------------------------------------------
    def energy_spectrum(self, W):
        """Energy in each spherical-harmonic degree l = 0..N-1."""
        c = np.einsum('mji,mj->mi', self.V, self.diagonals(W))
        w = np.abs(c) ** 2
        w[1:] *= 2
        e = np.zeros(self.N)
        g = self.ell > 0
        np.add.at(e, self.ell[g], w[g] * self.inv[g])
        return e / (2 * self.N)

    def coherent_grid(self, nlat=24, nlon=48):
        """Coherent states on a Gauss grid: (vectors, quadrature weights summing to 1)."""
        N = self.N
        xg, wg = np.polynomial.legendre.leggauss(nlat)
        th, ph = np.arccos(xg), np.arange(nlon) * 2 * np.pi / nlon
        k = np.arange(N)
        lb = np.array([math.lgamma(N) - math.lgamma(q + 1) - math.lgamma(N - q) for q in k]) / 2
        T, F = np.meshgrid(th, ph, indexing='ij')
        C = np.exp(lb + (N - 1 - k) * np.log(np.cos(T / 2))[..., None] + k * np.log(np.sin(T / 2))[..., None])
        C = (C * np.exp(1j * k * F[..., None])).reshape(-1, N)
        return C, np.repeat(wg / 2 / nlon, nlon)

    def observables(self, W):
        """[share of energy in l=2, kurtosis, max/rms] ; the last two of the coherent-state-smoothed vorticity."""
        if not hasattr(self, '_grid'):
            self._grid = self.coherent_grid()
        C, w = self._grid
        q = np.einsum('gi,gi->g', C.conj(), C @ W.T).real
        v = (w * q * q).sum()
        e = self.energy_spectrum(W)
        return np.array([e[2] / e.sum(), (w * q ** 4).sum() / v ** 2, np.abs(q).max() / math.sqrt(v)])

    def fixed_kurtosis(self, W, scale):
        """Kurtosis of the vorticity with degree l damped by exp(-l(l+1)/scale), a smoothing that does not depend on N."""
        N = self.N
        l = np.arange(N)
        lg = np.vectorize(math.lgamma)
        b = 0.5 * (math.lgamma(N) + math.lgamma(N + 1) - lg(N - l) - lg(N + l + 1))   # damping by coherent states
        f = np.exp(-l * (l + 1) / scale - b)
        c = np.einsum('mji,mj->mi', self.V, self.diagonals(W)) * np.where(self.ell >= 0, f[self.ell], 0)
        F = self.from_diagonals(np.einsum('mij,mj->mi', self.V, c))
        if not hasattr(self, '_grid48'):
            self._grid48 = self.coherent_grid(48, 96)
        C, w = self._grid48
        q = np.einsum('gi,gi->g', C.conj(), C @ F.T).real
        return (w * q ** 4).sum() / (w * q * q).sum() ** 2

    # -- initial data ---------------------------------------------------------
    def field(self, coeff):
        """Matrix of the field with coefficients {(l, m): complex}, m >= 0, scaled to unit rms vorticity."""
        c = np.zeros((self.N, self.N), complex)
        for (l, m), v in coeff.items():
            c[m, l - m] = v
        W = self.from_diagonals(np.einsum('mij,mj->mi', self.V, c))
        return W / math.sqrt(np.vdot(W, W).real / self.N)

    def random_field(self, rng, l1, l2):
        """Gaussian field with degrees l1..l2; the same seed gives the same physical field at every N."""
        coeff = {}
        for l in range(l1, l2 + 1):
            for m in range(l + 1):
                x, y = rng.normal(size=2)
                coeff[l, m] = x * math.sqrt(2) if m == 0 else x + 1j * y
        return self.field(coeff)

    # -- dynamics (isospectral midpoint of Modin and Viviani) -----------------
    def flow_step(self, W, h, tol=1e-13, itmax=100):
        a = h / (2 * self.hbar)
        X = W
        for _ in range(itmax):
            P = self.stream(X)
            PX = P @ X
            new = W - 1j * a * (PX - PX.conj().T) - a * a * (PX @ P)
            d = np.abs(new - X).max()
            X = new
            if d < tol:
                break
        P = self.stream(X)
        I = np.eye(self.N)
        W1 = (I - 1j * a * P) @ X @ (I + 1j * a * P)
        return (W1 + W1.conj().T) / 2
