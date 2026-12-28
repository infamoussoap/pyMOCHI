"""Constrained Monte Carlo on an isospectral orbit.

Target: Haar measure on U(N), W = U Lambda U^dagger, conditioned on
    c(W) = (H(W) - E, L_1(W) - l_1, L_2(W) - l_2, L_3(W) - l_3) = 0,
i.e. the microcanonical measure  delta(c) dHaar = dSurface / sqrt(det G),
    G_ab = <g_a, g_b>,  g_a = i[W, M_a] = gradient of c_a along W -> e^{iA} W e^{-iA}.

Move: Gaussian momentum p tangent to the constraint surface, then RATTLE steps
    q   = p - sum_a lambda_a g_a(W)            lambda solves c(W') = 0
    W'  = Q W Q^dagger,   Q = Cayley(eps q) = (1 - i eps q/2)^{-1} (1 + i eps q/2)
    p'  = tangent projection of q at W'
Cayley(eps q) = exp(i grad F(q)) for a unitarily invariant F, so each step is an exact
symplectic map, as with the exponential; no force is needed.  The Metropolis test
carries the kinetic energy and the Gram factor (1/2) log det G.  Every step is run
backward and must return to its start (Zappa, Holmes-Cerfon and Goodman's check).
"""
import numpy as np


class ConstrainedSampler:
    def __init__(self, model, E, L=(0., 0., 0.), use_L=True, gram=True, tol=1e-13, itmax=60, rev_tol=1e-8, check_reverse=True):
        self.z, self.E, self.L0 = model, E, np.asarray(L, float)
        self.use_L, self.gram, self.tol, self.itmax = use_L, gram, tol, itmax
        self.rev_tol, self.check_reverse = rev_tol, check_reverse
        self.I = np.eye(model.N)
        self.stats = dict(traj=0, accept=0, fail_solve=0, fail_reverse=0, steps=0, newton=0)

    def constraint(self, W, P):
        c = [self.z.energy(W, P) - self.E]
        if self.use_L:
            c += list(self.z.momentum(W) - self.L0)
        return np.array(c)

    def gradients(self, W, P):
        Ms = [P] + (self.z.x if self.use_L else [])
        g = []
        for M in Ms:
            A = W @ M
            g.append(1j * (A - A.conj().T) / self.z.N)
        g = np.array(g)
        f = g.reshape(len(g), -1)
        return g, (f.conj() @ f.T).real

    @staticmethod
    def dots(g, p):
        return (g.reshape(len(g), -1).conj() @ p.ravel()).real

    def tangent(self, p, g, G):
        return p - np.tensordot(np.linalg.solve(G, self.dots(g, p)), g, 1)

    def rotate(self, W, q, eps):
        S = 0.5j * eps * q
        Q = np.linalg.solve(self.I - S, self.I + S)
        W1 = Q @ W @ Q.conj().T
        return (W1 + W1.conj().T) / 2

    def step(self, s, p, eps):
        """One RATTLE step from state s = (W, g, G); returns (state, momentum) or None."""
        W, g, G = s
        lam = np.zeros(len(g))
        Binv = np.linalg.inv(-eps * G)          # inverse Jacobian d c / d lambda, refined by Broyden updates
        r_old = dl = None
        for it in range(self.itmax):
            q = p - np.tensordot(lam, g, 1)
            W1 = self.rotate(W, q, eps)
            P1 = self.z.stream(W1)
            r = self.constraint(W1, P1)
            self.stats['newton'] += 1
            if not np.isfinite(r).all():
                return None
            if np.abs(r).max() < self.tol:
                g1, G1 = self.gradients(W1, P1)
                return (W1, g1, G1), self.tangent(q, g1, G1)
            if r_old is not None:
                y = Binv @ (r - r_old)
                Binv = Binv + np.outer(dl - y, dl @ Binv) / (dl @ y)
            dl = -Binv @ r
            lam = lam + dl
            r_old = r
        return None

    def prepare(self, W):
        P = self.z.stream(W)
        return (W,) + self.gradients(W, P)

    def settle(self, W):
        """Move W along its orbit onto the constraint surface (removes round-off or a small offset)."""
        for _ in range(50):
            P = self.z.stream(W)
            r = self.constraint(W, P)
            if np.abs(r).max() < self.tol:
                return W
            g, G = self.gradients(W, P)
            W = self.rotate(W, np.tensordot(-np.linalg.solve(G, r), g, 1), 1.0)
        raise RuntimeError('could not reach the constraint surface')

    def trajectory(self, s, rng, eps, nsteps):
        st = self.stats
        st['traj'] += 1
        N = self.z.N
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        p = self.tangent((B + B.conj().T) / 2, s[1], s[2])
        pot = (lambda G: 0.5 * np.linalg.slogdet(G)[1]) if self.gram else (lambda G: 0.0)
        h0 = 0.5 * np.vdot(p, p).real + pot(s[2])
        t = s
        for _ in range(nsteps):
            st['steps'] += 1
            out = self.step(t, p, eps)
            if out is None:
                st['fail_solve'] += 1
                return s
            if self.check_reverse:
                back = self.step(out[0], -out[1], eps)
                if back is None or np.abs(back[0][0] - t[0]).max() > self.rev_tol:
                    st['fail_reverse'] += 1
                    return s
            t, p = out
        if np.log(rng.random()) < h0 - 0.5 * np.vdot(p, p).real - pot(t[2]):
            st['accept'] += 1
            return t
        return s
