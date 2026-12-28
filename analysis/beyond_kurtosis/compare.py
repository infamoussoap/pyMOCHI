"""Vortex strengths, energy by degree and the whole pattern: sampled chains against the most likely flows of both theories.  See results/beyond_kurtosis/CRITERIA.txt.
   python3 compare.py N field out.npz     (N = 32, 48, 64 need the small_chains_N*.tgz files unpacked into small_chains/)
Use results/step6 and results/step7 for N = 96 and 128."""
import sys, os, glob, json, math, tempfile, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', '..', 'python'))
H = os.path.join(H, '..', '..', 'results', 'beyond_kurtosis')
import step6_theory as T
from scipy.spatial.transform import Rotation as Ro
N, s, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
L = 16; Yf, deg = T.fine(L); K = len(deg); W = T.FW; lam = deg * (deg + 1.); sm = np.exp(-lam / 64); X = T.FX
harm = lambda P, l: T.harmonics(np.clip(P[:, 2], -1, 1), np.arctan2(P[:, 1], P[:, 0]), l)[0]
# ---- rotations acting on coefficients: (D c) are the coefficients of x -> f(R^T x)
def gen():
    J = []
    for ax in np.eye(3):
        f = [harm(X @ Ro.from_rotvec(e * ax).as_matrix(), L) for e in (1e-3, -1e-3, 2e-3, -2e-3)]
        J.append(Yf.T @ (W[:, None] * (8 * (f[0] - f[1]) - (f[2] - f[3])) / 12e-3))       # fourth order
    J = np.array(J); J[:, deg[:, None] != deg[None]] = 0; return (J - J.transpose(0, 2, 1)) / 2
J = gen(); La = 8; ka = deg <= La; par = (-1.) ** deg
def grid(n):
    r = Ro.random(n, random_state=1).as_matrix(); x, w = np.polynomial.legendre.leggauss(La + 1); p = np.arange(2 * La + 2) * np.pi / (La + 1)
    c, q = [a.ravel() for a in np.meshgrid(x, p, indexing='ij')]; P = np.stack([np.sqrt(1 - c * c) * np.cos(q), np.sqrt(1 - c * c) * np.sin(q), c], -1); w = np.repeat(w / 2 / len(p), len(p))
    Y0 = harm(P, La); return np.array([Y0.T @ (w[:, None] * harm(P @ a, La)) for a in r])
f = os.path.join(tempfile.gettempdir(), 'beyond_kurtosis_rotations.npy')      # 6,000 random rotations, 150 MB; made once, may be deleted
if os.path.exists(f): D = np.load(f)
else: D = grid(6000).astype(np.float32); np.save(f[:-4] + '%d.npy' % os.getpid(), D); os.replace(f[:-4] + '%d.npy' % os.getpid(), f)
def turn(c, th):                                                       # exp(th.J) on each row of c
    t, o = c.copy(), c.copy()
    for k in range(1, 40):
        t = sum(th[:, a:a + 1] * (t @ J[a].T) for a in range(3)) / k; o += t
        if abs(t).max() < 1e-12: break
    return o
def align(C, ref, top=4):
    """every row of C (already smoothed) turned or mirrored to overlap ref best"""
    best, val = C.copy(), np.full(len(C), -np.inf)
    for mir in (1, 0):
        c0 = C * par if mir else C; sc = np.einsum('rij,i->rj', D, ref[ka], optimize=True) @ c0[:, ka].T                      # rotations x states
        for g in np.argsort(-sc, 0)[:top]:
            c = c0.copy(); c[:, ka] = np.einsum('nij,nj->ni', D[g], c0[:, ka]);                                            # degrees > 8 follow exactly:
            hi = ~ka
            if hi.any(): c[:, hi] = np.array([full(q) @ v for q, v in zip(g, c0[:, hi])])
            for _ in range(12):                                                                                           # Newton with a safe step
                a = np.stack([c @ J[i].T for i in range(3)], 1); G = a @ ref; H = np.array([[(a[:, j] @ J[i].T) @ ref for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
                e, v = np.linalg.eigh((H + H.transpose(0, 2, 1)) / 2); st = np.einsum('nij,nj,nkj,nk->ni', v, 1 / np.maximum(abs(e), 1e-3 * abs(e).max(1, keepdims=True)), v, G)
                q = np.linalg.norm(st, axis=1, keepdims=True); st *= np.minimum(1, .15 / np.maximum(q, 1e-300)); n = turn(c, st); ok = n @ ref > c @ ref - 1e-14; c[ok] = n[ok]
                if q.max() < 1e-7: break
            v1 = c @ ref; u = v1 > val; best[u] = c[u]; val[u] = v1[u]
    return best
_full, _rot = {}, Ro.random(6000, random_state=1).as_matrix()
def full(q):
    q = int(q)
    if q not in _full: _full[q] = Yf[:, ~ka].T @ (W[:, None] * harm(X @ _rot[q], L)[:, ~ka])
    return _full[q]
# ---- data
def states():
    if N in (96, 128):
        F = sorted(glob.glob(os.path.join(H, '..', 'step%d' % (6 + (N == 128)), 'B_N%d_seed%d_*.npz' % (N, s)))); skip = 500 if (N, s) != (128, 15) else 5000
    else: F = sorted(glob.glob(os.path.join(H, 'small_chains', 'B_N%d_seed%d_*.npz' % (N, s)))); skip = 500
    return [(np.load(f)['coef'].astype(float)[skip // 10:], 'prolate' in f, np.load(f)['kurt_fixed64'][skip:].mean()) for f in F]
def theory(kind):
    d, = [q for q in json.load(open(os.path.join(H, 'theory_flows.json')))['flows'] if (q['N'], q['field'], q['theory']) == (N, s, kind)]
    return np.array(d['w'])[:K], d['kurtosis_deg20']
kurt = lambda f: (f ** 4 @ W) / (f ** 2 @ W) ** 2
ext = lambda c: (lambda f: (f.max(-1), f.min(-1)))(c @ Yf.T)             # 48 x 96 grid, smoothed fields: spacing 0.03 rad
share = lambda c, E: np.array([(c[..., deg == l] ** 2).sum(-1) / (l * (l + 1)) / 2 / E for l in range(2, L + 1)]).T
if __name__ == '__main__':
    S = states(); every = [max(1, len(c) // (240 // len(S))) for c, _, _ in S]
    th = {k: theory(k) for k in ('matrix', 'mrs')}; E = (th['mrs'][0] ** 2 / lam).sum() / 2                       # both have the field's energy
    A = np.concatenate([c for c, _, _ in S]); mx, mn = zip(*[ext(c * sm) for c, _, _ in S]); r = dict(kurt=np.mean([k for _, _, k in S]), E=E)
    r['max_s'] = np.mean([m.mean() for m in mx]); r['min_s'] = np.mean([m.mean() for m in mn]); r['max_c'] = [m.mean() for m in mx]; r['min_c'] = [m.mean() for m in mn]
    sh = np.array([share(c, E).mean(0) for c, _, _ in S]); r['share_s'] = sh.mean(0); r['share_c'] = sh; g = np.array([p for _, p, _ in S])
    C = np.concatenate([c[::e] for (c, _, _), e in zip(S, every)]) * sm; grp = np.concatenate([np.full(len(c[::e]), p) for (c, p, _), e in zip(S, every)])
    G = np.einsum('rij,nj->rni', D[::4], C[::12][:, ka], optimize=True); m = np.einsum('rni,ki->nk', G[:1], C[:, ka]); m = np.max([np.einsum('ni,ki->nk', q, C[:, ka]) for q in G[::3]], 0)
    ref = C[::12][np.argmax(m.sum(1))]                                                                              # the state most like the others
    for it in range(12):
        B = align(C, ref, 2 if it < 11 else 4); new = B.mean(0); d = np.linalg.norm(new - ref) / np.linalg.norm(new); ref = new
        if d < 2e-4: break
    B = align(C, ref); ref = B.mean(0); r.update(mean=ref, conv=d, iters=it, spread=np.sqrt(((B - ref) ** 2).sum(1).mean()) / np.linalg.norm(ref), corr=(B @ ref) / np.linalg.norm(B, axis=1) / np.linalg.norm(ref))
    a, b = B[grp].mean(0), B[~grp].mean(0); r['floor'] = np.linalg.norm(align(a[None], b)[0] - b) / np.linalg.norm(ref) / 2      # half the difference of the two starts' averages
    r['max_m'], r['min_m'] = ext(ref); r['kurt_m'] = kurt(ref @ Yf.T); r['nstates'] = len(C)
    for k, (w, kk) in th.items():
        t = align((w * sm)[None], ref, 30)[0]; r['w_' + k] = t; r['kurt_' + k] = kurt(t @ Yf.T); r['kurt0_' + k] = kk; r['max_' + k], r['min_' + k] = ext(t); r['share_' + k] = share(w, E)
        r['pat_' + k] = np.linalg.norm(t - ref) / np.linalg.norm(ref)
    np.savez(out, **r); print(N, s, 'n %d iters %d conv %.1e kurt %.3f (th %.3f %.3f)' % (len(C), it, d, r['kurt'], r['kurt_matrix'], r['kurt_mrs']), flush=True)
