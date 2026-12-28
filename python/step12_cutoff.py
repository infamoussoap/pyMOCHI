"""Step 12: do the predicted flows depend on the harmonic cutoff?  Rules, written first: results/step12/CRITERIA.txt.
  python3 python/step12_cutoff.py run --workers 8 --big 2      every case at degree 20, then 28, then 32, each started from the peak before; finished ones are skipped
  python3 python/step12_cutoff.py report                        the convergence tables
  (one CASE L is used by run: a fresh process for each search, because the cutoff is fixed when step6_theory is loaded)"""
import argparse, json, math, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.join(ROOT, 'python'))
P = argparse.ArgumentParser(); P.add_argument('what', choices=['run', 'report', 'one']); P.add_argument('case', nargs='?'); P.add_argument('L', nargs='?', type=int)
P.add_argument('--workers', type=int, default=8); P.add_argument('--big', type=int, default=2, help='searches at N = 256 at once (about 2 GB each)'); P.add_argument('--out', default=os.path.join(ROOT, 'results', 'step12'))
P.add_argument('--cases', help='comma separated, for a test'); P.add_argument('--degrees', default='20,28,32')
A = P.parse_args(); DEGREES = [int(l) for l in A.degrees.split(',')]
FIVE = 1, 7, 11, 13, 16
STATES = [(15, N, s) for N in (96, 104, 112) for s in ('low', 'high')] + [(2, 128, 'low'), (2, 128, 'high'), (2, 256, 'low'), (2, 256, 'high')] + [(f, 128, 'low') for f in FIVE]
CASES = ['matrix_%d_%d_%s' % x for x in STATES] + ['mrs_%d_%d_low' % x for x in dict.fromkeys(x[:2] for x in STATES)]
MADE = ['%s_%d_%d_m%d' % (t, *x, k) for x in dict.fromkeys(x[:2] for x in STATES) for t in ('matrix', 'mrs') for k in (1, 2) if not (t == 'matrix' and x[1] == 256)]
KURT20 = {(15, 96, 'low'): 7.427, (15, 96, 'high'): 8.005, (15, 104, 'low'): 7.487, (15, 104, 'high'): 7.996, (15, 112, 'low'): 7.538, (15, 112, 'high'): 7.959, (2, 128, 'low'): 5.745, (2, 128, 'high'): 6.312,
          (2, 256, 'low'): 5.776, (2, 256, 'high'): 6.113, (1, 128, 'low'): 7.596, (7, 128, 'low'): 9.009, (11, 128, 'low'): 10.537, (13, 128, 'low'): 11.096, (16, 128, 'low'): 4.835}
path = lambda c, L: os.path.join(A.out, 'peaks', '%s_L%d.json' % (c, L))
load = lambda c, L: json.load(open(path(c, L)))


def start(kind, f, N, s):
    """first guess at degree 20: a made-up pattern, or the saved peak (starts.json: degrees 1 to 8, times 10,000)"""
    import numpy as np
    import step6_theory as T
    if s[0] == 'm': return T.pattern(int(s[1:]), 1.)
    if kind == 'mrs': return T.pattern(3, 1.)
    v = np.array(json.load(open(os.path.join(A.out, 'starts.json')))['%d_%d_%s' % (f, N, s)], float); w = np.zeros(len(T.DEG)); w[:len(v)] = v
    return w


def lean(T):
    """step6_theory.Matrix with the same formulas and results but far less memory: the harmonics' matrices are kept as single diagonals, products in packed form"""
    import numpy as np
    class Lean(T.Matrix):
        def __init__(self, z, lam):
            import flint
            self.f, self.N, self.s, self.bits, self.D, N = flint, z.N, np.sort(lam), 1000, [], z.N
            for l, m in T.LM:
                c = np.zeros((N, N), complex); c[abs(m), l - abs(m)] = 1 if m >= 0 else -1j
                M = z.from_diagonals(np.einsum('mij,mj->mi', z.V, c)); M = M * math.sqrt(N / np.vdot(M, M).real); d = np.diagonal(M, abs(m)).copy(); self.D.append((abs(m), d))
                assert abs(np.vdot(d, d).real * (1 if m == 0 else 2) - N) < 1e-9 * N          # nothing off that diagonal pair

        def __call__(self, h, hess=True):
            fl, N, K = self.f, self.N, len(h); A = np.zeros((N, N), complex)
            for x, (m, d) in zip(h, self.D):
                i = np.arange(N - m); A[i, i + m] += x * d
                if m: A[i + m, i] += x * d.conj()
            a, V = np.linalg.eigh((A + A.conj().T) / 2)
            if np.diff(a).min() < 1e-13: a = a + 1e-12 * np.arange(N)
            b0 = self.bits
            while True:
                fl.ctx.prec = self.bits
                try: r = self._derivatives(a, hess)
                except (ZeroDivisionError, ValueError): r = None
                if r is not None: break
                self.bits = int(self.bits * 1.25)
                if self.bits > 12000: self.bits = b0; raise T.TooFar
            if self.bits == b0: self.bits = max(1000, int(.98 * b0))
            G, g, H2 = r; iu = np.triu_indices(N, 1); n = len(iu[0]); dg = np.empty((K, N)); R = np.empty((K, 2 * n)) if hess else None; Vh = V.conj().T
            for k, (m, d) in enumerate(self.D):
                B = np.zeros((N, N), complex); B[:N - m] = d[:, None] * V[m:]
                if m: B[m:] += d.conj()[:, None] * V[:N - m]
                if hess: X = Vh @ B; dg[k] = np.diagonal(X).real; x = X[iu]; R[k, :n] = x.real; R[k, n:] = x.imag
                else: dg[k] = (V.conj() * B).sum(0).real
            w = dg @ g / N
            if not hess: return G, w, None
            df = a[:, None] - a[None]; np.fill_diagonal(df, 1); Q = (g[:, None] - g[None]) / df; near = abs(df) < 1e-6; hd = np.diag(H2)
            Q[near] = (N * ((hd[:, None] + hd[None]) / 2 - H2))[near]; q = np.tile(Q[iu], 2); C = dg @ H2 @ dg.T
            for k in range(0, K, 64): C[k:k + 64] += 2 * (R[k:k + 64] * q) @ R.T / N
            return G, w, (C + C.T) / 2
    return Lean


def one(c, L):
    os.environ['LMAX'] = str(L)
    import numpy as np
    import step9_climbs as C
    T = C.T; kind, f, N, s = c.split('_'); f, N = int(f), int(N); t = time.time(); assert T.LMAX == L
    if kind == 'mrs' and os.environ.get('GRID'):                # finer points on the sphere, a check of the MRS integrals
        n = int(os.environ['GRID']); x, g = np.polynomial.legendre.leggauss(n); ct, ph = [a.ravel() for a in np.meshgrid(x, np.arange(2 * n) * np.pi / n, indexing='ij')]
        T.WT = np.repeat(g / 4 / n, 2 * n); T.Y = T.harmonics(ct, ph, L)[0]
    z, lam, E = C.problem('B', N, f); T.MODELS['matrix'] = lean(T); m = T.MODELS[kind](z, lam); m.bits = int(max(23.5 * N, 26.5 * N - 200)); before = [l for l in DEGREES if l < L]
    if s[0] != 'm' and before:
        v = np.array(load(c, before[-1])['w']); w = np.zeros(len(T.DEG)); w[:len(v)] = v
    else: w = start(kind, f, N, s)
    r = C.search(m, w * math.sqrt(E / T.energy(w)), E, N, 1 if s[0] != 'm' and kind == 'matrix' else 2 if kind == 'matrix' else 4)
    if not r or r[-1]['rising']: raise RuntimeError('no peak')
    d = dict(r[-1], seconds=time.time() - t, met=len(r)); d['odds'] = d['S'] + d['fluct']
    with open(path(c, L) + '.part', 'w') as h: json.dump(d, h)
    os.replace(path(c, L) + '.part', path(c, L))
    print('kurt %.4f  S %.3f  odds %.3f  share2 %.4f share3 %.4f%s | %.0f s' % (d['kurt_mean'], d['S'], d['odds'], d['share2'], d['share3'], '' if len(r) == 1 else '  (by way of %d saddles)' % (len(r) - 1), d['seconds']))


def run():
    os.makedirs(os.path.join(A.out, 'peaks'), exist_ok=True); want = A.cases.split(',') if A.cases else None; bad = []
    T1 = [(c, DEGREES) for c in sorted(CASES, key=lambda c: -int(c.split('_')[2]))] + [(c, DEGREES[-1:]) for c in MADE] + [(c, ['grid']) for c in CASES if c[:3] == 'mrs']
    gate = threading.Semaphore(A.big)
    def call(c, L, **env):
        q = subprocess.run([sys.executable, os.path.abspath(__file__), 'one', c, str(L), '--out', A.out, '--degrees', A.degrees], capture_output=True, text=True, env=dict(os.environ, **env))
        print('%s%s L=%d%s | %s | %s' % ('FAILED ' if q.returncode else '', c, L, ' fine grid' if env else '', (q.stderr if q.returncode else q.stdout).strip().splitlines()[-1], time.strftime('%H:%M:%S')), flush=True); return q.returncode
    def chain(x):
        c, Ls = x; big = c.startswith('matrix') and '_256_' in c
        for L in Ls:
            if L == 'grid':
                o = os.path.join(A.out, 'grid96'); os.makedirs(os.path.join(o, 'peaks'), exist_ok=True); L = DEGREES[-1]
                if os.path.exists(os.path.join(o, 'peaks', '%s_L%d.json' % (c, L))): return
                q = subprocess.run([sys.executable, os.path.abspath(__file__), 'one', c, str(L), '--out', o, '--degrees', str(L)], capture_output=True, text=True, env=dict(os.environ, GRID='96'))
                print('%s%s L=%d fine grid | %s' % ('FAILED ' if q.returncode else '', c, L, (q.stderr if q.returncode else q.stdout).strip().splitlines()[-1]), flush=True); return
            if os.path.exists(path(c, L)): continue
            if big:
                with gate: e = call(c, L)
            else: e = call(c, L)
            if e: bad.append(c); return
    small = [x for x in T1 if not (x[0].startswith('matrix') and '_256_' in x[0]) and (not want or x[0] in want)]; large = [x for x in T1 if x[0].startswith('matrix') and '_256_' in x[0] and (not want or x[0] in want)]
    k = min(A.big, len(large)); a, b = ThreadPoolExecutor(max(1, k)), ThreadPoolExecutor(max(1, A.workers - k)); F = [a.submit(chain, x) for x in large] + [b.submit(chain, x) for x in small]
    for f in F: f.result()
    print('CUTOFF RUN DONE, failed: %s' % (' '.join(bad) or 'none'), flush=True)


def report():
    L0, L1 = DEGREES[-2:]; os.environ['LMAX'] = str(L1)
    import numpy as np
    import step6_theory as T
    def pad(w): v = np.zeros(len(T.DEG)); v[:len(w)] = w; return v
    def rms(u, v):
        """relative rms difference of two flows, the rotation between them (small, since one was started from the other) taken out"""
        t = T.turns(v); a = np.linalg.lstsq(t.T, u - v, rcond=None)[0]; r = u - v - t.T @ a; return np.linalg.norm(r) / np.linalg.norm(v), np.linalg.norm(a), np.linalg.norm(r[use]) / np.linalg.norm(v[use])
    use = T.DEG <= 16
    print('targets between degree %d and %d: kurtosis 0.01, flow 1%%, N^2 dS 0.1, log odds 0.2' % (L0, L1)); R, miss, worst = {}, [], {'matrix': [0, 0, 0], 'mrs': [0, 0, 0]}
    for c in CASES:
        d = {L: load(c, L) for L in DEGREES if os.path.exists(path(c, L))}
        if len(d) < len(DEGREES): miss.append(c); continue
        R[c] = d; kind, f, N, s = c.split('_'); k = [d[L]['kurt_mean'] for L in DEGREES]; q = [rms(pad(d[a]['w']), pad(d[b]['w'])) for a, b in zip(DEGREES, DEGREES[1:])]
        ok = abs(k[-1] - k[-2]) < .01 and q[-1][0] < .01; worst[kind] = [max(a, b) for a, b in zip(worst[kind], (abs(k[-1] - k[-2]), q[-1][0], q[-1][2]))]
        old = KURT20.get((int(f), int(N), s)) if kind == 'matrix' else None
        print('%-18s kurt %s | flow change %s, degrees 1 to 16 only %s | vortices %s | %s%s%s' % (c, ' '.join('%.4f' % v for v in k), ' '.join('%.3f%%' % (100 * v[0]) for v in q), ' '.join('%.3f%%' % (100 * v[2]) for v in q), ' -> '.join('%.3f %.3f' % (d[L]['pos1'], d[L]['neg1']) for L in (DEGREES[0], L1)),
              'CONVERGED' if ok else 'NOT CONVERGED', '' if old is None or DEGREES[0] != 20 or abs(old - k[0]) < .002 else '  START NOT REPRODUCED (%.3f)' % old, '  turned by %.2f' % q[-1][1] if q[-1][1] > .1 else ''))
    print()
    for f, N in ((15, 96), (15, 104), (15, 112), (2, 128), (2, 256)):
        a, b = ('matrix_%d_%d_%s' % (f, N, s) for s in ('low', 'high'))
        if a in R and b in R:
            S, o = [[R[b][L][q] - R[a][L][q] for L in DEGREES] for q in ('S', 'odds')]
            print('field %d N = %d  high - low: N^2 dS %s | log odds %s | share %s | %s' % (f, N, ' '.join('%+.3f' % v for v in S), ' '.join('%+.3f' % v for v in o), ' '.join('%.1f%%' % (100 / (1 + math.exp(-v))) for v in o),
                  'CONVERGED' if abs(S[-1] - S[-2]) < .1 and abs(o[-1] - o[-2]) < .2 else 'NOT CONVERGED'))
    print()
    for c in MADE:
        if not os.path.exists(path(c, L1)): miss.append(c); continue
        d = load(c, L1); kind, f, N, s = c.split('_'); near = [x for x in R if x.startswith('%s_%s_%s_' % (kind, f, N)) and abs(R[x][L1]['S'] - d['S']) < .02 and abs(R[x][L1]['kurt_mean'] - d['kurt_mean']) < .005]
        best = max((R[x][L1]['odds'] for x in R if x.startswith('%s_%s_%s_' % (kind, f, N))), default=math.nan)
        print('%-14s made-up start at degree %d ends at %s' % (c, L1, near[0] if near else 'A NEW PEAK: kurt %.4f, log odds against the best %+.2f' % (d['kurt_mean'], d['odds'] - best)))
    print()
    for c in CASES:
        g = os.path.join(A.out, 'grid96', 'peaks', '%s_L%d.json' % (c, L1))
        if c[:3] == 'mrs' and c in R and os.path.exists(g): d = json.load(open(g)); print('%-14s finer grid: kurtosis changes by %+.5f, N^2 S by %+.4f' % (c, d['kurt_mean'] - R[c][L1]['kurt_mean'], d['S'] - R[c][L1]['S']))
    print('\nlargest change %d to %d: matrix kurtosis %.4f, flow %.3f%% (degrees 1 to 16 only %.3f%%); MRS kurtosis %.4f, flow %.3f%% (%.3f%%)' % (L0, L1, *[x * f for t in ('matrix', 'mrs') for x, f in zip(worst[t], (1, 100, 100))])); print('missing: %s' % (' '.join(miss) or 'none'))


if __name__ == '__main__': one(A.case, A.L) if A.what == 'one' else {'run': run, 'report': report}[A.what]()
