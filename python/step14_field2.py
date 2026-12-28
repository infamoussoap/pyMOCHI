"""Step 14: vortex field 2 at N = 224, with chains started in BOTH of the theory's two states.  Rules, written first: results/step14/CRITERIA.txt.
  python3 python/step14_field2.py starts                  health of the 8 starting states (built from the theory's flows, no sample used)
  python3 python/step14_field2.py pilot   --workers 8     40 moves each at full load: time per move and disk needed
  python3 python/step14_field2.py run     --workers 8     finished chains are skipped; ends itself after --check hours if no chain has switched
  python3 python/step14_field2.py watch                   progress and switches so far, from the unfinished chains too
  python3 python/step14_field2.py analyze --workers 8"""
import argparse, json, math, os, shutil, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
P = argparse.ArgumentParser(); P.add_argument('what', choices=['starts', 'pilot', 'run', 'watch', 'analyze']); P.add_argument('--workers', type=int, default=8); P.add_argument('--out'); P.add_argument('--check', type=float, default=2)
P.add_argument('--moves', type=int, default=28000); P.add_argument('--skip', type=int, default=5000); P.add_argument('--tune', type=int, default=1000); P.add_argument('--surrogates', type=int, default=999); P.add_argument('--sizes', default='224')
A = P.parse_args(); N = int(A.sizes); os.environ['STEP8_N'] = str(N); A.scale = 1; FIELD, STATES = 2, {'low': 'low', 'high': 'high'}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import step6_theory as T
import step8_sampler as R
S, Q = R.S, R.Q; A.out = A.out or os.path.join(S.ROOT, 'results', 'step14')
TH = json.load(open(os.environ.get('STEP14_THEORY') or os.path.join(S.ROOT, 'results', 'step14', 'theory_n224.json')))          # both flows (coefficients to degree 20), kurtosis, log odds
LOW, HIGH = TH['low']['kurt_mean'], TH['high']['kurt_mean']; CUT, GAP = (LOW + HIGH) / 2, min(.15, (HIGH - LOW) / 4); ODDS = TH['high']['odds'] - TH['low']['odds']
q3 = lambda w: 100 * (np.asarray(w)[..., 8:15] ** 2).sum(-1) / 12 / (2 * T.energy(np.asarray(w)) if np.ndim(w) == 1 else 1)


def flow(z, w):
    """matrix of a flow given by its coefficients, in the harmonics of step6_theory.py"""
    W = np.zeros((z.N, z.N), complex)
    for x, (l, m) in zip(w, T.LM):
        c = np.zeros((z.N, z.N), complex); c[abs(m), l - abs(m)] = 1 if m >= 0 else -1j
        M = z.from_diagonals(np.einsum('mij,mj->mi', z.V, c)); W += x * M * math.sqrt(z.N / np.vdot(M, M).real)
    return W


def from_theory(z, W, state, rng):
    """the field's eigenvalues laid out in order along the theory's flow (1% noise), then rotated by exp(i s H), H random, until the energy is that of the field"""
    E, lam = float(z.energy(W)), np.linalg.eigvalsh(W); B = flow(z, TH[state]['w'])
    G = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)); H = (G + G.conj().T) / 2 / math.sqrt(N)
    U = np.linalg.eigh(B + .005 * np.abs(np.linalg.eigvalsh(B)).max() * H)[1]; W0 = (U * lam) @ U.conj().T; e, V = np.linalg.eigh(H)
    def turned(s): q = (V * np.exp(1j * s * e)) @ V.conj().T; return q @ W0 @ q.conj().T
    if z.energy(W0) <= E: raise RuntimeError('the ordered state has too little energy')
    lo, hi = 0., .02
    while z.energy(turned(hi)) > E: lo, hi = hi, hi * 1.5
    for _ in range(50):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if z.energy(turned(mid)) > E else (lo, mid)
    X = turned(hi); return (X + X.conj().T) / 2, E


S.PATTERNS = STATES; S.fresh_start = from_theory
JOBS = [(FIELD, p, k + 4 * (p == 'high'), A.moves) for k in range(4) for p in STATES]      # a different number, so a different seed, for every chain
Q.JOBS = JOBS; Q.LENGTH = {FIELD: (A.moves, 4, A.skip)}; Q.moves_of = lambda a, j: j[3]
smooth = lambda k: np.convolve(k, np.ones(50) / 50, 'valid')


def path(k):
    """switches of one chain: number upwards, number downwards, moves spent low, moves spent high"""
    st, up, down, t = 0, 0, 0, [0, 0]
    for v in k:
        new = 1 if v > CUT + GAP else -1 if v < CUT - GAP else st
        if new != st and st: up += new > 0; down += new < 0
        st = new
        if st: t[st > 0] += 1
    return up, down, t[0], t[1]


def kurt(j):
    o = S.base(A, j)
    if os.path.exists(o + '.npz'): return np.load(o + '.npz')['kurt_fixed64']
    f = o + '.part.csv'
    if not os.path.exists(f): return np.zeros(0)
    L = open(f).read().split('\n')[1:-1]; return np.array([float(l.split(',')[4]) for l in L if l.count(',') == 8])


def starts():
    z = S.model(); print('cut %.4f, switch at %.4f and %.4f, log odds high : low %+.2f' % (CUT, CUT - GAP, CUT + GAP, ODDS))
    for p in STATES: d = T.layout(np.array(TH[p]['w'])); print('theory %-4s kurtosis %.3f  q3 %.2f  vortices %.2f %.2f' % (p, d['kurt_mean'], q3(TH[p]['w']), d['pos1'], d['neg1']))
    for s, p, k, _ in JOBS:
        X, E = from_theory(z, R.blob_field(z, 3000 + s), p, np.random.default_rng([8, s, k, len(p)])); c = S.large_scale(z, X[None])[0]; d = T.layout(c, S.L)
        print('start %-4s %d  kurtosis %.3f  share2 %.4f  q3 %.2f  vortices %.2f %.2f' % (p, k, d['kurt_mean'], d['share2'], 100 * (c[8:15] ** 2).sum() / 24 / E, d['pos1'], d['neg1']), flush=True)


def pilot():
    import copy
    b = copy.copy(A); b.out = os.path.join(A.out, 'pilot'); shutil.rmtree(b.out, ignore_errors=True); os.makedirs(b.out)
    with ProcessPoolExecutor(A.workers) as ex: r = [x[1] for x in ex.map(R.one, [(b, j, 40, 100) for j in JOBS])]
    s = np.array([float(x.split('seconds=')[1].split()[0]) for x in r]) / 40; shutil.rmtree(b.out)
    print('%.2f s per move; about %.1f hours; disk needed %.0f GB, free %.0f GB' % (s.mean(), s.max() * (A.moves + A.tune) / 3600, 8 * N * N * A.moves / 10 * len(JOBS) / 1e9, shutil.disk_usage(A.out).free / 1e9))


def count(): return [path(smooth(k)) if len(k) >= 50 else (0, 0, 0, 0) for k in map(kurt, JOBS)]


def watch():
    for j in JOBS:
        k = kurt(j); m = smooth(k) if len(k) >= 50 else np.zeros(1); print('%-4s %d  %6d moves  up %d down %d  low %d high %d  | %s' % (j[1], j[2], len(k), *path(m), ' '.join('%.2f' % v.mean() for v in np.array_split(m, 12) if len(v))))


def run():
    ok, t, checked = 0, time.time(), False; ex = ProcessPoolExecutor(A.workers); F = {ex.submit(R.one, (A, j, A.moves, A.tune)): j for j in JOBS}; left = set(F)
    while left:
        time.sleep(20)
        for f in [f for f in left if f.done()]:
            left.discard(f); e = f.exception(); ok += not e; print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(S.base(A, F[f])), repr(e) if e else f.result()[1], time.time() - t), flush=True)
        if not checked and time.time() - t > 3600 * A.check:
            checked = True; n = sum(u + d for u, d, _, _ in count()); print('CHECK after %.1f hours: %d switches' % (A.check, n), flush=True)
            if n == 0:
                print('STOPPED: no chain has switched', flush=True)
                for q in list(ex._processes.values()): q.terminate()                         # only this run's own workers, then their samplers, known by the output folder
                time.sleep(2); subprocess.run(['pkill', '-TERM', '-f', 'out ' + os.path.join(A.out, 'B_N')])
                sys.exit(3)
    print('%d of %d chains finished' % (ok, len(JOBS)), flush=True); sys.exit(ok < len(JOBS))


def analyze():
    D = [np.load(S.base(A, j) + '.npz') for j in JOBS]; logs = [dict(v.split('=') for v in str(d['log']).split() if '=' in v) for d in D]; acc = [float(l['accept']) for l in logs]; bad = max(np.abs(d['constraint_error']).max() for d in D)
    print('%d chains at N = %d | acceptance %.2f to %.2f | worst constraint error %.1e%s | failed solves %d, failed reversals %d' % (len(D), N, min(acc), max(acc), bad, ' TOO LARGE' if bad > 1e-9 else '', sum(int(l['solve_fail']) for l in logs), sum(int(l['reverse_fail']) for l in logs)))
    lo = np.array([j[1] == 'low' for j in JOBS]); logit = lambda q: math.log(q / (1 - q)); clip = lambda q: min(max(q, 1e-4), 1 - 1e-4)
    raw = [d['kurt_fixed64'] for d in D]; K = [smooth(k[A.skip:]) for k in raw]; s = np.array([(k > CUT).mean() for k in K]); W = np.array([path(k) for k in K]); n = W[:, :2].sum()
    m, u, w = s.mean(), s[lo], s[~lo]; se = lambda v: v.std(ddof=1) / math.sqrt(len(v)); e = math.hypot(se(u), se(w)) / 2; z = (u.mean() - w.mean()) / max(math.hypot(se(u), se(w)), 1e-12); ok = abs(z) <= 3 and n >= 10
    print('cut %.3f | share of the high state %.3f (standard error %.3f), %d switches after the first %d moves' % (CUT, m, e, n, A.skip))
    print('started low: %s | started high: %s | z %+.1f' % (' '.join('%.2f' % v for v in u), ' '.join('%.2f' % v for v in w), z))
    q = clip(m); o, eo = logit(q), e / q / (1 - q); x = o - ODDS
    print('H  share:  log odds sampled %+.2f (standard error %.2f), theory %+.2f, share %.2f   -> %s' % (o, eo, ODDS, 1 / (1 + math.exp(-ODDS)), 'NOT DECIDED' if not ok else 'AGREES ROUGHLY' if abs(x) <= 1 else 'FAILS' if abs(x) > 1 + 2 * eo else 'NOT DECIDED'))
    V = np.array([path(smooth(k)) for k in raw]).sum(0); a, b = V[0] / max(V[2], 1), V[1] / max(V[3], 1)
    print('rates, all moves: %d up in %d low moves, %d down in %d high moves' % (V[0], V[2], V[1], V[3]) + (' | share from the rates %.2f, log odds %+.2f (standard error about %.2f)' % (a / (a + b), math.log(a / b), math.sqrt(1 / V[0] + 1 / V[1])) if V[0] and V[1] else ' | no share: one direction was never seen'))
    k = np.concatenate([r[A.skip + 25:][:len(v)] for r, v in zip(raw, K)]); h = np.concatenate(K) > CUT
    print('kurtosis: low state %s, high state %s; theory %.3f, %.3f' % (*('%.3f' % k[g].mean() if g.any() else 'none' for g in (~h, h)), LOW, HIGH))
    with ProcessPoolExecutor(A.workers) as ex: X = list(ex.map(Q.field, [(A, FIELD, g) for g in range(5)]))
    for t in X: print('    %-9s mean %7.3f  sd %.3f  starts z %+.1f  corr %4.0f moves  dip %.4f  p %.3f' % (S.NAMES[t['q']], t['mean'], t['sd'], t['z'], t['corr'], t['dip'], t['p']))
    print('I  two states: %s' % ('SEEN' if min(t['p'] for t in X) <= .001 else 'NOT SEEN'))


if __name__ == '__main__': os.makedirs(A.out, exist_ok=True); {'starts': starts, 'pilot': pilot, 'run': run, 'watch': watch, 'analyze': analyze}[A.what]()
