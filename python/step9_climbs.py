"""Step 9: more searches for the most likely state.  Theory only: no search starts from, or uses, a sampled flow.

  python3 python/step9_climbs.py run                 all searches, in order; finished ones are skipped, so repeat it to resume
  python3 python/step9_climbs.py status              how many are done, time used, time left
  python3 python/step9_climbs.py peaks  SET          every different peak found (set 1, 2 or 3), written to peaks_setN.csv
  python3 python/step9_climbs.py compare             set 1 against the saved chains, by the rules in CRITERIA.txt

The number of searches at once is read from results/step9/workers.txt every few seconds, so it can be changed while the run goes on.
  set 1  family A (smooth random fields, degrees 2 to 8), fields 1-16, N = 32, 48, 64, 96, 128, both theories
  set 2  family B (30 random vortices), fields 1-16, N = 128, then 32, 48, 64, both theories
  set 3  the standard theory (mrs) for family B with the fluid's own vorticity values and energy ("family C"), N = 32 to 128
Each search is made-up pattern k = 1..4 of step6_theory.pattern (random degrees 2 and 3), climbed at that N (two rounds of
step6_theory.climb, then `ascend`), finished by Newton's method, stepped off saddles.  Set 1 with the matrix theory at N = 128 has patterns 1 and 2 plus every different peak found at N = 96, followed to N = 128 (start "f").
"""
import argparse, csv, glob, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step6_theory as T
from zeitlin import Zeitlin
from start_fields import blob_field

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.environ.get('STEP9_OUT', os.path.join(ROOT, 'results', 'step9'))
BITS = {32: 1000, 48: 1200, 64: 1550, 96: 2300, 128: 2950}      # working precision to start from; raised by itself if too low
SIZES = 32, 48, 64, 96, 128


def fluid_values(N, s):
    """N equal-area quantiles of the vorticity of the smooth field itself (mean 0, rms 1), and that field's energy"""
    c = blob_field(type('Raw', (), dict(field=staticmethod(lambda c: c))), 3000 + s)
    x, g = np.polynomial.legendre.leggauss(400)
    ct, ph = [a.ravel() for a in np.meshgrid(x, np.arange(800) * 2 * np.pi / 800, indexing='ij')]; f = np.zeros(len(ct))
    for i in range(0, len(ct), 40000):
        Y, lm = T.harmonics(ct[i:i + 40000], ph[i:i + 40000], 20)
        a = np.array([0 if l < 2 else c[l, 0].real if q == 0 else math.sqrt(2) * (c[l, abs(q)].real if q > 0 else -c[l, abs(q)].imag) for l, q in lm])
        f[i:i + 40000] = Y @ a
    r = math.sqrt(a @ a); f /= r; a = a / r; E = float((a ** 2 / np.array([l * (l + 1) for l, q in lm])).sum() / 2)
    o = np.argsort(f); cw = np.cumsum(np.repeat(g / 2 / 800, 800)[o]); lam = np.interp((np.arange(N) + .5) / N, cw, f[o]); lam -= lam.mean()
    return lam / lam.std(), E


def problem(fam, N, s):
    """matrix tools, vorticity values, energy"""
    z = Zeitlin(N)
    if fam == 'C':
        return (z, *fluid_values(N, s))
    W = blob_field(z, 3000 + s) if fam == 'B' else z.random_field(np.random.default_rng(s), 2, 8)
    return z, np.linalg.eigvalsh(W), float(z.energy(W))


def spread(N, w, b, C, n=1000):
    """kurtosis averaged over Gaussian fluctuations around the peak, energy restored by rescaling; unreliable for soft or axisymmetric peaks"""
    e, v = T.curvature(b, w, C); keep = np.argsort(abs(e))[3:]; e, v = e[keep], v[:, keep]
    x = w + (np.random.default_rng(1).normal(size=(n, len(e))) / np.sqrt(np.maximum(-e, 1e-12)) / N) @ v.T
    x *= np.sqrt(T.energy(w) / (x ** 2 / T.LAM).sum(1) * 2)[:, None]
    f = (x * np.exp(-T.LAM / 64)) @ T.FY.T; k = (f ** 4 @ T.FW) / (f ** 2 @ T.FW) ** 2
    return float(k.mean()), float(k.std())


def ascend(m, h, E, n=60):
    """climbs in entropy on the surface of fixed energy and zero angular momentum: Newton steps with every curvature made negative, so that it leaves saddles
    and does not stall where the entropy is almost flat.  Returns (h, b) next to a stationary state, or None"""
    L1 = T.DEG == 1; G, w, C = m(h)
    for _ in range(n):
        u = w / T.LAM; r = ~L1; b = (h[r] @ u[r]) / (u[r] @ u[r]); g = b * u - h; g[L1] = 0
        c = np.r_[w[L1], T.energy(w) - E]
        if max(abs(g).max(), abs(c).max() / E) < 1e-6:
            return h, b
        A = np.zeros((len(w), 4)); A[:3, :3] = np.eye(3); A[:, 3] = u
        Q = np.linalg.qr(A, mode='complete')[0]; q = Q[:, 4:]; M = -np.linalg.inv(C) + b * np.diag(1 / T.LAM)
        dn = -np.linalg.pinv(A.T) @ c                           # back to the surface
        e, v = np.linalg.eigh(q.T @ M @ q); s = v.T @ (q.T @ (g + M @ dn))
        dw = dn + q @ (v @ (s / np.maximum(abs(e), 1e-4)))
        dh = np.linalg.solve(C, dw); t = min(1.0, .5 / abs(dh).max())
        f = lambda G, h, w: G - h @ w + b * (T.energy(w) - E) - hl @ w[L1] - 30 * (((T.energy(w) - E) / E) ** 2 * E + w[L1] @ w[L1])
        hl = h[L1] * -1; f0 = f(G, h, w)
        while True:
            try:
                G1, w1, C1 = m(h + t * dh)
                if f(G1, h + t * dh, w1) > f0 - 1e-13 or t < 1e-3:
                    break
            except T.TooFar:
                pass
            t /= 2
            if t < 1e-6:
                return None
        h, G, w, C = h + t * dh, G1, w1, C1
    return None


def search(m, w, E, N, rounds, cycles=8):
    """every stationary state met; the last one is a peak if the search succeeded"""
    out = []
    for c in range(cycles):
        try:
            h, b, w = T.climb(m, w, E, rounds); q = ascend(m, h, E); q = q and T.finish(m, *q, E)
        except T.TooFar:
            q = None
        if q is None:
            continue
        h1, b1, G, w1, C = q; e, v = T.curvature(b1, w1, C); up = int((e > 1e-6 * abs(e[-1])).sum()); d = T.layout(w1)
        k, sd = spread(N, w1, b1, C) if not up else (math.nan, math.nan)
        d.update(S=float((G - h1 @ w1) * N * N), rising=up, softest=float(np.sort(abs(e))[3]), b=float(b1), fluct=float(T.fluctuation(b1, w1, C)), kurt_fluct=k, kurt_sd=sd, w=w1.tolist())
        again = sum(abs(d['S'] - x['S']) < 1e-3 for x in out); out.append(d)
        if not up:
            break
        w = w1 + .05 * 2 ** again * np.linalg.norm(w1) * v[:, 0]; w = w * math.sqrt(E / T.energy(w))
    return out


def same(u, d):
    return abs(u['S'] - d['S']) < .02 and all(abs(u[q] - d[q]) < .02 for q in T.KEYS)


def path(j):
    return os.path.join(OUT, 'climbs', '%s_%s_N%d_field%d_start%s.json' % j)


def jobs(only=None):
    F = range(1, 17); J = []
    for N in SIZES:
        for kind in ('mrs', 'matrix'):
            J += [(1, (kind, 'A', N, s, k)) for s in F for k in ((1, 2, 'f') if (kind, N) == ('matrix', 128) else (1, 2, 3, 4))]
    for N in (128, 32, 48, 64):
        for kind in ('mrs', 'matrix'):
            J += [(2, (kind, 'B', N, s, k)) for s in F for k in (1, 2, 3, 4)]
    J += [(3, ('mrs', 'C', N, s, k)) for N in SIZES for s in F for k in (1, 2, 3, 4)]
    return [j for i, j in J if only is None or i == only]


def needs(j):
    return [(j[0], j[1], 96, j[3], k) for k in (1, 2, 3, 4)] if j[4] == 'f' else []


def one(j):
    kind, fam, N, s, k = j; t = time.time(); z, lam, E = problem(fam, N, s); m = T.MODELS[kind](z, lam); m.bits = BITS[N]; runs = []
    if k == 'f':
        U = []
        for q in needs(j):
            x = json.load(open(path(q)))['runs'][0]
            if x and x[-1]['rising'] == 0 and not any(same(u, x[-1]) for u in U):
                U.append(x[-1])
        for u in U:
            w = np.array(u['w']); runs.append(search(m, w * math.sqrt(E / T.energy(w)), E, N, 1))
    else:
        runs.append(search(m, T.pattern(k, E), E, N, 2))
    r = dict(seconds=time.time() - t, E=E, k3=float((lam ** 3).mean()), k4=float((lam ** 4).mean()), runs=runs)
    with open(path(j) + '.part', 'w') as f:
        json.dump(r, f)
    os.replace(path(j) + '.part', path(j))
    return '%s | %.0f s' % ('  '.join('S %.3f kurt %.3f%s' % (d['S'], d['kurt_mean'], ' saddle' if d['rising'] else '') if d else '-' for x in runs for d in (x or [None])) or 'nothing to follow', time.time() - t)


def run(a):
    os.makedirs(os.path.join(OUT, 'climbs'), exist_ok=True); wf = os.path.join(OUT, 'workers.txt'); J = [j for j in jobs(a.set) if not os.path.exists(path(j)) and (not a.sizes or str(j[2]) in a.sizes.split(','))]
    if not os.path.exists(wf):
        open(wf, 'w').write('2\n')
    print('%d searches to do' % len(J), flush=True); G, bad = {}, set()
    with ProcessPoolExecutor(8) as ex:
        while J or G:
            try:
                n = max(0, min(8, int(open(wf).read())))
            except ValueError:
                n = 1
            for j in list(J):
                if len(G) >= n:
                    break
                if any(q in bad for q in needs(j)):
                    J.remove(j); bad.add(j); print('SKIPPED', j, flush=True); continue
                if all(os.path.exists(path(q)) for q in needs(j)):
                    J.remove(j); G[ex.submit(one, j)] = j
            if not G:
                time.sleep(5); continue
            for f in wait(G, 5, FIRST_COMPLETED)[0]:
                j = G.pop(f); e = f.exception(); bad |= {j} if e else set()
                print('%s%s | %s | %s' % ('FAILED ' if e else '', os.path.basename(path(j))[:-5], repr(e) if e else f.result(), time.strftime('%H:%M:%S')), flush=True)
    print('ALL DONE' if not bad else 'DONE WITH %d FAILURES: %s' % (len(bad), sorted(map(str, bad))), flush=True)


def status(a):
    left = 0
    for i in (1, 2, 3):
        J = jobs(i); g = {}
        for j in J:
            g.setdefault((j[0], j[2]), []).append(json.load(open(path(j)))['seconds'] if os.path.exists(path(j)) else None)
        print('set %d: %d of %d' % (i, sum(os.path.exists(path(j)) for j in J), len(J)))
        for (kind, N), t in g.items():
            d = [x for x in t if x is not None]; print('   %-6s N=%-3d %3d of %3d  mean %6.0f s  longest %6.0f s' % (kind, N, len(d), len(t), np.mean(d) if d else 0, max(d, default=0)))


def peaks_of(kind, fam, N, s):
    """different peaks, best first, with how many searches reached each; and the number of searches that reached none"""
    U, miss, n = [], 0, 0
    for f in sorted(glob.glob(os.path.join(OUT, 'climbs', '%s_%s_N%d_field%d_start*.json' % (kind, fam, N, s)))):
        for x in json.load(open(f))['runs']:
            n += 1
            if not x or x[-1]['rising']:
                miss += 1; continue
            for u in U:
                if same(u, x[-1]):
                    u['hits'] += 1; break
            else:
                U.append(dict(x[-1], hits=1))
    for u in U:
        u['odds'] = u['S'] + u['fluct'] if math.isfinite(u['fluct']) else -math.inf
    return sorted(U, key=lambda u: -u['S']), miss, n


def peaks(a):
    rows, two, lost = [], [], 0
    for kind, fam, N, s in dict.fromkeys(j[:4] for j in jobs(a.set)):
        U, miss, n = peaks_of(kind, fam, N, s); lost += miss
        if len(U) > 1:
            two.append((kind, fam, N, s))
            print(kind, fam, 'N=%d field %d:' % (N, s), ' | '.join('S %+.2f odds %+.2f kurt %.3f reached by %d' % (u['S'] - U[0]['S'], u['odds'] - max(v['odds'] for v in U), u['kurt_mean'], u['hits']) for u in U), '| no peak: %d of %d' % (miss, n))
        for u in U:
            rows.append([kind, fam, N, s, '%.4f' % u['S'], '%.4f' % (u['S'] - U[0]['S']), '%.3f' % u['odds'], u['hits'], n, miss, '%.4f' % u['softest'], '%.4f' % u['kurt_fluct']] + ['%.4f' % u[q] for q in T.KEYS])
    with open(os.path.join(OUT, 'peaks_set%d.csv' % a.set), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['theory', 'family', 'N', 'field', 'S_N2', 'S_N2_minus_best', 'log_odds', 'reached_by', 'searches', 'searches_without_peak', 'softest', 'kurt_fluct', *T.KEYS]); w.writerows(rows)
    print('%d cases with more than one peak; %d searches without a peak' % (len(two), lost))


def chain(N, s):
    f = {32: 'step2_gcp/N32', 48: 'step3/A_N48', 64: 'step2_gcp/N64', 96: 'step3/A_N96', 128: 'step4/A_N128'}[N]; m = []
    for c in (0, 1):
        with open(os.path.join(ROOT, 'results', f + '_seed%d_eq%d.csv' % (s, c))) as h:
            m.append(np.mean([float(r['kurt_fixed64']) for r in csv.DictReader(h)]))
    return float(np.mean(m)), float(abs(m[0] - m[1]))


def compare(a):
    best = lambda U: max(U, key=lambda u: u['odds']); rows, E = [], {}
    for N in SIZES:
        for s in range(1, 17):
            p = {kind: peaks_of(kind, 'A', N, s)[0] for kind in ('matrix', 'mrs')}
            if not all(p.values()):
                print('no peak yet: N=%d field %d' % (N, s)); continue
            k, d = chain(N, s); x, r = best(p['matrix']), best(p['mrs'])
            rows.append([N, s, k, d, x['kurt_mean'], r['kurt_mean'], x['kurt_fluct'], r['kurt_fluct'], len(p['matrix']), len(p['mrs'])])
    R = np.array(rows, float)
    with open(os.path.join(OUT, 'compare_set1.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['N', 'field', 'sampled', 'chain_gap', 'matrix', 'mrs', 'matrix_fluct', 'mrs_fluct', 'matrix_peaks', 'mrs_peaks']); w.writerows([[*map(int, r[:2]), *['%.4f' % v for v in r[2:8]], *map(int, r[8:])] for r in rows])
    print('kurtosis, mean over fields.  error = mean of |theory - sampled|; closer = fields where the matrix theory has the smaller error')
    for N in SIZES:
        q = R[R[:, 0] == N]
        if len(q):
            k, d, x, r, xf, rf = q[:, 2:8].T; print('N=%-3d fields %2d  sampled %.3f  matrix %.3f  mrs %.3f | error matrix %.3f (largest %.3f)  mrs %.3f | matrix closer in %d | mrs - sampled %+.3f | matrix - mrs %+.3f | with fluctuations: matrix %.3f  mrs %.3f | two chains differ by %.3f' % (
                N, len(q), k.mean(), x.mean(), r.mean(), abs(x - k).mean(), abs(x - k).max(), abs(r - k).mean(), (abs(x - k) < abs(r - k)).sum(), (r - k).mean(), (x - r).mean(), abs(xf - k).mean(), abs(rf - k).mean(), d.mean()))
            E[N] = dict(zip(q[:, 1], abs(r - k)))
    if all(len(E.get(N, [])) == 16 for N in (96, 128)):
        q = {N: R[R[:, 0] == N] for N in (96, 128)}; f = lambda N: (abs(q[N][:, 4] - q[N][:, 2]) < abs(q[N][:, 5] - q[N][:, 2])).sum(); e = abs(q[128][:, 4] - q[128][:, 2]).mean()
        d = np.array([E[128][s] - E[96][s] for s in E[96]]); se = d.std(ddof=1) / 4
        print('A  matrix error at N = 128 is %.3f: %s (limit 0.10)' % (e, 'HOLDS' if e <= .10 else 'FAILS'))
        print('B  matrix closer in %d of 16 at N = 96 and %d at N = 128: %s (13 needed at both)' % (f(96), f(128), 'HOLDS' if min(f(96), f(128)) >= 13 else 'FAILS'))
        print('C  MRS error changes by %+.3f from N = 96 to 128, se over fields %.3f: %s' % (d.mean(), se, 'CLOSING' if d.mean() < -2 * se else 'GROWING' if d.mean() > 2 * se else 'NO CLEAR CHANGE'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('what', choices=['run', 'status', 'peaks', 'compare']); p.add_argument('set', type=int, nargs='?'); p.add_argument('--sizes', default='')
    a = p.parse_args(); {'run': run, 'status': status, 'peaks': peaks, 'compare': compare}[a.what](a)
