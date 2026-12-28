"""Field 15: kurtosis against q3, the share of the energy in degree three.  Rules, written first: results/landscape/CRITERIA.txt.
  python3 python/landscape.py [--N 72 80 88 96 104 112]      prints the states' q3, rules K, L and M, and saves the maps of time in cells.json"""
import argparse, glob, json, math, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.join(ROOT, 'python'))
import numpy as np
P = argparse.ArgumentParser(); P.add_argument('--N', type=int, nargs='+', default=[72, 80, 88, 96, 104, 112]); P.add_argument('--results', default=os.path.join(ROOT, 'results')); P.add_argument('--out')
CUT = {72: 7.251 + .2825, 80: 7.321 + .2825, 88: (7.366 + 7.975) / 2, 96: 7.75, 104: (7.487 + 7.996) / 2, 112: (7.538 + 7.959) / 2}
THEORY = {72: (1.24,), 80: (1.16, 8.52), 88: (1.13, 8.44), 96: (1.23, 7.61), 104: (1.45, 6.64), 112: (1.72, 5.72)}
SKIP, B = 5000, 100                                   # moves left out; records per block (1,000 moves)


def chains(a, N):
    d, k = ('step6', (5, 6, 7, 8)) if N == 96 else ('step10', (11, 12, 13, 14))
    F = [os.path.join(a.results, d, 'B_N%d_seed15_%s_%d.npz' % (N, p, i)) for i in k for p in ('l2prolate', 'l2oblate')]
    return [np.load(f) for f in F]


def one(a, N):
    import step9_climbs as C
    E = C.problem('B', N, 15)[2]; l = np.concatenate([np.full(2 * q + 1, q) for q in range(1, 17)]); q3, k, high, k50, h3, off = [], [], [], [], [], 0
    for d in chains(a, N):
        c = d['coef'].astype(float); x = d['kurt_fixed64']; off = max(off, (c ** 2 @ (1 / (2. * l * (l + 1)))).max() / E)
        assert abs(len(x) / len(c) - 10) < 1e-9, 'one record for every ten moves expected'
        q = 100 * (c[:, 8:15] ** 2).sum(1) / 24 / E; m = 10 * np.arange(1, len(c) + 1) - 1                             # record r was saved after move 10 (r + 1)
        smooth = np.convolve(x, np.ones(50) / 50, 'valid'); ok = (m >= SKIP + 25) & (m - 25 < len(smooth))
        q3.append(q[ok]); k.append(x[m[ok]]); high.append(smooth[m[ok] - 25] > CUT[N]); h3.append(np.convolve(q[SKIP // 10:], np.ones(5) / 5, 'valid')); k50.append((smooth[SKIP:] > CUT[N]).mean())
    r = dict(N=N, share=float(np.mean(k50)), energy_in_16=float(off)); n = len(q3)
    for s, name in ((False, 'low'), (True, 'high')):
        S = np.array([q[h == s].sum() for q, h in zip(q3, high)]); W = np.array([(h == s).sum() for h in high])
        if W.sum() < 20 or (W > 0).sum() < 2: r[name] = None; continue
        J = np.array([(S.sum() - S[i]) / max(W.sum() - W[i], 1) for i in range(n)]); z = np.concatenate([q[h == s] for q, h in zip(q3, high)])
        r[name] = dict(q3=float(S.sum() / W.sum()), se=float(math.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())), sd=float(z.std()), chains=int((W > 0).sum()))
    if len(THEORY[N]) == 2: r['share_q3'] = float(np.mean([(v > sum(THEORY[N]) / 2).mean() for v in h3]))
    r['cells'] = {}
    for name, dk, dq in (('half', .05, .5), ('base', .1, 1.), ('double', .2, 2.)):
        blocks = [np.array(sorted(zip(np.floor(x / dk + 1e-9).astype(int), np.floor(q / dq).astype(int)))) for K, Q in zip(k, q3) for x, q in zip(np.split(K[:len(K) // B * B], len(K) // B), np.split(Q[:len(K) // B * B], len(K) // B))]
        U, inv = np.unique(np.concatenate(blocks), axis=0, return_inverse=True); M = np.zeros((len(blocks), len(U))); np.add.at(M, (np.repeat(np.arange(len(blocks)), B), inv.ravel()), 1. / B)
        p, se = M.mean(0), M.std(0, ddof=1) / math.sqrt(len(M)); v = (p / np.maximum(se, 1e-12)) ** 2; keep = v >= 20
        r['cells'][name] = dict(dk=dk, dq=dq, blank=float(p[~keep].sum()), cells=[[int(i), int(j), round(1e5 * float(x))] for (i, j), x in zip(U[keep], p[keep])])
    return r


def main():
    a = P.parse_args(); a.out = a.out or os.path.join(a.results, 'landscape'); os.makedirs(a.out, exist_ok=True); R = {N: one(a, N) for N in a.N}
    print('  N   share high (kurtosis)   (q3)     q3 low (se), sd, theory        q3 high (se), sd, theory')
    for N, r in R.items():
        t = [('%5.2f (%.2f) sd %.2f' % (r[s]['q3'], r[s]['se'], r[s]['sd']) if r[s] else 'none') + ' theory %s' % (THEORY[N][i] if i < len(THEORY[N]) else '-') for i, s in enumerate(('low', 'high'))]
        print('%3d   %.3f                   %s   %s   %s   | energy in degrees up to 16 at most %.4f' % (N, r['share'], '%.3f' % r['share_q3'] if 'share_q3' in r else '  -  ', *t, r['energy_in_16']))
    if set(R) >= {72, 80, 88, 104, 112}:
        need = [(72, 'low'), (80, 'low'), (88, 'low'), (104, 'low'), (104, 'high'), (112, 'low'), (112, 'high')]
        d = [(abs(R[N][s]['q3'] - THEORY[N][s == 'high']), R[N][s]['se']) if R[N][s] else (math.nan, 0) for N, s in need]
        print('K  positions:   %s   (distances %s)' % ('HOLDS' if all(x <= 1 for x, _ in d) else 'FAILS' if any(x > 1 + 2 * e for x, e in d) else 'NOT DECIDED', ' '.join('%d %s %.2f' % (N, s, x) for (N, s), (x, _) in zip(need, d))))
        g = {N: abs(R[N]['share'] - R[N]['share_q3']) for N in (104, 112)}; print('L  same split:  %s   (difference in share %.3f at 104, %.3f at 112)' % ('HOLDS' if max(g.values()) <= .05 else 'FAILS', g[104], g[112]))
    if set(R) >= {96, 104, 112} and all(R[N]['high'] for N in (96, 104, 112)):
        h = [R[N]['high'] for N in (96, 104, 112)]; f = [(x['q3'] - y['q3'], math.hypot(x['se'], y['se'])) for x, y in zip(h, h[1:])]
        print('M  approach:    %s   (falls by %s)' % ('HOLDS' if all(x > 2 * e for x, e in f) else 'DOES NOT HOLD', ', '.join('%.2f (%.2f)' % x for x in f)))
    with open(os.path.join(a.out, 'cells.json'), 'w') as f: json.dump(R, f, separators=(',', ':'))


if __name__ == '__main__': main()
