"""Step 11: vortex field 2, its second state between N = 128 and 256.  Rules, written first: results/step11/CRITERIA.txt.
  python3 python/step11_field2.py climb   --workers 8     matrix theory at N = 160, 192, 224; finished searches are skipped
  python3 python/step11_field2.py peaks                   every different peak, and whether N = 160 is worth sampling (writes peaks.json)
  python3 python/step11_field2.py run     --workers 8     N = 160, 8 chains, only if peaks.json says so
  python3 python/step11_field2.py analyze --workers 8"""
import argparse, glob, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
P = argparse.ArgumentParser(); P.add_argument('what', choices=['climb', 'peaks', 'run', 'analyze']); P.add_argument('--workers', type=int, default=8)
P.add_argument('--sizes', default='160,192,224'); P.add_argument('--out'); P.add_argument('--theory', help='folder with matrix_seed2_start1.json and start2.json of step 8')
P.add_argument('--moves', type=int, default=28000); P.add_argument('--skip', type=int, default=5000); P.add_argument('--surrogates', type=int, default=999); P.add_argument('--made', type=int, default=6)
A = P.parse_args(); SIZES = [int(n) for n in A.sizes.split(',')]; os.environ['STEP8_N'] = str(SIZES[0]); A.scale = 1; FIELD, MIN = 2, .03
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import step9_climbs as C
T = C.T; A.out = A.out or os.path.join(C.ROOT, 'results', 'step11'); A.theory = A.theory or os.path.join(A.out, 'theory_step8')
OLD = {'128low': (2, '128'), '128high': (1, '128'), '256low': (2, '256'), '256high': (1, '256')}


def old(k):
    s, n = OLD[k]; d = json.load(open(os.path.join(A.theory, 'matrix_seed2_start%d.json' % s)))['sizes'][n]
    v = np.array(d['w'], float); w = np.zeros(len(T.DEG)); w[:len(v)] = v; return w      # degrees 1 to 8 are enough; one() rescales


def path(N, k): return os.path.join(A.out, 'climbs', 'N%d_%s.json' % (N, k))


def one(j):
    N, k, w = j; t = time.time(); z, lam, E = C.problem('B', N, FIELD); m = T.MODELS['matrix'](z, lam); m.bits = int(max(23.5 * N, 26.5 * N - 200))
    if k[0] == 'm': r = C.search(m, T.pattern(int(k[1:]), E), E, N, 2)
    else: w = np.array(w); r = C.search(m, w * math.sqrt(E / T.energy(w)), E, N, 1)
    with open(path(N, k) + '.part', 'w') as f: json.dump(dict(N=N, start=k, E=E, seconds=time.time() - t, found=r), f)
    os.replace(path(N, k) + '.part', path(N, k))
    return '; '.join('S %.3f kurt %.4f %s' % (d['S'], d['kurt_mean'], 'saddle' if d['rising'] else 'odds %.3f' % (d['S'] + d['fluct'])) for d in r) or 'NO PEAK'


def batch(J):
    J, bad = [j for j in J if not os.path.exists(path(*j[:2]))], 0
    print('%d searches' % len(J), flush=True)
    with ProcessPoolExecutor(A.workers) as ex:
        F = {ex.submit(one, j): j for j in J}
        for f in as_completed(F):
            e = f.exception(); bad += bool(e); print('%sN%d %s | %s | %s' % ('FAILED ' if e else '', *F[f][:2], repr(e) if e else f.result(), time.strftime('%H:%M:%S')), flush=True)
    return bad


def found(N):
    """different peaks at one N, best odds first, with the starts that reached each"""
    U, none = [], []
    for f in sorted(glob.glob(path(N, '*'))):
        d = json.load(open(f)); x = d['found'][-1] if d['found'] else None
        if not x or x['rising']: none.append(d['start']); continue
        u = next((u for u in U if C.same(u, x)), None)
        if u: u['starts'].append(d['start'])
        else: U.append(dict(x, starts=[d['start']], odds=x['S'] + x['fluct']))
    return sorted(U, key=lambda u: -u['odds']), none


def climb():
    os.makedirs(os.path.join(A.out, 'climbs'), exist_ok=True)
    bad = batch([(N, k, old(k).tolist()) for N in reversed(SIZES) for k in OLD] + [(N, 'm%d' % i, None) for N in reversed(SIZES) for i in range(1, A.made + 1)])
    bad += batch([(N, 'from%d_%s' % (M, u['starts'][0]), u['w']) for N in reversed(SIZES) for M in SIZES if M != N for u in found(M)[0]])
    print('CLIMBS DONE, %d failed' % bad, flush=True); sys.exit(bad > 0)


def peaks():
    R, end = {}, {}
    for N in SIZES:
        U, none = found(N); R[N] = U; p = np.exp([u['odds'] - U[0]['odds'] for u in U]); p /= p.sum()
        for u, q in zip(U, p):
            u['share'] = float(q)
            print('N=%d  kurt %.4f  S %.3f  odds %.3f (%+.2f)  share %.4f  degree 2 %.4f  shape %+.3f  vortices %.2f %.2f %.2f %.2f  softest %.4f | from %s' % (N, u['kurt_mean'], u['S'], u['odds'], u['odds'] - U[0]['odds'], q,
                  u['share2'], u['shape'], u['pos1'], u['pos2'], u['neg1'], u['neg2'], u['softest'], ' '.join(u['starts'])))
            for k in u['starts']: end[N, k] = u
        print('N=%d  %d peaks; no peak from: %s' % (N, len(U), ' '.join(none) or 'none'))
    same = all((N, k) in end for N in SIZES for k in OLD) and all(end[N, '128high'] is end[N, '256high'] and end[N, '128high'] is not end[N, '128low'] and end[N, '256high'] is not end[N, '256low'] for N in SIZES)
    print('SAME STATE at N = 128 and 256: %s' % ('SHOWN' if same else 'NOT SHOWN'))
    U = R[SIZES[0]]; go = len(U) > 1 and U[1]['share'] >= MIN
    d = dict(sample=bool(go), N=SIZES[0])
    if go: lo, hi = sorted(U[:2], key=lambda u: u['kurt_mean']); d.update(low=lo['kurt_mean'], high=hi['kurt_mean'], log_odds=hi['odds'] - lo['odds'])
    print('SAMPLE N = %d: %s' % (SIZES[0], 'YES' if go else 'NO')); json.dump(d, open(os.path.join(A.out, 'peaks.json'), 'w'))


def sampler():
    import step8_sampler as R
    R.Q.JOBS = [(FIELD, p, k, A.moves) for k in (11, 12, 13, 14) for p in R.S.PATTERNS]; R.Q.LENGTH = {FIELD: (A.moves, 4, A.skip)}; R.Q.moves_of = lambda a, j: j[3]
    return R


if A.what in ('run', 'analyze'): R = sampler(); S, JOBS = R.S, R.Q.JOBS


def run():
    if not json.load(open(os.path.join(A.out, 'peaks.json')))['sample']: print('NOT SAMPLED: no second state with a share of %.0f%% or more' % (100 * MIN)); return
    ok, t = 0, time.time()
    with ProcessPoolExecutor(A.workers) as ex:
        F = {ex.submit(R.one, (A, j, A.moves, R.TUNE)): j for j in JOBS}
        for f in as_completed(F):
            e = f.exception(); ok += not e; print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(S.base(A, F[f])), repr(e) if e else f.result()[1], time.time() - t), flush=True)
    print('%d of %d chains finished' % (ok, len(JOBS)), flush=True); sys.exit(ok < len(JOBS))


def shares(K, c, g):
    out, n = [], 0
    for k in K:
        st = 0
        for v in k:
            new = 1 if v > c + g else -1 if v < c - g else st
            n += new != st and st != 0; st = new
        out.append((k > c).mean())
    return np.array(out), n


def analyze():
    p = json.load(open(os.path.join(A.out, 'peaks.json')))
    if not p['sample']: print('NOT SAMPLED'); return
    c, g = (p['low'] + p['high']) / 2, min(.15, (p['high'] - p['low']) / 4); D = [np.load(S.base(A, j) + '.npz') for j in JOBS]
    logs = [dict(v.split('=') for v in str(d['log']).split() if '=' in v) for d in D]; acc = [float(l['accept']) for l in logs]; bad = max(np.abs(d['constraint_error']).max() for d in D)
    print('%d chains at N = %d | acceptance %.2f to %.2f | worst constraint error %.1e%s | failed solves %d, failed reversals %d' % (len(D), p['N'], min(acc), max(acc), bad, ' TOO LARGE' if bad > 1e-9 else '',
          sum(int(l['solve_fail']) for l in logs), sum(int(l['reverse_fail']) for l in logs)))
    raw = [d['kurt_fixed64'][A.skip:] for d in D]; K = [np.convolve(k, np.ones(50) / 50, 'valid') for k in raw]
    s, n = shares(K, c, g); m, e = s.mean(), s.std(ddof=1) / math.sqrt(len(s)); u, w = s[0::2], s[1::2]
    z = (u.mean() - w.mean()) / max(math.sqrt(u.var(ddof=1) / len(u) + w.var(ddof=1) / len(w)), 1e-12); ok = abs(z) <= 3 and n >= 10
    print('cut %.3f | share of the high state %.3f (standard error %.3f), %d switches | by chain %s' % (c, m, e, n, ' '.join('%.2f' % v for v in s)))
    print('patterns: l2prolate %.3f, l2oblate %.3f, z %+.1f | cut 0.05 lower %.3f, higher %.3f' % (u.mean(), w.mean(), z, shares(K, c - .05, g)[0].mean(), shares(K, c + .05, g)[0].mean()))
    k = np.concatenate([r[25:25 + len(v)] for r, v in zip(raw, K)]); h = np.concatenate(K) > c
    print('kurtosis: all %.3f; low state %s, high state %s; theory %.3f, %.3f' % (k.mean(), *('%.3f (sd %.3f)' % (k[q].mean(), k[q].std()) if q.any() else 'none' for q in (~h, h)), p['low'], p['high']))
    q = min(max(m, 1e-4), 1 - 1e-4); o, eo = math.log(q / (1 - q)), e / q / (1 - q); x = o - p['log_odds']
    print('H  share:  log odds sampled %+.2f (standard error %.2f), theory %+.2f   -> %s' % (o, eo, p['log_odds'], 'NOT DECIDED' if not ok else 'AGREES ROUGHLY' if abs(x) <= 1 else 'FAILS' if abs(x) > 1 + 2 * eo else 'NOT DECIDED'))
    with ProcessPoolExecutor(A.workers) as ex: X = list(ex.map(R.Q.field, [(A, FIELD, q) for q in range(5)]))
    for t in X: print('    %-9s mean %7.3f  sd %.3f  starts z %+.1f  corr %4.0f moves  dip %.4f  p %.3f' % (S.NAMES[t['q']], t['mean'], t['sd'], t['z'], t['corr'], t['dip'], t['p']))
    print('I  two states: %s' % ('SEEN' if min(t['p'] for t in X) <= .001 else 'NOT SEEN'))


if __name__ == '__main__': {'climb': climb, 'peaks': peaks, 'run': run, 'analyze': analyze}[A.what]()
