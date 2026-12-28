"""Step 10: how much of the time vortex field 15 spends in its high state at N = 104, 112 and 88.  Rules, written before the chains: results/step10/CRITERIA.txt.

  python3 python/step10_field15.py run     --N 104 --workers 8      8 chains; finished ones are skipped, so repeat it to resume
  python3 python/step10_field15.py analyze --N 104 --workers 8      one N; writes field15_N104.json
  python3 python/step10_field15.py summary                          rules A to D over all N

Same sampler, starting patterns and quantities as steps 6 to 8, tuned by dual averaging as in step 8."""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
P = argparse.ArgumentParser(); P.add_argument('what', choices=['run', 'analyze', 'summary']); P.add_argument('--N', type=int, default=104); P.add_argument('--workers', type=int, default=8)
P.add_argument('--moves', type=int, default=28000); P.add_argument('--skip', type=int, default=5000); P.add_argument('--out'); P.add_argument('--surrogates', type=int, default=999)
P.add_argument('--chains', default='11,12,13,14', help='chain numbers; 5,6,7,8 with --N 96 --out results/step6 repeats the analysis of step 6')
A = P.parse_args(); os.environ['STEP8_N'] = str(A.N)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import step8_sampler as R
S, Q = R.S, R.Q
A.out = A.out or os.path.join(S.ROOT, 'results', 'step10'); A.scale = 1
PEAKS = {88: (7.366, 7.975), 96: (7.427, 8.005), 104: (7.487, 7.996), 112: (7.538, 7.959)}
THEORY = {88: -3.418, 96: -1.14, 104: .373, 112: 1.358}                        # log odds high : low, step 9
SAMPLED96 = .36, .04
JOBS = [(15, p, int(k), A.moves) for k in A.chains.split(',') for p in S.PATTERNS]
Q.JOBS, Q.LENGTH = JOBS, {15: (A.moves, 4, A.skip)}; Q.moves_of = lambda a, j: j[3]
cut = lambda n: sum(PEAKS[n]) / 2 if n in PEAKS and n != 96 else 7.75      # 7.75 at N = 96, as in step 6


def run():
    os.makedirs(A.out, exist_ok=True); ok, t = 0, time.time()
    with ProcessPoolExecutor(A.workers) as ex:
        F = {ex.submit(R.one, (A, j, A.moves, R.TUNE)): j for j in JOBS}
        for f in as_completed(F):
            e = f.exception(); ok += not e
            print('%s%s | %s | %.0f s' % ('FAILED ' if e else '', os.path.basename(S.base(A, F[f])), repr(e) if e else f.result()[1], time.time() - t), flush=True)
    print('N = %d: %d of %d chains finished' % (A.N, ok, len(JOBS)), flush=True)
    sys.exit(ok < len(JOBS))


def shares(K, c):
    out, n = [], 0
    for k in K:
        st = 0
        for v in k:
            new = 1 if v > c + .15 else -1 if v < c - .15 else st
            n += new != st and st != 0; st = new
        out.append((k > c).mean())
    return np.array(out), n


def analyze():
    D = [np.load(S.base(A, j) + '.npz') for j in JOBS]; c = cut(A.N)
    logs = [dict(v.split('=') for v in str(d['log']).split() if '=' in v) for d in D]; acc = [float(l['accept']) for l in logs]; bad = max(np.abs(d['constraint_error']).max() for d in D)
    print('%d chains at N = %d | acceptance %.2f to %.2f | worst constraint error %.1e%s | failed solves %d, failed reversals %d' % (len(D), A.N, min(acc), max(acc), bad, ' TOO LARGE' if bad > 1e-9 else '',
          sum(int(l.get('solve_fail', 0)) for l in logs), sum(int(l.get('reverse_fail', 0)) for l in logs)))
    raw = [d['kurt_fixed64'][A.skip:] for d in D]; K = [np.convolve(k, np.ones(50) / 50, 'valid') for k in raw]
    s, n = shares(K, c); m, e = s.mean(), s.std(ddof=1) / math.sqrt(len(s)); u, w = s[0::2], s[1::2]
    z = (u.mean() - w.mean()) / max(math.sqrt(u.var(ddof=1) / len(u) + w.var(ddof=1) / len(w)), 1e-12)
    print('cut %.3f | share of the high state %.3f (standard error %.3f), %d switches | by chain %s' % (c, m, e, n, ' '.join('%.2f' % v for v in s)))
    print('patterns: l2prolate %.3f, l2oblate %.3f, z %+.1f | cut 0.05 lower %.3f, higher %.3f' % (u.mean(), w.mean(), z, shares(K, c - .05)[0].mean(), shares(K, c + .05)[0].mean()))
    k = np.concatenate([r[25:25 + len(v)] for r, v in zip(raw, K)]); h = np.concatenate(K) > c
    st = [(float(k[q].mean()), float(k[q].std())) if q.any() else None for q in (~h, h)]
    print('kurtosis: low state %s, high state %s; theory %s' % (*('%.3f (sd %.3f)' % x if x else 'none' for x in st), PEAKS.get(A.N)))
    with ProcessPoolExecutor(A.workers) as ex: T = list(ex.map(Q.field, [(A, 15, q) for q in range(5)]))
    for t in T: print('    %-9s mean %7.3f  sd %.3f  starts z %+.1f  corr %4.0f moves  dip %.4f  p %.3f' % (S.NAMES[t['q']], t['mean'], t['sd'], t['z'], t['corr'], t['dip'], t['p']))
    print('E  two states: %s' % ('SEEN' if min(t['p'] for t in T) <= .001 else 'NOT SEEN'))
    with open(os.path.join(A.out, 'field15_N%d.json' % A.N), 'w') as f:
        json.dump(dict(N=A.N, cut=c, share=m, se=e, switches=n, starts_z=z, chains=list(s), states=st, decided=bool(abs(z) <= 3 and n >= 10), dip_p=[t['p'] for t in T]), f)


def summary():
    d = {n: json.load(open(os.path.join(A.out, 'field15_N%d.json' % n))) for n in (88, 104, 112)}; d[96] = dict(share=SAMPLED96[0], se=SAMPLED96[1], decided=True)
    m, e = {n: d[n]['share'] for n in d}, {n: d[n]['se'] for n in d}; o, eo = {}, {}
    print('  N   share (se)      log odds (se)    theory   sampled - theory')
    for n in sorted(d):
        p = min(max(m[n], 1e-4), 1 - 1e-4); o[n] = math.log(p / (1 - p)); eo[n] = e[n] / p / (1 - p)
        print('%3d   %.3f (%.3f)   %+.2f (%.2f)    %+.2f    %+.2f%s' % (n, m[n], e[n], o[n], eo[n], THEORY[n], o[n] - THEORY[n], '' if d[n]['decided'] else '   NOT DECIDED (starts or switches)'))
    ok = all(d[n]['decided'] for n in d); r, se = m[112] - m[88], math.hypot(e[112], e[88]); up = m[88] < m[96] < m[104] < m[112]
    print('A  takeover:   %s' % ('NOT DECIDED' if not ok else 'HOLDS' if up and r > 3 * se else 'FAILS' if r <= 2 * se else 'PARTLY'))
    t = (m[104] - .5) / e[104]; print('B  lead at 104: %s' % ('NOT DECIDED' if not d[104]['decided'] or abs(t) <= 2 else 'HOLDS' if t > 0 else 'FAILS'))
    x = {n: o[n] - THEORY[n] for n in (88, 104, 112)}
    for n in x: print('C  share at %d: %s' % (n, 'NOT DECIDED' if not d[n]['decided'] else 'AGREES ROUGHLY' if abs(x[n]) <= 1 else 'FAILS' if abs(x[n]) > 1 + 2 * eo[n] else 'NOT DECIDED'))
    print('D  same side:  %s' % ('NOT DECIDED' if not ok else 'FAILS' if any(x[n] < -2 * eo[n] for n in x) else 'HOLDS' if all(x[n] > 2 * eo[n] for n in x) else 'NOT DECIDED'))


if __name__ == '__main__': {'run': run, 'analyze': analyze, 'summary': summary}[A.what]()
