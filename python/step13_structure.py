"""Step 13: strongest vortices, energy by scale and whole pattern at N = 256, samples against both theories.  Rules, written first: results/step13/CRITERIA.txt.
  python3 python/step13_structure.py flows   --workers 8     freezes both theories' flows in flows_n256.json; opens no chain
  python3 python/step13_structure.py test                    repeats fields 1, 4 and 15 at N = 128 with this code; must equal the saved results of beyond-kurtosis
  python3 python/step13_structure.py compare --workers 8     the 16 fields at N = 256, then the report; needs flows_n256.json and the 48 chains of step 8
--beyond is the folder that holds theory_flows.json and res.tgz of the N = 32 to 128 comparison."""
import argparse, csv, glob, json, math, os, subprocess, sys, tarfile
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.join(ROOT, 'python'))
P = argparse.ArgumentParser(); P.add_argument('what', choices=['flows', 'test', 'compare', 'report', 'mrs', 'field']); P.add_argument('x', nargs='*'); P.add_argument('--workers', type=int, default=8)
P.add_argument('--out', default=os.path.join(ROOT, 'results', 'step13')); P.add_argument('--beyond', default=os.path.join(ROOT, 'results', 'beyond_kurtosis'))
P.add_argument('--chains', default=os.path.join(ROOT, 'results', 'step8')); P.add_argument('--chains128', default=os.path.join(ROOT, 'results', 'step7'))
P.add_argument('--climbs', default=os.path.join(ROOT, 'results', 'step8_theory')); P.add_argument('--prediction', default=os.path.join(ROOT, 'cloud', 'step8_prediction.csv'))
SKIP256 = {15: 3000}; FLOWS = 'flows_n256.json'; CUT2 = 5.944


def import_numpy():
    global np
    import numpy as np


def predicted(a):
    with open(a.prediction) as f: return {(int(r['field']), k): float(r[q]) for r in csv.DictReader(f) for k, q in (('matrix', 'matrix_theory'), ('mrs', 'standard_theory'))}


def mrs(a):
    """the best MRS peak from two made-up patterns"""
    import_numpy(); import step9_climbs as C
    T, s, best = C.T, int(a.x[0]), None; z, lam, E = C.problem('B', 256, s); m = T.MRS(z, lam)
    for k in (1, 3):
        w = T.pattern(k, E); r = C.search(m, w * math.sqrt(E / T.energy(w)), E, 256, 4)
        if r and not r[-1]['rising'] and (best is None or r[-1]['S'] > best['S']): best = r[-1]
    print(json.dumps(dict(N=256, field=s, theory='mrs', kurtosis_deg20=best['kurt_mean'], w=[float(v) for v in best['w']])))


def flows(a):
    """matrix: ten fields and the second state of field 2 from matrix_from_cloud.json (degrees 1 to 16, times 10,000), six from this machine's own climbs"""
    import_numpy(); import step6_theory as T
    out = os.path.join(a.out, FLOWS)
    if os.path.exists(out): sys.exit('%s exists already; the flows are frozen' % FLOWS)
    F = []; have = json.load(open(os.path.join(a.out, 'matrix_from_cloud.json')))
    for k, v in have.items(): F.append(dict(N=256, field=int(k.rstrip('b')), theory='matrix' + ('_second' if k[-1] == 'b' else ''), w=[x / 1e4 for x in v]))
    for s in sorted(set(range(1, 17)) - {int(k.rstrip('b')) for k in have}):
        d = json.load(open(os.path.join(a.climbs, 's%d.json' % s))); d = d if 'w' in d else d['sizes']['256']
        if d['rising']: sys.exit('field %d is not at a peak' % s)
        F.append(dict(N=256, field=s, theory='matrix', w=d['w']))
    with ThreadPoolExecutor(a.workers) as ex:
        R = list(ex.map(lambda s: subprocess.run([sys.executable, os.path.abspath(__file__), 'mrs', str(s)], capture_output=True, text=True), range(1, 17)))
    for r in R:
        if r.returncode: sys.exit(r.stderr)
        F.append(json.loads(r.stdout.splitlines()[-1]))
    Y, deg = T.fine(16); K = len(deg); sm = np.exp(-deg * (deg + 1.) / 64); want = predicted(a); want[2, 'matrix_second'] = 5.776; bad = 0
    for f in F:
        g = Y @ (np.array(f['w'])[:K] * sm); f['kurtosis_deg20'] = k = float(T.FW @ g ** 4 / (T.FW @ g ** 2) ** 2); p = want[f['field'], f['theory']]; bad += abs(k - p) > .01
        f['w'] = [float('%.8g' % v) for v in f['w']]; print('%2d %-13s kurtosis %.4f, predicted %.3f%s' % (f['field'], f['theory'], k, p, '' if abs(k - p) <= .01 else '  DIFFERENT'))
    if bad or len(F) != 33: sys.exit('STOP: %d flows, %d do not repeat the prediction; nothing saved' % (len(F), bad))
    with open(out + '.part', 'w') as f: json.dump(dict(flows=F), f)
    os.replace(out + '.part', out); print('FLOWS FROZEN')


def field(a):
    """compare.py itself, with its two readers of chains and flows replaced"""
    import_numpy(); N, s, out = int(a.x[0]), int(a.x[1]), a.x[2]; second = len(a.x) > 3
    script = os.path.join(ROOT, 'analysis', 'beyond_kurtosis', 'compare.py')
    with open(script) as stream:
        head, body = stream.read().split("if __name__ == '__main__':")

    sys.argv = [script, str(N), str(s), out]
    g = dict(__name__='compare', __file__=script)
    exec(compile(head, script, 'exec'), g)

    if N == 256: files, skip, src = os.path.join(a.chains, 'B_N256_seed%d_*.npz' % s), SKIP256.get(s, 1000), os.path.join(a.out, FLOWS)
    else: files, skip, src = os.path.join(a.chains128, 'B_N128_seed%d_*.npz' % s), 5000 if s == 15 else 500, os.path.join(a.beyond, 'theory_flows.json')
    L = sorted(glob.glob(files)); need = (8 if s == 15 else 4 if s in (4, 8, 10, 11, 13) else 2) if N == 256 else len(L)
    if len(L) != need or not L: sys.exit('STOP: %d chains of field %d, expected %d' % (len(L), s, need))
    g['states'] = lambda: [(d['coef'].astype(float)[skip // 10:], 'prolate' in f, d['kurt_fixed64'][skip:].mean()) for f in L for d in [np.load(f)]]
    J = json.load(open(src))['flows']
    def theory(kind):
        d, = [q for q in J if (q['N'], q['field'], q['theory']) == (N, s, kind + ('_second' if second and kind == 'matrix' else ''))]
        return np.array(d['w'])[:g['K']], d['kurtosis_deg20']
    g['theory'] = theory; g['__name__'] = '__main__'; exec(compile("if __name__ == '__main__':" + body, 'compare.py', 'exec'), g)


def call(a, *x): return subprocess.run([sys.executable, os.path.abspath(__file__), 'field', *map(str, x), '--out', a.out, '--beyond', a.beyond, '--chains', a.chains, '--chains128', a.chains128], capture_output=True, text=True)


def old(a, N, s):
    import io
    with tarfile.open(os.path.join(a.beyond, 'res.tgz')) as t: return dict(np.load(io.BytesIO(t.extractfile('res/%d_%d.npz' % (N, s)).read())))


def errors(r):
    tv = lambda k: .5 * (abs(r['share_' + k] - r['share_s']).sum() + abs(r['share_' + k].sum() - r['share_s'].sum()))
    return {k: np.array([abs(r['max_' + k] - r['max_s']), abs(r['min_' + k] - r['min_s']), tv(k), r['pat_' + k], abs(r['max_' + k] - r['max_m']), abs(r['min_' + k] - r['min_m'])], float) for k in ('matrix', 'mrs')}


def test(a):
    import_numpy(); os.makedirs(a.out, exist_ok=True); worst = 0
    for s in (1, 4, 15):
        o = os.path.join(a.out, 'test128_%d.npz' % s); r = call(a, 128, s, o)
        if r.returncode: sys.exit(r.stderr)
        n, b = errors(dict(np.load(o))), errors(old(a, 128, s)); d = max(abs(n[k] - b[k]).max() for k in n); worst = max(worst, d); print('field %d: largest difference %.1e' % (s, d))
    print('TEST PASSED' if worst < 1e-3 else 'TEST FAILED')


def compare(a):
    if not os.path.exists(os.path.join(a.out, FLOWS)): sys.exit('STOP: freeze the flows first')
    n = len(glob.glob(os.path.join(a.chains, 'B_N256_seed*.npz')))
    if n != 48: sys.exit('STOP: %d of 48 chains are there' % n)
    J = [(256, s, os.path.join(a.out, '256_%d.npz' % s)) for s in range(1, 17)] + [(256, 2, os.path.join(a.out, '256_2_second.npz'), 'second')]; first = J.pop(0); R = [call(a, *first)]     # the first one makes the table of rotations
    with ThreadPoolExecutor(a.workers) as ex: R += list(ex.map(lambda j: call(a, *j), J))
    for r in R:
        if r.returncode: sys.exit(r.stderr)
    report(a)


def report(a):
    import_numpy(); F = [s for s in range(1, 17) if s != 2]; load = lambda s: dict(np.load(os.path.join(a.out, '256_%s.npz' % s))); R = {s: load(s) for s in range(1, 17)}
    names = 'positive vortex', 'negative vortex', 'energy by scale', 'whole pattern', 'positive, average pattern', 'negative, average pattern'
    E = {s: errors(R[s]) for s in R}; O = {s: errors(old(a, 128, s)) for s in R}; wins = []
    print('field  %s   noise' % '   '.join('%-17s' % n for n in names[:4]))
    for s in R: print('%4d   %s   %.3f%s%s' % (s, '   '.join('%.4f / %.4f  ' % (E[s]['matrix'][q], E[s]['mrs'][q]) for q in range(4)), R[s]['floor'], '  at the noise' if E[s]['matrix'][3] < R[s]['floor'] else '', '  (apart, not in any test)' if s == 2 else ''))
    word = lambda m, e: 'CLOSING' if m < -2 * e else 'GROWING' if m > 2 * e else 'LEVEL'
    print('\n15 fields without field 2, matrix / MRS')
    for q, n in enumerate(names):
        m, r = (np.array([E[s][k][q] for s in F]) for k in ('matrix', 'mrs')); w = int((m < r).sum()); wins.append(w >= 13); t = []
        for k in ('matrix', 'mrs'): d = np.array([E[s][k][q] - O[s][k][q] for s in F]); e = d.std(ddof=1) / math.sqrt(len(d)); t.append('%s %+.4f (se %.4f) %s' % (k, d.mean(), e, word(d.mean(), e)))
        print('%-26s %.4f / %.4f   closer in %d of 15 %s   change from N = 128: %s' % (n, m.mean(), r.mean(), w, 'WINS' if wins[-1] else 'does not win', ', '.join(t)))
    print('\nVERDICT: %s; vortex measures %s' % ('BROAD, the matrix theory wins all four' if all(wins[:4]) else 'NOT BROAD, %d of 4 won' % sum(wins[:4]), 'safe' if wins[0] == wins[4] and wins[1] == wins[5] else 'NOT safe, the average pattern disagrees'))
    b = errors(load('2_second'))['matrix']; print('\nfield 2 apart: matrix flow with kurtosis 6.113 %s; second flow, 5.776 %s; MRS %s' % tuple(' '.join('%.4f' % v for v in x[:4]) for x in (E[2]['matrix'], b, E[2]['mrs'])))
    up = []
    for f in sorted(glob.glob(os.path.join(a.chains, 'B_N256_seed2_*.npz'))): k = np.load(f)['kurt_fixed64'][1000:]; k = k[:len(k) // 50 * 50].reshape(-1, 50).mean(1); up.append((k > CUT2).mean())
    print('field 2: share of time above %.3f, by chain: %s' % (CUT2, ' '.join('%.2f' % v for v in up)))


if __name__ == '__main__': A = P.parse_args(); globals()[A.what](A)
