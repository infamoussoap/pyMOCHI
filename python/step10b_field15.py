"""Step 10, addition: vortex field 15 at N = 72 and 80.  Rules, written before the chains: results/step10/CRITERIA_N72_N80.txt.
  python3 python/step10b_field15.py run|analyze --N 72 --workers 8        same options as step10_field15.py
  python3 python/step10b_field15.py summary                               rules F and G"""
import json, math, os
import step10_field15 as T
T.PEAKS[80] = 7.321, 7.886
CUT = {72: 7.251 + .2825, 80: 7.321 + .2825}
T.cut = lambda n: CUT[n]


def analyze():
    T.analyze()
    f = os.path.join(T.A.out, 'field15_N%d.json' % T.A.N); d = json.load(open(f))
    X = [T.np.load(T.S.base(T.A, j) + '.npz')['kurt_fixed64'][T.A.skip:].mean() for j in T.JOBS]
    T.A.surrogates = 0
    d.update(mean=float(T.np.mean(X)), mean_se=float(T.np.std(X, ddof=1) / math.sqrt(len(X))), z=[T.Q.field((T.A, 15, q))['z'] for q in range(5)])
    with open(f, 'w') as h: json.dump(d, h)
    print('mean kurtosis %.3f (standard error %.3f); starts z %s' % (d['mean'], d['mean_se'], ' '.join('%+.1f' % v for v in d['z'])))


def summary():
    a, b = (json.load(open(os.path.join(T.A.out, 'field15_N%d.json' % n))) for n in (72, 80))
    two, off = min(a['dip_p']) <= .001, abs(a['mean'] - 7.251) > .15
    print('F  one state at 72:  mean kurtosis %.3f, theory 7.251; smallest dip p %.3f; largest starts z %.1f   -> %s' % (a['mean'], min(a['dip_p']), max(map(abs, a['z'])),
          'FAILS' if two or off else 'NOT DECIDED' if max(map(abs, a['z'])) > 3 else 'HOLDS'))
    x, e = b['share'] - a['share'], math.hypot(a['se'], b['se'])
    print('G  rare at 80:  share above the cut %.4f at 80, %.4f at 72, excess %+.4f (standard error %.4f); theory 0.006   -> %s' % (b['share'], a['share'], x, e,
          'HOLDS' if x + 2 * e < .05 else 'FAILS' if x - 2 * e > .05 else 'NOT DECIDED'))


if __name__ == '__main__': {'run': T.run, 'analyze': analyze, 'summary': summary}[T.A.what]()
