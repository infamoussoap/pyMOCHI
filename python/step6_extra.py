"""Two follow-ups to step 6, decided after its analysis (exploratory):
1. the dip test of step6_sampler.py on field 15's eight long chains, which the first analysis did only for its two short chains;
2. four long chains of field 11, whose two short chains disagreed.
    python step6_extra.py --workers 8
"""
import argparse, math, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step6_sampler import NAMES, PATTERNS, ROOT, EVERY, _one, act, dip, read, surrogate

LONG = {s: [(s, p, k, 7000) for k in ks for p in PATTERNS] for s, ks in ((15, (1, 2, 3, 4)), (11, (1, 2)))}


def test(x):
    a, s, q = x
    X = [read(a, j)[0][:, q] for j in LONG[s]]; rng = np.random.default_rng([8, s, q]); d = dip(np.concatenate(X))
    sur = [dip(np.concatenate([surrogate(v, rng) for v in X])) for _ in range(a.surrogates)]
    return d, (1 + sum(v >= d for v in sur)) / (1 + a.surrogates)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--workers', type=int, default=8); p.add_argument('--surrogates', type=int, default=999); p.add_argument('--moves', type=int, default=7000)
    p.add_argument('--step3', default=os.path.join(ROOT, 'results', 'step3')); p.add_argument('--out', default=os.path.join(ROOT, 'results', 'step6')); a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        for j, r in ex.map(_one, [(a, j, a.moves, 300) for j in LONG[11]]):
            print(j, r, flush=True)
        for s in LONG:
            R = list(ex.map(test, [(a, s, q) for q in range(5)])); X = [read(a, j)[0] for j in LONG[s]]
            print('\nfield %d, %d long chains' % (s, len(X)))
            for q, nm in enumerate(NAMES):
                m = np.array([x[:, q].mean() for x in X]); e = np.array([math.sqrt(x[:, q].var() * act(x[:, q]) / len(x)) for x in X])
                g = m[0::2].mean() - m[1::2].mean(); se = math.sqrt((e ** 2).sum()) / len(X[0::2])
                print('    %-9s chain means %s | gap %+.3f (z %+.1f) | corr up to %4.0f moves | dip %.4f  p %.3f' % (nm, ' '.join('%.3f' % v for v in m), g, g / se, max(act(x[:, q]) for x in X) * EVERY, *R[q]))
    print('EXTRA DONE')
