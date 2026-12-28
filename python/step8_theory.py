"""Step 8, theory: both theories' most likely states at N = 256, followed from the states found at N = 96 in step 6.

  python3 python/step8_theory.py N96_DIR OUT_DIR [workers]         needs numpy and python-flint, about 2 GB of memory per worker

For every different local maximum at N = 96 (step 6), Newton's method of step6_theory.finish is applied at N = 128, 160 and 256, each time starting from
the last two sizes extrapolated in 1/N.  If the state found is only a saddle, the search steps off it along its rising direction and climbs to a maximum.
Where two maxima remain, the one with the larger odds is the prediction.
kurt = kurtosis of the most likely field, smoothing exp(-l(l+1)/64), as in steps 6 and 7.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step6_theory as T

SIZES = 128, 160, 256
BITS = {96: 2300, 128: 2950, 160: 4000, 256: 7400}              # working precision to start from; raised by itself if too low
STATES = [('mrs', s, k) for s, k in zip(range(1, 17), (0, 0, 3, 2, 0, 2, 1, 0, 0, 1, 0, 2, 2, 1, 4, 3))] + [('matrix', 15, 2)] + \
         [('matrix', s, k) for s, k in zip(range(1, 17), (2, 2, 0, 2, 0, 2, 2, 3, 0, 1, 1, 0, 2, 2, 4, 0))] + [('matrix', 2, 1)]


def follow(x):
    kind, s, k, src, out = x; f = os.path.join(out, '%s_seed%d_start%d.json' % (kind, s, k)); t0 = time.time()
    if os.path.exists(f) and 'lost' not in json.load(open(f)):
        return json.load(open(f))
    d = json.load(open(os.path.join(src, '%s_N96_seed%d_start%d.json' % (kind, s, k))))['found'][-1]; w = np.array(d['w'])
    P = [(96, d['b'] * w / T.LAM, d['b'])]; R = dict(kind=kind, field=s, start=k, sizes={'96': dict(kurt=d['kurt_mean'], odds=d['S'] + d['fluct'])})
    P[0][1][T.DEG == 1] = 0
    for N in SIZES:
        z, lam, E = T.problem(N, s); m = T.MODELS[kind](z, lam); m.bits = BITS[N]
        h, b = P[-1][1:]; stepped = False
        if len(P) > 1:
            u = (1 / N - 1 / P[-1][0]) / (1 / P[-1][0] - 1 / P[-2][0]); h, b = h + u * (h - P[-2][1]), b + u * (b - P[-2][2])
        q = T.finish(m, h, b, E)
        if q is None:
            R['lost'] = N; break
        for c in range(6):
            h, b, G, w, C = q; e, v = T.curvature(b, w, C); up = int((e > 1e-6 * abs(e[-1])).sum())
            if not up:
                break
            print(kind, s, k, N, 'saddle, kurt %.4f, rising %d | %.0f s' % (T.layout(w)['kurt_mean'], up, time.time() - t0), flush=True)
            x = w + .05 * 2 ** c * np.linalg.norm(w) * v[:, 0]; q = T.finish(m, *T.climb(m, x * math.sqrt(E / T.energy(x)), E, 4)[:2], E); stepped = True
            if q is None:
                break
        if q is None:
            R['lost'] = N; break
        R['sizes'][str(N)] = dict(kurt=T.layout(w)['kurt_mean'], rising=up, S=float((G - h @ w) * N * N), odds=float((G - h @ w) * N * N + T.fluctuation(b, w, C)), b=float(b), w=w.tolist(), seconds=time.time() - t0)
        P = [] if stepped else P; P.append((N, h, b))           # after a change of state, do not extrapolate across it
        print(kind, s, k, N, 'kurt %.4f rising %d odds %.3f | %.0f s' % (R['sizes'][str(N)]['kurt'], up, R['sizes'][str(N)]['odds'], time.time() - t0), flush=True)
        if up:
            R['lost'] = N; break
    json.dump(R, open(f, 'w'))
    return R


if __name__ == '__main__':
    src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        for f in as_completed([ex.submit(follow, (*x, src, out)) for x in STATES]):
            r = f.result(); print('DONE', r['kind'], r['field'], r['start'], 'LOST at %d' % r['lost'] if 'lost' in r else '', flush=True)
    print('ALL DONE')
