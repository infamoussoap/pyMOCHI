"""Step 15: 8 new plain chains for field 15 at N = 96, a second reference for the ladder.  Same method as step 10: 1,000 warm-up moves, 28,000 moves, the first 5,000 left out."""
import argparse, math, os, sys; os.environ['STEP8_N'] = '96'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, step8_sampler as R
from concurrent.futures import ProcessPoolExecutor
A = argparse.Namespace(out=os.path.join(R.S.ROOT, 'results', 'step15', 'plain96'), scale=1); M = int(os.environ.get('MOVES', 28000)); T = int(os.environ.get('TUNE', 1000)); SKIP = min(500, M // 40)
J = [(15, p, k, M) for k in (21, 22, 23, 24) for p in R.S.PATTERNS]
if __name__ == '__main__':
    os.makedirs(A.out, exist_ok=True)
    with ProcessPoolExecutor(8) as ex: list(ex.map(R.one, [(A, j, M, T) for j in J]))
    z = R.S.model(); E = float(z.energy(R.blob_field(z, 3015))); s = []
    for j in J: c = np.load(R.S.base(A, j) + '.npz')['coef'].astype(float)[SKIP:]; s.append((100 * (c[:, 8:15] ** 2).sum(1) / 24 / E > 4.42).mean())
    s = np.array(s); print('PLAIN N = 96, new chains: share with q3 above 4.42: %.3f (standard error %.3f) | by chain %s' % (s.mean(), s.std(ddof=1) / math.sqrt(len(s)), ' '.join('%.2f' % v for v in s)))
