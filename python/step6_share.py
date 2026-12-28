"""Follow-up to step 6 (decided after its analysis): how much of the time field 15 spends in its high state at N = 96.
The eight chains of 7,000 moves still depended on their starts.  Eight new chains of 28,000 moves, four from each pattern; the first 5,000 moves are left out.
Same definition as step6_sampler.py: 50-move mean of the kurtosis above 7.75; a switch needs a crossing from below 7.6 to above 7.9 or back.
    python step6_share.py --workers 8
"""
import argparse, math, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from step6_sampler import PATTERNS, ROOT, _one, base

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--workers', type=int, default=8); p.add_argument('--moves', type=int, default=28000); p.add_argument('--skip', type=int, default=5000)
    p.add_argument('--step3', default=os.path.join(ROOT, 'results', 'step3')); p.add_argument('--out', default=os.path.join(ROOT, 'results', 'step6')); a = p.parse_args()
    J = [(15, q, k, a.moves) for k in (5, 6, 7, 8) for q in PATTERNS]
    with ProcessPoolExecutor(a.workers) as ex:
        for j, r in ex.map(_one, [(a, j, a.moves, 300) for j in J]):
            print(j, r, flush=True)
    share, total = [], 0
    for j in J:
        k = np.convolve(np.load(base(a, j) + '.npz')['kurt_fixed64'][a.skip:], np.ones(50) / 50, 'valid'); st = n = 0
        for v in k:
            new = 1 if v > 7.9 else -1 if v < 7.6 else st
            n += new != st and st != 0; st = new
        h = k > 7.75; share.append(h.mean()); total += n
        print('%-9s %d: share %.3f, first half %.3f, second half %.3f, %d switches' % (j[1], j[2], h.mean(), h[:len(h) // 2].mean(), h[len(h) // 2:].mean(), n))
    s = np.array(share); m, e = s.mean(), s.std(ddof=1) / math.sqrt(len(s)); x, y = s[0::2], s[1::2]
    print('share of the high state %.3f (standard error %.3f), %d switches; log odds %+.2f (standard error %.2f)' % (m, e, total, math.log(m / (1 - m)) if 0 < m < 1 else math.nan, e / max(m * (1 - m), 1e-9)))
    print('l2prolate %.3f, l2oblate %.3f, difference %+.3f (standard error %.3f)' % (x.mean(), y.mean(), x.mean() - y.mean(), math.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))))
    print('SHARE DONE')
