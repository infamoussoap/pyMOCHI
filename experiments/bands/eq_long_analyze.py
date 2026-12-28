"""Memory of the kurtosis at equilibrium from the long N = 64 flows (results/eq_long).
Fixed beforehand: smoothing 64, averages over 100 time units, the sampler's own mean for each field, autocovariance pooled over
fields, time to 1/e, bootstrap over fields.  The version with each run's own mean is shown beside it."""
import os, numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'results')
def col(f, c):
    with open(f) as h: names = h.readline().strip().split(',')
    return np.loadtxt(f, delimiter=',', skiprows=1, usecols=names.index(c))
S = range(1, 33); X = []; mu = []; two = []; err = []
for s in S:
    p = []; k = 1
    while os.path.exists(f'{R}/eq_long/N64_seed{s}_part{k}_final.bin'):
        f = f'{R}/eq_long/N64_seed{s}_part{k}.csv'; x = col(f, 'kurt_fixed64'); err.append(np.abs(col(f, 'energy_error')).max()); p.append(x if k == 1 else x[1:]); k += 1
    X.append(np.concatenate(p)); e = [col(f'{R}/step2_gcp/N64_seed{s}_eq{i}.csv', 'kurt_fixed64').mean() for i in (0, 1)]; mu.append(np.mean(e)); two.append(e[1] - e[0])
n = min(map(len, X)); print('fields', len(X), 'records', sorted(set(map(len, X))), 'time', 5 * (n - 1), 'max energy error in a part', max(err), 'two chains differ by', np.std(two))
X = np.array([x[:n] for x in X]); mu = np.array(mu); W = 20; L = 6000
Y = np.array([np.convolve(x, np.ones(W) / W, 'valid') for x in X])
def acov(Z, m):
    z = Z - m[:, None]; q = z.shape[1]; f = np.fft.rfft(z, 2 * q, axis=1); return np.fft.irfft(f * np.conj(f), axis=1)[:, :L] / np.arange(q, q - L, -1)
def cross(c, lev):
    k = np.nonzero(c <= lev * c[0])[0]; return 5. * k[0] if len(k) else np.inf
rng = np.random.default_rng(0); I = rng.integers(0, 32, (4000, 32)); I = np.array([np.bincount(i, minlength=32) for i in I]) / 32.
def show(name, C):
    B = I @ C; out = []
    for lev, nm in ((.5, '1/2'), (np.exp(-1), '1/e'), (.2, '1/5')):
        b = np.array([cross(c, lev) for c in B]); lo, hi = np.sort(b)[[100, 3899]]; out.append(f'{nm} {cross(C.mean(0), lev):.0f} [{lo:.0f}, {hi:.0f}]')
    print(f'{name:34s}', ' | '.join(out))
C = acov(Y, mu); show('PRIMARY sampler mean', C); show('own mean of each run', acov(Y, Y.mean(1)))
d = Y.mean(1) - mu; show('sampler mean + common offset', acov(Y, mu + d.mean()))
h = Y.shape[1] // 2; show('sampler mean, first half', acov(Y[:, :h], mu)); show('sampler mean, second half', acov(Y[:, h:], mu))
show('sampler mean, fields 1-16', np.repeat(C[:16], 2, 0)); show('sampler mean, fields 17-32', np.repeat(C[16:], 2, 0))
c = C.mean(0); print('autocorrelation', [(5 * k, round(c[k] / c[0], 3)) for k in (0, 40, 100, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000)])
print('flow mean minus sampler mean %.4f, standard error %.4f' % (d.mean(), d.std(ddof=1) / 32 ** .5), 'by sixth of the run', (np.array([y.mean(1) - mu for y in np.array_split(Y, 6, axis=1)]).mean(1)).round(4))
ch = [((col(f'{R}/step2_gcp/N64_seed{s}_eq0.csv', 'kurt_fixed64') - m) ** 2).mean() for s, m in zip(S, mu)]
r = np.array([((x - m) ** 2).mean() for x, m in zip(X, mu)]); print('variance, unaveraged: flow %.4f, sampler %.4f' % (r.mean(), np.mean(ch)))
print('per-field offset', d.round(3).tolist())
print('per-field variance flow', r.round(4).tolist()); print('per-field variance sampler', np.round(ch, 4).tolist())
