"""Follow-up chosen AFTER seeing the result: is the long memory at N = 64 due to two fields (15 and 28)?"""
import os, numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'results')
def col(f, c):
    with open(f) as h: names = h.readline().strip().split(',')
    return np.loadtxt(f, delimiter=',', skiprows=1, usecols=names.index(c))
S = list(range(1, 33)); X = []; E = []
for s in S:
    p = [col(f'{R}/eq_long/N64_seed{s}_part{k}.csv', 'kurt_fixed64') for k in range(1, 7)]
    X.append(np.concatenate([p[0]] + [x[1:] for x in p[1:]])); E.append(np.concatenate([col(f'{R}/step2_gcp/N64_seed{s}_eq{i}.csv', 'kurt_fixed64') for i in (0, 1)]))
X = np.array(X); mu = np.array([e.mean() for e in E]); sv = np.array([e.var() for e in E]); L = 6000
Y = np.array([np.convolve(x, np.ones(20) / 20, 'valid') for x in X])
def acov(Z, m):
    z = Z - m[:, None]; q = z.shape[1]; f = np.fft.rfft(z, 2 * q, axis=1); return np.fft.irfft(f * np.conj(f), axis=1)[:, :L] / np.arange(q, q - L, -1)
def cross(c, lev=np.exp(-1)):
    k = np.nonzero(c <= lev * c[0])[0]; return 5. * k[0] if len(k) else np.inf
rng = np.random.default_rng(0)
def show(name, C):
    n = len(C); b = np.sort([cross(C[i].mean(0)) for i in rng.integers(0, n, (2000, n))]); print(f'{name:44s} fields {n}  1/e {cross(C.mean(0)):.0f} [{b[50]:.0f}, {b[1949]:.0f}]')
C = acov(Y, mu); keep = np.array([s not in (15, 28) for s in S])
show('all fields', C); show('without 15 and 28', C[keep]); show('each field weighted by 1/sampler variance', C / sv[:, None])
show('same, without 15 and 28', (C / sv[:, None])[keep])
print('per-field 1/e time', {s: cross(c) for s, c in zip(S, C)})
for s in (15, 28, 23, 4, 25):
    j = s - 1; hi = np.quantile(E[j], .99)
    print(f'field {s}: sampler mean {mu[j]:.2f} sd {sv[j]**.5:.2f} quantiles 1,50,99% {np.quantile(E[j], [.01, .5, .99]).round(2).tolist()} max {E[j].max():.2f}; share of flow above the sampler 99% level {np.mean(X[j] > hi):.3f}; flow mean per 5,000 time units', X[j][:24000].reshape(24, 1000).mean(1).round(2).tolist())
ab = np.array([np.mean(x > np.quantile(e, .99)) for x, e in zip(X, E)]); be = np.array([np.mean(x < np.quantile(e, .01)) for x, e in zip(X, E)])
print('share of flow above sampler 99%% level, mean over fields %.4f, without 15 and 28 %.4f; below 1%% level %.4f' % (ab.mean(), ab[keep].mean(), be.mean()))
print('per field, above', ab.round(3).tolist())
v = X.var(1) ; print('flow second moment / sampler variance, median over fields %.2f' % np.median(((X - mu[:, None]) ** 2).mean(1) / sv))
