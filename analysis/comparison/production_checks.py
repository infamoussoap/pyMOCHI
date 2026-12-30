"""Cross-check the production summaries and inspect between-chain splits."""

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from production_flows import RAW, OUTPUT, MAPS, paths, cases
from production_tables import KEY


def rank_rhat(x):
    """Check rank-normalized split R-hat independently of ArviZ."""
    y = np.concatenate(np.split(x, 2, axis=1))
    results = []

    for values in (y, abs(y - np.median(y))):
        r = rankdata(values).reshape(y.shape)
        z = norm.ppf((r - 3 / 8) / (r.size + 1 / 4))
        within = z.var(axis=1, ddof=1).mean()
        means = z.mean(axis=1).var(ddof=1)
        results.append(np.sqrt(1 - 1 / z.shape[1] + means / within))

    return max(results)


def read_chain(path, hashes):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == hashes[path]

    with np.load(path) as data:
        return data['kurt_fixed64']


def main():
    diag = pd.read_csv(OUTPUT / 'diagnostics.csv')
    results = pd.read_csv(OUTPUT / 'fields.csv')
    diag = diag[diag.metric == 'kurt_fixed64'].set_index(KEY)
    results = results.set_index(KEY + ['metric'])
    sums = (RAW / 'SHA256SUMS').read_text().splitlines()
    hashes = {RAW / name: digest for digest, name in map(str.split, sums)}
    assert len(hashes) == 1408 and len(diag) == 176
    rows, window_rows = [], []

    for case in cases():
        family, n, field = case
        info = dict(zip(KEY, case))
        names = paths(*case)
        x = np.stack([read_chain(p, hashes) for p in names])
        measure = diag.loc[case]
        np.testing.assert_allclose(x.mean(), measure['sample'], atol=1e-12)
        np.testing.assert_allclose(rank_rhat(x), measure.rhat, atol=1e-10)
        metrics = {'kurt_fixed64': x.mean(1)}

        with np.load(MAPS / f'{family}_{n}_{field}.npz') as f:
            metrics.update(positive=f['max_c'].mean(1),
                           negative=f['min_c'].mean(1), energy=f['share_c'])
            assert f['nstates'] == 248

            for metric, obs in metrics.items():
                record = results.loc[(*case, metric)]
                scores = []

                for model in ('matrix', 'mrs'):
                    if metric == 'energy':
                        target = f['share_' + model]
                        delta = np.atleast_2d(obs) - target
                        pooled = delta.mean(0)
                        loss = (abs(pooled).sum() + abs(pooled.sum())) / 2
                        scores.append((abs(delta).sum(1)
                                       + abs(delta.sum(1))) / 2)
                    else:
                        target = record[model]
                        scores.append(abs(obs - target))
                        loss = abs(obs.mean() - target)

                    np.testing.assert_allclose(loss, record[model + '_error'],
                                               atol=1e-12)

                margin = scores[1] - scores[0]
                rows.append(dict(**info, metric=metric, wins=sum(margin > 0),
                                 min_margin=min(margin),
                                 max_margin=max(margin)))

        if case in [('B', 256, 2), ('B', 256, 11), ('B', 96, 15),
                    ('B', 256, 15)]:
            for path, chain in zip(names, x):
                windows = chain.reshape(-1, 50).mean(1)

                for j, value in enumerate(windows):
                    window_rows.append(dict(**info, chain=path.stem,
                                            end=50 * (j + 1), kurtosis=value))

    check = pd.DataFrame(rows)
    check.to_csv(OUTPUT / 'chain_wins.csv', index=False)
    pd.DataFrame(window_rows).to_csv(OUTPUT / 'windows.csv', index=False)
    print('All local digests, kurtosis means, R-hats and errors verified.')
    print(check.groupby(['family', 'N', 'metric']).wins.sum().unstack())


if __name__ == '__main__':
    main()
