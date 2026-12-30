"""Rank field 11 maxima within each matrix dimension and harmonic cutoff."""

import json

import numpy as np
import pandas as pd

from field11_entropy import BASE, CHECK_GRID, GRID, branches

COLORS = dict(A='#235590', B='#007970', C='#9b447c', D='#b94e18', X='#667783')
INK = '#172f3e'


def relative(frame, metric, column):
    values = frame[metric]
    frame[column] = values - values.max()
    frame[column + '_leader'] = frame.loc[values.idxmax(), 'branch']


def summarize(cutoff):
    folder = BASE / f'entropy_L{cutoff}'
    data = pd.DataFrame([json.loads(f.read_text())
                         for f in sorted(folder.glob('*.json'))])
    assert data.cutoff.eq(cutoff).all()
    assert not data.duplicated(['branch', 'N']).any()
    assert data.residual.max() < 1e-8 and data.curvature.max() < 0
    assert np.isfinite(data[['entropy', 'fluct', 'score']]).all().all()
    rows = []

    for n, group in data.groupby('N'):
        group = group.copy()
        expected = set(branches(n, cutoff))
        assert set(group.branch) <= expected
        group['complete'] = set(group.branch) == expected
        relative(group, 'entropy', 'gap')
        relative(group, 'score', 'corrected_gap')
        group['per_cell_gap'] = group.gap / n ** 2
        rows.append(group)

    result = pd.concat(rows, ignore_index=True)

    assert result.complete.all()
    assert set(GRID if cutoff == 20 else CHECK_GRID) <= set(result.N)

    result.to_csv(BASE / f'entropy_L{cutoff}.csv', index=False)
    table = result.pivot(index='N', columns='branch', values='gap')
    leaders = result.groupby('N').first()
    table = table.join(leaders[['gap_leader', 'corrected_gap_leader']])
    table.to_csv(BASE / f'ranking_L{cutoff}.csv')
    print(table.round(4).to_string())
    return result


if __name__ == '__main__':
    summarize(20)
    summarize(32)
