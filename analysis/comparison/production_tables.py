"""Compare the new empirical means with fixed matrix and MRS predictions."""

import numpy as np
import pandas as pd

from production_flows import ROOT, MAPS, OUTPUT, cases, forecasts
import step6_theory as theory

MODELS = ('matrix', 'mrs')
FOUR = ('positive', 'negative', 'energy', 'pattern')
ALL = ('sample', *MODELS)
KEY = ['family', 'N', 'field']


def frozen():
    lookup = {}
    folder = ROOT / 'analysis'
    old = pd.read_csv(folder / 'comparison/comparison.csv')

    for row in old.itertuples():
        lookup['B', row.N, row.field, row.metric] = (row.matrix, row.mrs)

    for row in pd.read_csv(folder / 'checks/smooth.csv').itertuples():
        lookup['A', row.N, row.field, 'kurt_fixed64'] = (row.matrix, row.mrs)

    for row in pd.read_csv(ROOT / 'cloud/step8_prediction.csv').itertuples():
        lookup['B', 256, row.field, 'kurt_fixed64'] = (row.matrix_theory,
                                                      row.standard_theory)

    return lookup


def model_values(row, energy):
    w = np.array(row['w'])
    y, deg = theory.fine(20 if len(w) == 440 else 16)
    lam = deg * (deg + 1)
    values = {}

    for bandwidth in (64, 32):
        field = y @ (w * np.exp(-lam / bandwidth))
        k = (theory.FW @ field ** 4) / (theory.FW @ field ** 2) ** 2
        values[f'kurt_fixed{bandwidth}'] = k

    values['share_l2'] = np.sum(w[3:8] ** 2) / (12 * energy)
    assert abs(values['kurt_fixed64'] - row['kurtosis_deg20']) < .01
    return values


def measures(case, obs, frozen_values, matrix='matrix'):
    family, n, field = case
    info = dict(zip(KEY, case))
    flows = forecasts(*case)

    with np.load(MAPS / f'{family}_{n}_{field}.npz') as archive:
        r = dict(archive)

    models = (matrix, 'mrs')
    values = [model_values(flows[key], r['energy']) for key in models]
    table = []
    meta = dict(**info, alignment_rounds=r['rounds'].item(),
                relative_change=r['conv'].item(), noise=r['floor'].item(),
                states=r['nstates'].item(), energy=r['energy'].item(),
                energy_tail=1 - (r['E'] / r['energy']).item())

    def record(metric, sample, pair, saved=False):
        loss = abs(np.array(pair) - sample)
        row = dict(**info, metric=metric, sample=sample, matrix=pair[0],
                   mrs=pair[1], matrix_error=loss[0], mrs_error=loss[1],
                   matrix_win=int(loss[0] < loss[1]), archived=saved)
        table.append(row)

    for key in values[0]:
        forecast = [d[key] for d in values]
        exact = frozen_values.get((*case, key)) if matrix == 'matrix' else None

        if exact is not None:
            np.testing.assert_allclose(forecast, exact, atol=.01)
            forecast = exact

        record(key, obs[key], forecast, exact is not None)

    for name, tag in [('positive', 'max'), ('negative', 'min')]:
        pair = [r[tag + '_' + m].item() for m in models]
        sample = r[tag + '_s'].item()
        np.testing.assert_allclose(sample, obs[name], atol=1e-10)
        record(name, sample, pair)
        record(name + '_aligned', r[tag + '_m'].item(), pair)

    degree = theory.fine(16)[1]
    fields = [r['mean'], *[r['w_' + key] for key in models]]
    odd = [np.linalg.norm(x[degree % 2 == 1]) / np.linalg.norm(x)
           for x in fields]
    record('odd_aligned', odd[0], odd[1:])

    for name in ('energy', 'pattern'):
        loss = []

        for m in models:
            if name == 'energy':
                d = r['share_' + m] - r['share_s']
                loss.append((abs(d).sum() + abs(d.sum())) / 2)
            else:
                loss.append(np.linalg.norm(r['w_' + m] - r['mean'])
                            / np.linalg.norm(r['mean']))
                np.testing.assert_allclose(loss[-1], r['pat_' + m])

        table.append(dict(**info, metric=name, matrix_error=loss[0],
                          mrs_error=loss[1],
                          matrix_win=int(loss[0] < loss[1])))

    return table, meta


def summarize(table):
    out = []

    for (family, n, metric), a in table.groupby(['family', 'N', 'metric']):
        sets = [('all', a)]

        if family == 'B' and n in (128, 256):
            sets.append(('without_2', a[a.field != 2]))

        for scope, g in sets:
            row = dict(family=family, N=n, metric=metric, scope=scope,
                       fields=len(g), matrix_wins=g.matrix_win.sum())
            row.update({key: g[key].mean() for key in ALL})
            row.update({m + '_mae': g[m + '_error'].mean() for m in MODELS})
            out.append(row)

    return pd.DataFrame(out)


def changes(table):
    rows = []

    for (family, metric), a in table.groupby(['family', 'metric']):
        for lo, hi in [(96, 128), (128, 256)]:
            if family == 'A' and hi == 256:
                continue

            for model in MODELS:
                wide = a.pivot(index='field', columns='N',
                               values=model + '_error')
                delta = wide[hi] - wide[lo]

                for scope in (['all', 'without_2'] if hi == 256 else ['all']):
                    d = delta.drop(2) if scope == 'without_2' else delta
                    rows.append(dict(family=family, metric=metric, model=model,
                                     low=lo, high=hi, scope=scope,
                                     change=d.mean(), paired_se=d.sem(),
                                     falling=d.mean() < -2 * d.sem()))

    return pd.DataFrame(rows)


def main():
    d = pd.read_csv(OUTPUT / 'diagnostics.csv')
    samples = d.pivot(index=KEY, columns='metric', values='sample')
    fixed = frozen()
    records, alignment = [], []

    for case in cases():
        rows, meta = measures(case, samples.loc[case], fixed)
        records.extend(rows)
        alignment.append(meta)

    case = ('B', 256, 2)
    other, _ = measures(case, samples.loc[case], fixed, 'matrix_second')
    pd.DataFrame(other).to_csv(OUTPUT / 'field2_lower.csv', index=False)
    pd.DataFrame(alignment).to_csv(OUTPUT / 'alignment.csv', index=False)
    table = pd.DataFrame(records)
    assert len(table) == 1760 and not table.duplicated(KEY + ['metric']).any()
    assert table[['matrix_error', 'mrs_error']].notna().all().all()
    summary = summarize(table)
    summary.to_csv(OUTPUT / 'summary.csv', index=False)
    changes(table).to_csv(OUTPUT / 'paired_changes.csv', index=False)
    table.to_csv(OUTPUT / 'fields.csv', index=False)

    main = ['kurt_fixed64', 'share_l2', 'shape', 'pos_gap', 'neg_gap']
    screen = d[d.metric.isin(main)].groupby(KEY).agg(
        max_rhat=('rhat', 'max'), min_bulk=('bulk_ess', 'min'),
        min_tail=('tail_ess', 'min'), flagged=('flagged', 'max'))
    screen.to_csv(OUTPUT / 'screen.csv')
    good = table.merge(screen[screen.flagged == 0].reset_index(), on=KEY)
    summarize(good).to_csv(OUTPUT / 'sensitivity.csv', index=False)
    print(summary.query("metric == 'kurt_fixed64' and scope == 'all'"))
    print(summary[(summary.family == 'B') & summary.metric.isin(FOUR)
                  & (summary.scope == 'all')])
    print(screen.groupby(['family', 'N']).flagged.sum())


if __name__ == '__main__':
    main()
