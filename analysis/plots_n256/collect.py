"""Collect the plotted data from this project without sampling or fitting."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = ROOT / 'analysis/comparison'
RESULTS = ROOT / 'results'
SIZES = [32, 48, 64, 96, 128, 256]
os.environ['LMAX'] = '20'
sys.path.insert(0, str(PAPER))

import plot_maps as maps
import structure


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def forecast(n):
    step = 7 if n == 128 else 8
    path = ROOT / 'cloud' / f'step{step}_prediction.csv'
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    assert np.array_equal(data[:, 0], np.arange(1, 17))

    return data[:, 1:]


def current_samples():
    values = []

    for i in range(1, 17):
        paths = sorted((RESULTS / 'step8').glob(f'B_N256_seed{i}_*.npz'))
        burn = 3000 if i == 15 else 1000
        chains = np.array([np.load(p)['kurt_fixed64'][burn:] for p in paths])

        if i == 2:
            assert chains.shape == (2, 3000)
            traces = chains.reshape(2, 60, 50).mean(-1)

        values.append(chains.mean())

    return np.array(values), traces


def resolution_data(cases, out):
    energies = {int(r['field']): float(r['energy'])
                for r in rows(PAPER / 'initial_fields.csv')}
    val = np.empty((6, 16, 3, 4))
    err = np.empty((6, 16, 2, 4))
    series = rows(PAPER / 'size_series.csv')
    sample = {int(r['N']): float(r['hmc_mean']) for r in series}
    kurt = np.empty((6, 3))
    observed, traces = current_samples()
    sample[256] = observed.mean()

    for j, n in enumerate(SIZES):
        for field in range(1, 17):
            d = cases[n, field]

            for k, model in enumerate(('s', 'matrix', 'mrs')):
                v = structure._values(d, model, energies[field])
                val[j, field - 1, k] = v[:4]

                if k:
                    e = structure._errors(d, model)
                    err[j, field - 1, k - 1] = e[:4]

        if n >= 128:
            pred = forecast(n)
        else:
            pred = np.array([[cases[n, i]['kurt0_' + m]
                              for m in ('matrix', 'mrs')]
                             for i in range(1, 17)])

        kurt[j] = [sample[n], *pred.mean(0)]

    old = np.loadtxt(PAPER / 'resolution_means.csv', skiprows=1,
                     delimiter=',', usecols=(2, 3, 4, 5))
    np.testing.assert_allclose(val[:-1].mean(1).reshape(-1, 4), old)
    np.testing.assert_allclose([cases[256, i]['kurt'] for i in range(1, 17)],
                               observed)
    assert np.all(traces < 5.944)
    assert np.isfinite(err).all()

    smooth = rows(ROOT / 'analysis' / 'checks' / 'smooth.csv')
    means = []

    for n in SIZES[:-1]:
        table = [[float(r[k]) for k in ('sample', 'matrix', 'mrs')]
                 for r in smooth if int(r['N']) == n]
        assert len(table) == 16
        means.append(np.mean(table, 0))

    out.update(values=val, errors=err, sizes=SIZES, kurtosis=kurt,
               smooth=means, traces=traces, observed=observed, pred=pred)
    print('Kurtosis', kurt, 'observables', val[-1].mean(0))
    print('Spatial errors', err[-1, np.arange(16) != 1].mean(0))


def common_frame(coef):
    # Apply just one rotation to all already aligned maps in a field.
    ref = coef[:1]
    tensor = (ref[:, 3:8] @ maps.TENSOR).reshape(-1, 3, 3)
    _, v = np.linalg.eigh(tensor)
    p, _ = maps._orient(ref, v[:, :, 2], 1)
    n, _ = maps._orient(ref, v[:, :, 0], -1)
    frame = np.stack([(p + n) / np.sqrt(2), (n - p) / np.sqrt(2),
                      np.cross(p, n)], axis=2)
    rotated = maps._rotate(coef, np.repeat(frame, len(coef), axis=0))
    np.testing.assert_allclose(rotated @ rotated.T, coef @ coef.T, atol=1e-12)

    return rotated


def map_data(cases, out):
    blocks = []

    for field in (15, 11, 2):
        d = cases[256, field]
        block = [d['mean'], d['w_matrix'], d['w_mrs']]

        if field == 2:
            low = np.load(RESULTS / 'step13' / '256_2_second.npz')
            np.testing.assert_allclose(low['mean'], d['mean'])
            block.insert(1, low['w_matrix'])
            out['field2_fit'] = [low['pat_matrix'], d['pat_matrix'],
                                 d['pat_mrs']]

        blocks.extend(common_frame(np.array(block)))

    # Store the latitude factors for a compact, stand-alone Mollweide plot.
    y = (np.arange(360) + 0.5) / 180 - 1
    t = np.arcsin(y)
    z = (2 * t + np.sin(2 * t)) / np.pi
    basis, modes = maps.harmonics(z, np.zeros_like(z), 16)
    order = np.array([m for ell, m in modes])
    factor = []

    for m in range(-16, 17):
        latitude = basis[:, order == abs(m)]
        factor.append(np.array(blocks)[:, order == m] @ latitude.T)

    # Check both sine and cosine contributions against direct synthesis.
    lon = np.linspace(-2.71, 2.71, len(z))
    truth = np.array(blocks) @ maps.harmonics(z, lon, 16)[0].T
    test = sum(factor[16 + m] * np.cos(m * lon) for m in range(17))
    test += sum(factor[16 - m] * np.sin(m * lon) for m in range(1, 17))
    np.testing.assert_allclose(test, truth, atol=2e-12, rtol=0)
    out.update(latitude=np.array(factor), coefficients=np.array(blocks))


def occupation(out):
    # Forecast pairs and log odds from the step 10 protocol and Table 8.
    pairs = [[7.366, 7.975], [7.427, 8.005], [7.487, 7.996], [7.538, 7.959]]
    odds = [-3.418, -1.14, 0.373, 1.358]
    steps = [88, 96, 104, 112]
    bins = np.arange(6.0, 9.5, 0.025)
    counts, ratios, thresholds = [], [], []

    for n in steps:
        folder = RESULTS / ('step6' if n == 96 else 'step10')
        data = json.loads((folder / f'field15_N{n}.json').read_text())
        indices = range(5, 9) if n == 96 else range(11, 15)
        chains = []

        for j in indices:
            for tag in ('prolate', 'oblate'):
                path = folder / f'B_N{n}_seed15_l2{tag}_{j}.npz'
                with np.load(path) as f:
                    chains.append(f['kurt_fixed64'][5000:])

        x = np.array(chains)
        assert x.shape == (8, 23000)
        count = np.histogram(x, bins)[0]
        assert count.sum() == x.size
        win = np.lib.stride_tricks.sliding_window_view(x, 50, axis=1)
        share = (win.mean(-1) > data['cut']).mean(1)
        np.testing.assert_allclose(share, data['chains'], atol=1e-10)

        counts.append(count / x.size / np.diff(bins))
        ratios.append(share)
        thresholds.append(data['cut'])

    out.update(occ_sizes=steps, occ_pairs=pairs, occ_logodds=odds,
               occ_chains=ratios, occ_cut=thresholds, edges=bins,
               density=counts)


def field_series(out):
    sizes = [48, 64, 96, 128, 256]
    old = rows(PAPER / 'field15_histograms.csv')
    summary = rows(PAPER / 'field15_states.csv')
    bins = np.arange(130, 221) / 25
    hist = []
    stats = np.full((5, 2, 2), np.nan)
    predictions = np.full((5, 3), np.nan)

    for i, n in enumerate(sizes[:-1]):
        hist.append([int(r['count']) for r in old if int(r['N']) == n])
        group = [r for r in summary if int(r['N']) == n]
        first = group[0]
        predictions[i] = [float(first[k] or 'nan')
                          for k in ('matrix_1', 'matrix_2', 'mrs')]

        for j, row in enumerate(group):
            stats[i, j] = float(row['sample_mean']), float(row['sample_sd'])

    paths = sorted((RESULTS / 'step8').glob('B_N256_seed15_*.npz'))
    x = np.array([np.load(p)['kurt_fixed64'][3000:] for p in paths])
    assert x.shape == (8, 11000)
    hist.append(np.histogram(x, bins)[0])
    assert hist[-1].sum() == x.size
    stats[-1, 0] = x.mean(), x.std(ddof=1)
    predictions[-1, [0, 2]] = out['pred'][14]

    out.update(history_sizes=sizes, history_bins=bins, history_hist=hist,
               history_stats=stats, history_peaks=predictions)


def main():
    cases = structure._archive()

    for i in range(1, 17):
        with np.load(RESULTS / 'step13' / f'256_{i}.npz') as z:
            cases[256, i] = dict(z)

    data = {}
    resolution_data(cases, data)
    map_data(cases, data)
    occupation(data)
    field_series(data)
    np.savez_compressed(HERE / 'plot_data.npz', **data)


if __name__ == '__main__':
    main()

