"""Check the standardized chains and diagnose invariant flow statistics."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import csv
import math

import arviz as az
import numpy as np

from production_flows import MAPS, OUTPUT, cases, paths
import step6_theory as theory
from start_fields import blob_field
from step6_sampler import act
from zeitlin import Zeitlin

SCALARS = ('kurt_fixed64', 'share_l2', 'kurt_fixed32', 'kurtosis',
           'max_over_rms', 'logdet_gram')
SPATIAL = ('shape', 'pos_gap', 'neg_gap', 'positive', 'negative', 'odd')
CUTS = {('B', 96, 15): (7.75, .15), ('B', 256, 2): (5.944, .08)}
Y, DEG = theory.fine(16)
SM = np.exp(-DEG * (DEG + 1.) / 64)


def write_csv(filename, rows):
    with (OUTPUT / filename).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(maxsize=1)
def model(n):
    return Zeitlin(n)


def reference(case):
    family, n, field = case
    z = model(n)
    w = (blob_field(z, 3000 + field) if family == 'B'
         else z.random_field(np.random.default_rng(field), 2, 8))
    return z, z.energy(w), np.linalg.eigvalsh(w)


def sampler_checks(chain, target):
    z, energy, spectrum = target
    logs = chain['log'].item().splitlines()
    accepted = failed = reverse = moves = 0
    start = 0

    for line in logs:
        interval, _, *parts = line.split()
        begin, end = map(int, interval.split('-'))
        assert begin == start and end > begin
        start = end

        if begin < 5000:
            continue

        info = dict(x.split('=', 1) for x in parts if '=' in x)
        assert int(info['traj']) == end - begin
        accepted += int(info['accepted'])
        moves += end - begin
        failed += int(info['solve_fail'])
        reverse += int(info['reverse_fail'])

    assert moves == 10000 and start == 15000
    matrices = [chain['start'], chain['final']]
    eig = max(abs(np.linalg.eigvalsh(m) - spectrum).max() for m in matrices)
    # The solver projects the raw start onto the constraints before warmup.
    momentum = abs(z.momentum(matrices[1])).max()
    error = abs(z.energy(matrices[1]) - energy)
    coef = chain['coef'].astype(float)
    share = (coef[:, 3:8] ** 2).sum(1) / (12 * energy)
    gap = abs(share - chain['share_l2'][9::10]).max()
    if max(eig, momentum, error) >= 1e-7 or gap >= 2e-7:
        raise ValueError(chain['name'], eig, momentum, error, gap)
    assert abs(chain['energy'].item() - energy) < 1e-10
    return dict(acceptance=accepted / moves, epsilon=chain['epsilon'].item(),
                solve_fail=failed, reverse_fail=reverse, spectrum_error=eig,
                momentum_error=momentum, energy_error=error, share_error=gap,
                constraint=abs(chain['constraint_error']).max(),
                enstrophy=abs(chain['enstrophy_drift']).max())


def geometry(c):
    """Vectorize the two principal-axis gaps and quadrupole shape."""
    g = c * SM
    xyz = theory.FX
    basis = np.einsum('pi,pj,pk,p->kij', xyz, xyz, Y[:, 3:8], theory.FW,
                      optimize=True)
    tensor = np.einsum('nk,kij->nij', g[:, 3:8], basis)
    trace = np.trace(tensor, axis1=1, axis2=2)
    tensor -= trace[:, None, None] * np.eye(3) / 3
    e, v = np.linalg.eigh(tensor)
    shape = np.sqrt(6) * (e ** 3).sum(1) / (e ** 2).sum(1) ** 1.5
    odd = DEG % 2 == 1
    ratio = np.linalg.norm(g[:, odd], axis=1) / np.linalg.norm(g, axis=1)
    gaps = []

    for u in (v[:, :, 2], v[:, :, 0]):
        h, _ = theory.harmonics(np.clip(u[:, 2], -1, 1),
                                np.arctan2(u[:, 1], u[:, 0]), 16)
        gaps.append(2 * abs((h[:, odd] * g[:, odd]).sum(1)))

    return dict(shape=shape, pos_gap=gaps[0], neg_gap=gaps[1], odd=ratio)


def mode_check(x, cut, margin):
    means = np.convolve(x, np.ones(50) / 50, mode='valid')
    side = np.where(means > cut + margin, 1,
                    np.where(means < cut - margin, -1, 0))
    return dict(high_fraction=np.mean(means > cut),
                switches=np.count_nonzero(np.diff(side[side != 0])))


def diagnostics(x, prolate):
    means = x.mean(1)
    se = means.std(ddof=1) / math.sqrt(len(means))
    r = float(az.rhat(x, method='rank'))
    bulk = float(az.ess(x, method='bulk'))
    tail = float(az.ess(x, method='tail', prob=.05))
    mcse = float(az.mcse(x, method='mean'))
    within = math.sqrt(sum(a.var() * act(a) / len(a) for a in x)) / len(x)
    assert np.isfinite([r, bulk, tail, mcse, within]).all()
    return dict(draws_per_chain=x.shape[1], sample=x.mean(), rhat=r,
                bulk_ess=bulk, tail_ess=tail, mcse=mcse, within_mcse=within,
                chain_se=se, chain_min=means.min(), chain_max=means.max(),
                prolate=means[prolate].mean(), oblate=means[~prolate].mean(),
                half_change=x[:, x.shape[1] // 2:].mean()
                - x[:, :x.shape[1] // 2].mean(),
                flagged=int(r >= 1.01 or min(bulk, tail) < 400))


def analyze(case):
    family, n, field = case
    index = dict(family=family, N=n, field=field)
    target = reference(case)
    series = []
    rows = []
    names = paths(*case)
    prolate = np.array(['prolate' in p.name for p in names])
    assert prolate.sum() == 4

    for j, path in enumerate(names):
        with np.load(path) as chain:
            obs = {k: chain[k] for k in SCALARS}
            checks = sampler_checks(chain, target)
            row = dict(**index, chain=path.stem, **checks)
            c = chain['coef'].astype(float)
            obs.update(geometry(c))

        if j == 0:
            expected = theory.layout(c[0], 16)
            ref = (expected['shape'], expected['pos1'] - expected['pos2'],
                   expected['neg2'] - expected['neg1'])
            np.testing.assert_allclose([obs[k][0] for k in SPATIAL[:3]],
                                       ref, atol=1e-10)

        if case in CUTS:
            row.update(mode_check(obs['kurt_fixed64'], *CUTS[case]))
        else:
            row.update(high_fraction='', switches='')

        series.append(obs)
        rows.append(row)

    flow = MAPS / f'{family}_{n}_{field}.npz'

    with np.load(flow) as data:
        for j, obs in enumerate(series):
            obs.update(positive=data['max_c'][j], negative=data['min_c'][j])
            rows[j].update({k: val.mean() for k, val in obs.items()})

    report = []

    for key in SCALARS + SPATIAL:
        x = np.stack([v[key] for v in series])
        report.append(dict(**index, metric=key, **diagnostics(x, prolate)))

    print(*case, 'kurtosis Rhat', round(report[0]['rhat'], 4), flush=True)
    return report, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    stats, checks = [], []

    with ProcessPoolExecutor(args.workers) as pool:
        for report, rows in pool.map(analyze, cases()):
            stats.extend(report)
            checks.extend(rows)

    write_csv('diagnostics.csv', stats)
    write_csv('chain_checks.csv', checks)
