"""Register retained HMC flows against the archived theory predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'results'
RAW = DATA / 'zeitlin-paper-20261228-cpwely'
OUTPUT = DATA / 'production_analysis'
MAPS = OUTPUT / 'flows'
sys.path.insert(0, str(ROOT / 'python'))
import step9_climbs as searches


@lru_cache
def predictions():
    table = {}
    files = ('beyond_kurtosis/theory_flows.json', 'step13/flows_n256.json')

    for path in files:
        for row in json.loads((DATA / path).read_text())['flows']:
            key = row['N'], row['field']
            table.setdefault(key, {})[row['theory']] = row

    return table


def forecasts(family, n, field):
    if family == 'B':
        return predictions()[n, field]

    result = {}
    for name in ('matrix', 'mrs'):
        peaks, _, _ = searches.peaks_of(name, family, n, field)
        peak, = peaks
        result[name] = dict(w=peak['w'], kurtosis_deg20=peak['kurt_mean'])

    return result


@lru_cache
def original():
    path = ROOT / 'analysis/beyond_kurtosis/compare.py'
    previous = sys.argv

    try:
        sys.argv = [str(path), '96', '1', 'unused']
        return runpy.run_path(str(path))
    finally:
        sys.argv = previous


def rotations(tools):
    """Evaluate each high-degree block using the rotation generators."""
    angles = Rotation.from_matrix(tools['_rot']).as_euler('ZYZ')
    degree = tools['deg']
    blocks = []

    for l in range(9, 17):
        keep = degree == l
        xyz = tools['J'][:, keep][:, :, keep]
        block = np.eye(2 * l + 1)

        for axis, angle in zip((2, 1, 2), angles.T):
            vals, vec = np.linalg.eigh(1j * xyz[axis])
            phase = np.exp(-1j * angle[:, None] * vals.round())
            turn = ((vec * phase[:, None, :]) @ vec.conj().T).real
            block = block @ turn

        blocks.append(block)

    return blocks


def cache_rotations():
    tools = original()
    blocks = rotations(tools)

    for q in (0, 132, 4839):
        saved = tools['full'](q)
        i = 0

        for block in blocks:
            j = i + block.shape[1]
            np.testing.assert_allclose(block[q], saved[i:j, i:j], atol=1e-9)
            i = j

    for l, block in enumerate(blocks, 9):
        np.save(OUTPUT / f'rotation{l}.npy', block)


@lru_cache
def registration():
    tools = original()
    blocks = [np.load(OUTPUT / f'rotation{l}.npy', mmap_mode='r')
              for l in range(9, 17)]
    generators = [csr_matrix(np.where(abs(x) < 1e-10, 0, x))
                  for x in tools['J']]
    return tools, blocks, generators


def rotate_high(c, g, blocks):
    start = 80
    for block in blocks:
        end = start + block.shape[1]
        c[:, start:end] = np.einsum('nij,nj->ni', block[g], c[:, start:end])
        start = end


def turn(c, step, generators):
    result = c.copy()
    term = c.copy()

    for k in range(1, 40):
        term = sum(x * (term @ a.T)
                   for x, a in zip(step.T[:, :, None], generators)) / k
        result += term

        if abs(term).max() < 1e-12:
            break

    return result


def align(samples, ref, top=4):
    """Use the original rotation screen and Newton steps in degree blocks."""
    tools, blocks, axes = registration()
    grid = tools['D']
    best = samples.copy()
    score = np.full(len(samples), -np.inf)
    rotated = np.einsum('rij,i->rj', grid, ref[:80], optimize=True)
    directions = np.stack([a.T @ ref for a in axes], axis=1)

    for parity in (tools['par'], 1):
        base = samples * parity
        scores = rotated @ base[:, :80].T

        for g in np.argsort(-scores, axis=0)[:top]:
            c = base.copy()
            c[:, :80] = np.einsum('nij,nj->ni', grid[g], base[:, :80])
            rotate_high(c, g, blocks)

            for _ in range(12):
                a = np.stack([c @ axis.T for axis in axes], axis=1)
                gradient = a @ ref
                h = a @ directions
                e, v = np.linalg.eigh((h + h.transpose(0, 2, 1)) / 2)
                denom = np.maximum(abs(e), 1e-3 * abs(e).max(1, keepdims=True))
                step = np.einsum('nij,nj,nkj,nk->ni', v, 1 / denom, v,
                                 gradient)
                norm = np.linalg.norm(step, axis=1, keepdims=True)
                step *= np.minimum(1, .15 / np.maximum(norm, 1e-300))
                updated = turn(c, step, axes)
                ok = updated @ ref > c @ ref - 1e-14
                c[ok] = updated[ok]

                if norm.max() < 1e-7:
                    break

            value = c @ ref
            better = value > score
            best[better] = c[better]
            score[better] = value[better]

    return best


def register(samples):
    tools = original()
    coarse = samples[:, :80]
    screen = np.einsum('rij,nj->rni', tools['D'][::12], coarse[::12],
                       optimize=True)
    scores = np.max(screen @ coarse.T, axis=0)
    ref = samples[::12][np.argmax(scores.sum(axis=1))]

    for i in range(12):
        mean = align(samples, ref, 2 if i < 11 else 4).mean(0)
        change = np.linalg.norm(mean - ref) / np.linalg.norm(mean)
        ref = mean

        if change < 2e-4:
            break

    return align(samples, ref), i + 1, change


def cases():
    return [(family, n, s) for family in ('B', 'A')
            for n in (256, 128, 96, 64, 48, 32)
            if family == 'B' or n != 256 for s in range(1, 17)]


def paths(family, n, field):
    names = sorted(RAW.glob(f'{family}_N{n}_seed{field}_*.npz'))

    if len(names) != 8:
        raise ValueError(names)

    return names


def spatial(case):
    family, n, field = case
    start = time.monotonic()
    target = MAPS / f'{family}_{n}_{field}.npz'

    tools = original()
    flows = forecasts(*case)
    lam = tools['lam']
    smooth = tools['sm']
    theory_w = {k: np.array(v['w'])[:288] for k, v in flows.items()}
    energy = (theory_w['mrs'] ** 2 / lam).sum() / 2
    peak, low, shares, samples, group = [], [], [], [], []

    for path in paths(*case):
        with np.load(path) as chain:
            c = chain['coef'].astype(float)
            full_energy = float(chain['energy'])

        hi, lo = tools['ext'](c * smooth)
        peak.append(hi)
        low.append(lo)
        shares.append(tools['share'](c, energy).mean(0))
        samples.append(c[::len(c) // 30] * smooth)
        group.extend(['prolate' in path.name] * len(samples[-1]))

    aligned, rounds, change = register(np.concatenate(samples))
    mean = aligned.mean(0)
    norm = np.linalg.norm(mean)
    prolate = np.array(group)
    a, b = aligned[prolate].mean(0), aligned[~prolate].mean(0)
    floor = np.linalg.norm(align(a[None], b)[0] - b) / (2 * norm)
    high, minimum = tools['ext'](mean)
    out = dict(mean=mean, conv=change, rounds=rounds, floor=floor,
               nstates=len(aligned), max_c=peak, min_c=low, share_c=shares,
               max_s=np.mean(peak), min_s=np.mean(low), max_m=high,
               min_m=minimum, share_s=np.mean(shares, axis=0),
               E=energy, energy=full_energy)

    for key, w in theory_w.items():
        t = align((w * smooth)[None], mean, 30)[0]
        out['w_' + key] = t
        out['max_' + key], out['min_' + key] = tools['ext'](t)
        out['share_' + key] = tools['share'](w, energy)
        out['pat_' + key] = np.linalg.norm(t - mean) / norm

    np.savez(target, **out)
    print(*case, rounds, '%.1e' % change, '%.2fs' % (time.monotonic() - start),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    MAPS.mkdir(exist_ok=True, parents=True)

    if not (OUTPUT / 'rotation16.npy').exists():
        cache_rotations()

    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(spatial, cases()))
