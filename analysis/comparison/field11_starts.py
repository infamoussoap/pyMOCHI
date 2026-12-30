"""Build separate sample-derived starts for field 11 at N = 256."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np

from production_flows import DATA, original, paths, register, align, forecasts
import step6_theory as theory

OUT = DATA / 'field11_n256'
CASE = ('B', 256, 11)


def sample_starts(label):
    groups = {'lower': [0, 2, 4, 5, 6, 7], 'upper1': [1], 'upper3': [3],
              'low_a': [4, 6], 'low_b': [0, 2], 'low_c': [5, 7]}
    selected = groups[label]
    observations = []
    means = []

    for i in selected:
        with np.load(paths(*CASE)[i]) as data:
            means.append(data['kurt_fixed64'].mean())
            observations.append(data['coef'][::max(1, 4 * len(selected))])

    sm = original()['sm']
    samples = np.concatenate(observations).astype(float) * sm
    aligned, it, change = register(samples)
    mean = aligned.mean(0)
    ref = np.array(forecasts(*CASE)['matrix']['w'])[:288] * sm
    match = align(ref[None], mean, 30)[0]
    gap = np.linalg.norm(match - mean) / np.linalg.norm(mean)
    raw = mean / sm
    raw[:3] = 0
    np.savez(OUT / f'{label}.npz', w=raw, mean=mean, ref=match,
             obs=means, rounds=it, change=change, gap=gap)
    print(label, means, gap, change, theory.layout(raw, 16), flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)

    with ProcessPoolExecutor(3) as pool:
        labels = ('upper1', 'upper3', 'lower', 'low_a', 'low_b', 'low_c')
        list(pool.map(sample_starts, labels))

    w = np.asarray(forecasts(*CASE)['matrix']['w'])
    np.savez(OUT / 'archived.npz', w=w)
