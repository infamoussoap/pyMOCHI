"""Track the nearest entropy maximum in consecutive production blocks."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from field11_match import CASE, OUT, align, original, paths, save


def block_matches(path):
    sm = original()['sm']
    labels = json.loads((OUT / 'peaks.json').read_text())
    flows = []

    for label in labels:
        data = json.loads((OUT / f'{label}_L20.json').read_text())
        flows.append(np.array(data['w'])[:288] * sm)

    with np.load(OUT / path.name) as data:
        ref = data['mean']

    with np.load(path) as data:
        states = data['coef'].astype(float) * sm
        k = data['kurt_fixed64'].reshape(10, -1).mean(1)
        shares = data['share_l2'].reshape(10, -1).mean(1)

    # Fix the orientation with a sample-only reference, then match the
    # resulting block means to each theory flow up to O(3).
    assert states.shape == (1000, 288)
    registered = align(states, ref)
    blocks = registered.reshape(10, 100, 288).mean(1)
    distances = []

    for flow in flows:
        delta = align(blocks, flow, 16) - flow
        distances.append(np.linalg.norm(delta, axis=1)
                         / np.linalg.norm(blocks, axis=1))

    rows = []

    for i, gaps in enumerate(np.array(distances).T):
        name = path.stem.split('_l2')[1]
        row = dict(chain=name, block=i + 1, kurtosis=k[i], share=shares[i],
                   closest=labels[np.argmin(gaps)], error=gaps.min())
        row.update(dict(zip(labels, gaps)))
        rows.append(row)

    return rows


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(block_matches, paths(*CASE)))

    save('blocks.csv', sum(rows, []))
