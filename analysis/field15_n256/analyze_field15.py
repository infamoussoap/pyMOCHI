"""Apply the Step 8 field 15 diagnostics to the extended chains."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
import step8_sampler as sampler


FIELD = 15
ORIGINAL = 14000
ADDITIONAL = 10000
DISCARD = 3000
ARRAYS = ('coef', 'kurt_fixed64', 'kurt_fixed32', 'share_l2',
          'constraint_error', 'enstrophy_drift')


def sample_log(value):
    return dict(item.split('=', 1) for item in str(value).split() if '=' in item)


def combine(original, extension, destination):
    destination.mkdir()
    notes = []
    for job in sampler.JOBS:
        if job[0] != FIELD:
            continue

        args = argparse.Namespace(out=str(destination))
        path = Path(sampler.S.base(args, job) + '.npz')
        with np.load(original / path.name) as old, \
                np.load(extension / path.name) as new:
            old_mean = old['kurt_fixed64'][DISCARD:].mean()
            new_mean = new['kurt_fixed64'].mean()
            old_log = sample_log(old['log'])
            new_log = sample_log(new['log'])
            total = ORIGINAL + ADDITIONAL
            accepted = (ORIGINAL * float(old_log['accept'])
                        + ADDITIONAL * float(new_log['accept'])) / total
            solves = int(old_log['solve_fail']) + int(new_log['solve_fail'])
            reversals = (int(old_log['reverse_fail'])
                         + int(new_log['reverse_fail']))
            merged_log = (f'N=256 traj={total} accept={accepted:.6f} '
                          f'solve_fail={solves} reverse_fail={reversals}')
            series = {key: np.concatenate((old[key], new[key]))
                      for key in ARRAYS}
            if series['kurt_fixed64'].shape != (total,):
                raise ValueError(f'Unexpected length for {path.name}')
            np.savez(path, **series, log=merged_log)

        notes.append((job[1], job[2], old_mean, new_mean))
    return notes


def analyze_quantity(job):
    args, quantity = job
    total = ORIGINAL + ADDITIONAL
    sampler.Q.JOBS = [(field, pattern, replicate, total)
                      for field, pattern, replicate, _ in sampler.JOBS
                      if field == FIELD]
    sampler.Q.LENGTH = {FIELD: (total, 4, DISCARD)}
    return sampler.Q.field((args, FIELD, quantity))


def analyze(original, extension):
    combined = extension / 'combined'
    notes = combine(original, extension, combined)
    args = argparse.Namespace(out=str(combined), scale=1, surrogates=999)
    with ProcessPoolExecutor(max_workers=5) as pool:
        stats = list(pool.map(analyze_quantity, [(args, q) for q in range(5)]))

    print('Field 15 at N = 256 | eight chains, 24,000 moves each')
    print('Original warm-up and 3,000-move exclusion retained.')
    print((extension / 'verification.txt').read_text().strip())
    print()
    print('Chain                Original kurtosis   Additional kurtosis')
    for pattern, replicate, old, new in notes:
        print(f'{pattern:12s} {replicate:<2d} {old:17.3f} {new:20.3f}')
    print()

    kurtosis = stats[0]
    print(f"Combined mean kurtosis {kurtosis['K']:.3f} "
          f"(se {kurtosis['se']:.3f})")
    print()
    print('Quantity     Mean       SD      Start z   Corr moves  Dip      p')
    for name, row in zip(sampler.S.NAMES, stats):
        print(f"{name:10s} {row['mean']:7.3f}  {row['sd']:7.3f} "
              f"{row['z']:+9.1f} {row['corr']:9.0f} "
              f"{row['dip']:9.4f} {row['p']:7.3f}")

    disagreement = [name for name, row in zip(sampler.S.NAMES, stats)
                    if abs(row['z']) > 3]
    two = [name for name, row in zip(sampler.S.NAMES, stats)
           if row['p'] <= .001]
    max_z = max(abs(row['z']) for row in stats)
    min_p = min(row['p'] for row in stats)
    decision = ('NOT DECIDED, the starts disagree' if disagreement
                else 'FAILS' if two else 'holds')
    print()
    print(f'C  one state in 15:  smallest p {min_p:.3f}, largest gap '
          f'between starts {max_z:.1f} standard errors   -> {decision}')
    if disagreement:
        print('STARTS DISAGREE in ' + ', '.join(disagreement))
    if two:
        print('TWO STATES by the dip test in ' + ', '.join(two))
    longest = max(row['corr'] for row in stats)
    if longest > (ORIGINAL + ADDITIONAL - DISCARD) / 5:
        print(f'SLOW: autocorrelation {longest:.0f} moves')

    vortices = tuple(kurtosis['layout'])
    print('Vortices: positive %.2f %.2f, negative %.2f %.2f, '
          'middle axis %.2f' % vortices)
    for row in stats:
        if 'layout' in row:
            row['layout'] = row['layout'].tolist()
    (extension / 'diagnostics.json').write_text(
        json.dumps(stats, indent=2) + '\n'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('original', type=Path)
    parser.add_argument('extension', type=Path)
    options = parser.parse_args()
    analyze(options.original, options.extension)
