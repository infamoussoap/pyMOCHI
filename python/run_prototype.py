"""Run constrained HMC on a generated field or a saved pilot field."""

import argparse
from pathlib import Path
import time

import numpy as np

from cmc import ConstrainedSampler
from zeitlin import Zeitlin


def initial_state(z, args):
    if args.start == 'random':
        rng = np.random.default_rng(args.field)
        W = z.random_field(rng, 2, 8)
        return W, z.energy(W)

    path = Path(__file__).resolve().parents[1] / 'data' / 'pilot_fields_N32.npz'
    if not path.is_file():
        raise SystemExit("Install the replication data or use --start random.")

    with np.load(path) as fields:
        index = args.field - 1
        energy = z.energy(fields[f'start_{index}'])
        return fields[f'{args.start}_{index}'], energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=int, default=1,
                        help='Random field seed or pilot number (1 to 4)')
    parser.add_argument('--start', choices=['random', 'start', 'late'],
                        default='random')
    parser.add_argument('--traj', type=int, default=300)
    parser.add_argument('--eps', type=float, help='Base integrator step size')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0, help='HMC seed')
    args = parser.parse_args()

    if args.eps is None:
        args.eps = 0.007 if args.start == 'random' else 0.025

    if args.start != 'random' and args.field not in range(1, 5):
        parser.error('Choose a pilot field from 1 to 4.')
    if min(args.traj, args.steps, args.eps) <= 0:
        parser.error('Trajectory count, step count and size must be positive.')
    if min(args.seed, args.field) < 0:
        parser.error('Seeds must be nonnegative.')

    z = Zeitlin(32)
    W, energy = initial_state(z, args)
    sampler = ConstrainedSampler(z, energy)
    state = sampler.prepare(sampler.settle(W))

    rng = np.random.default_rng(args.seed)
    samples = []
    start = time.monotonic()
    for _ in range(args.traj):
        eps = args.eps * rng.uniform(0.8, 1.2)
        state = sampler.trajectory(state, rng, eps, args.steps)
        samples.append(z.observables(state[0]))

    x = np.asarray(samples[args.traj // 3:])
    elapsed = time.monotonic() - start
    acceptance = sampler.stats['accept'] / args.traj
    print(f'{args.start} field {args.field}, N = 32, {args.traj} trajectories')
    print(f'Degree-two energy share {x[:, 0].mean():.3f} '
          f'(SD {x[:, 0].std():.3f}), kurtosis {x[:, 1].mean():.2f} '
          f'(SD {x[:, 1].std():.2f})')
    print(f'Acceptance {acceptance:.2f}, elapsed {elapsed:.1f} s')


if __name__ == '__main__':
    main()
