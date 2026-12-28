"""Compare HMC trajectory lengths using effective draws per second.

Run make samplers first. Each length gets its own warmup and frozen step
size. Use --burn 0 --eps H to hold H fixed across lengths. Pilot chains
share a starting matrix, so these diagnostics cannot rule out unseen modes.
"""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
from scipy.stats import norm, rankdata


DEFAULT = Path(__file__).with_name('zeitlin_fast_da.' + platform.system())
OBS = ('kurt_fixed64', 'share_l2')


def diagnostics(x):
    """ Estimate mean ESS and rank-normalized split R-hat.

        Parameters
        ----------
        x : (chains, draws) np.ndarray
            One scalar observable, including repeats after rejection.

        Returns
        -------
        ess : float
            Initial monotone sequence estimate, capped at the sample size.
        rhat : float
            Larger of ordinary and folded rank-normalized split R-hat.
    """
    m, draws = x.shape
    n = draws // 2
    z = x[:, :2 * n].reshape(2 * m, n)
    within = z.var(axis=1, ddof=1).mean()
    var = within * (1 - 1 / n) + z.mean(axis=1).var(ddof=1)

    if not np.isfinite(var) or np.any(z.var(axis=1) == 0):
        return 0., np.inf

    def rank_rhat(y):
        ranks = rankdata(y).reshape(y.shape)
        r = norm.ppf((ranks - .375) / (ranks.size + .25))
        w = r.var(axis=1, ddof=1).mean()

        if not w:
            return np.inf

        return np.sqrt(1 - 1 / n + r.mean(axis=1).var(ddof=1) / w)

    rhat = max(rank_rhat(z), rank_rhat(abs(z - np.median(z))))
    a = np.fft.rfft(z - z.mean(axis=1, keepdims=True), 2 * n)
    acov = np.fft.irfft(abs(a)**2, 2 * n)[:, :n].mean(axis=0) / n
    rho = 1 - (within - acov) / var
    rho[0] = 1

    pairs = rho[:2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    pairs = np.minimum.accumulate(pairs)
    tau = max(1., -1 + 2 * pairs[pairs > 0].sum())

    return z.size / tau, rhat


def run_chain(args, prefix, seed, steps, accelerated):
    cmd = [args.exe, '--N', args.N, '--init', args.init, '--out', prefix,
           '--seed', seed, '--steps', steps, '--eps', args.eps,
           '--target', args.target, '--burn', args.burn, '--traj', args.traj]

    if accelerated:
        cmd.append('--accelerated')

    if args.E is not None:
        cmd.extend(['--E', args.E])

    result = subprocess.run(list(map(str, cmd)), capture_output=True,
                            text=True)

    if result.returncode:
        raise RuntimeError(result.stderr.strip())

    log = dict(token.split('=') for token in result.stdout.split())
    trace = np.genfromtxt(prefix.with_suffix('.csv'), delimiter=',',
                          names=True)
    data = np.stack([trace[key] for key in OBS])

    return data, {k: float(v) for k, v in log.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', default=os.environ.get('ZEITLIN_DA', DEFAULT))
    parser.add_argument('--N', type=int, required=True)
    parser.add_argument('--init', type=Path, required=True)
    parser.add_argument('--E', type=float)
    parser.add_argument('--lengths', type=int, nargs='+', default=[6, 10, 16])
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--burn', type=int, default=300)
    parser.add_argument('--traj', type=int, default=1200)
    parser.add_argument('--eps', type=float)
    parser.add_argument('--target', type=float, default=.8)
    parser.add_argument('--seed', type=int, default=7000)
    args = parser.parse_args()

    if args.N < 4 or args.chains < 2 or args.traj < 20 or args.burn < 0:
        parser.error('Use N >= 4, chains >= 2, traj >= 20 and burn >= 0.')

    if args.eps is None:
        args.eps = .1 / args.N

    if min(args.lengths) <= 0 or args.eps <= 0 or not 0 < args.target < 1:
        parser.error('Use positive lengths and eps, and 0 < target < 1.')

    cases = [(10, False)] + [(k, True) for k in dict.fromkeys(args.lengths)]
    results = {case: [] for case in cases}
    rng = np.random.default_rng(args.seed)

    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(args.chains):
            order = rng.permutation(len(cases))

            for i in order:
                case = cases[i]
                trial = run_chain(args, Path(tmp) / 'run', args.seed + rep,
                                  *case)
                results[case].append(trial)

    print('Method    Steps     eps  Accept  Kurt ESS/s  E2 ESS/s  Max Rhat'
          '  Solve/Rev fails')

    for (length, fast), trials in results.items():
        draws, logs = zip(*trials)
        seconds = sum(log['seconds'] for log in logs)

        if seconds <= 0:
            parser.error('Pilot below timer resolution. Increase --traj.')

        estimates = [diagnostics(x) for x in np.stack(draws, axis=1)]
        rates = [ess / seconds for ess, _ in estimates]
        rhat = max(r for _, r in estimates)
        eps = np.mean([log['eps'] for log in logs])
        accept = np.mean([log['accept'] for log in logs])
        solves = sum(int(log['solve_fail']) for log in logs)
        reverse = sum(int(log['reverse_fail']) for log in logs)
        method = 'fast' if fast else 'ordinary'
        print(f'{method:8} {length:6} {eps:7.4g} {accept:7.3f}'
              f' {rates[0]:11.2f} {rates[1]:9.2f} {rhat:9.3f}'
              f'  {solves}/{reverse}')


if __name__ == '__main__':
    main()
