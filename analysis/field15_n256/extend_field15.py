"""Resume all eight Step 8 chains for field 15 from saved matrices."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import filecmp
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))
import step8_sampler as sampler


N = 256
FIELD = 15
ADDITIONAL = 10000
PREFIX = 10
SERIES = ('kurt_fixed64', 'kurt_fixed32', 'share_l2', 'constraint_error',
          'enstrophy_drift')


def sampler_args(binary, initial, target, seed, step):
    return [str(binary), '--N', str(N), '--init', str(initial), '--E',
            repr(target), '--steps', '10', '--seed', str(seed), '--eps',
            repr(step)]


def run_sampler(command, output):
    call = subprocess.run([*command, '--out', str(output)], capture_output=True,
                          text=True)
    if call.returncode:
        raise RuntimeError(call.stderr.strip() or f'Exit {call.returncode}')
    return call.stdout.strip()


def log_values(log):
    return dict(entry.split('=', 1) for entry in log.split() if '=' in entry)


def recover_step(args, name, target, seed, step_text):
    """Recover the exact frozen step and verify the first ten saved moves."""
    scratch = args.scratch / name
    scratch.mkdir()
    replay = scratch / 'replay'
    initial = args.original / f'{name}_start.bin'
    command = sampler_args(args.replay, initial, target, seed, .1 / N)
    log = run_sampler([*command, '--burn', str(sampler.TUNE), '--target',
                       str(sampler.TARGET), '--traj', str(PREFIX)], replay)
    values = log_values(log)
    step = float(values['eps'])
    if not np.isfinite(step) or step <= 0 or format(step, '.4g') != step_text:
        raise ValueError(f'{name}: recovered step differs from Step 8 log')

    replayed = np.genfromtxt(replay.with_suffix('.csv'), delimiter=',',
                            names=True)
    with np.load(args.original / f'{name}.npz') as original:
        for key in ('kurt_fixed64', 'kurt_fixed32', 'share_l2'):
            np.testing.assert_allclose(replayed[key], original[key][:PREFIX],
                                       rtol=1e-8, atol=1e-10,
                                       err_msg=f'{name}: replay of {key}')

    elapsed = float(values['seconds'])
    print(f'{name} | matched warm-up and first {PREFIX} moves '
          f'| fixed step {step:.17g} | {elapsed / PREFIX:.3f} s/move',
          flush=True)
    return step


def try_endpoint(args, name, target, seed, step):
    """Verify that the sampler loads the endpoint without moving it."""
    endpoint = args.original / f'{name}_final.bin'
    prefix = args.scratch / name / 'endpoint'
    command = sampler_args(args.binary, endpoint, target, seed, step)
    run_sampler([*command, '--burn', '0', '--traj', '0'], prefix)
    check = prefix.with_name(prefix.name + '_final.bin')
    if not filecmp.cmp(endpoint, check, shallow=False):
        raise ValueError(f'{name}: the sampler adjusted the saved endpoint')

    return command, endpoint


def extend(job):
    args, job = job
    field, pattern, replicate, _ = job
    name = f'B_N{N}_seed{field}_{pattern}_{replicate}'
    with np.load(args.original / f'{name}.npz') as original:
        reference = log_values(str(original['log']))
        if original['kurt_fixed64'].shape != (14000,):
            raise ValueError(f'{name}: expected 14,000 original moves')

    model = sampler.S.model()
    field_energy = float(model.energy(sampler.blob_field(model, 3000 + field)))
    index = 100 * field + 10 * replicate + (pattern == 'l2oblate')
    old_seed, new_seed = 80000 + index, 90000 + index
    step = recover_step(args, name, field_energy, old_seed, reference['eps'])
    command, endpoint = try_endpoint(args, name, field_energy, new_seed, step)

    prefix = args.scratch / name / 'new'
    log = run_sampler([*command, '--burn', '0', '--traj', str(ADDITIONAL),
                       '--cdump', str(sampler.S.EVERY)], prefix)
    diagnostics = log_values(log)
    if int(diagnostics['traj']) != ADDITIONAL:
        raise ValueError(f'{name}: wrong number of continuation moves')

    dump = prefix.with_name(prefix.name + '_dump.bin')
    frames = np.memmap(dump, np.complex64, 'r').reshape(-1, N, N)
    if len(frames) != ADDITIONAL // sampler.S.EVERY:
        raise ValueError(f'{name}: wrong number of continuation frames')
    coef = np.concatenate([
        sampler.S.large_scale(model, np.array(frames[i:i + 20]))
        for i in range(0, len(frames), 20)
    ]).astype(np.float32)

    csv = np.genfromtxt(prefix.with_suffix('.csv'), delimiter=',', names=True)
    if csv.shape != (ADDITIONAL,) or not all(
            np.isfinite(csv[key]).all() for key in SERIES):
        raise ValueError(f'{name}: invalid continuation diagnostics')

    source = hashlib.sha256(endpoint.read_bytes()).hexdigest()
    shutil.copyfile(endpoint, args.out / f'{name}_start.bin')
    shutil.copyfile(prefix.with_name(prefix.name + '_final.bin'),
                    args.out / f'{name}_final.bin')
    metadata = dict(chain=name, original_seed=old_seed, seed=new_seed,
                    step_size=step, original_moves=14000, moves=ADDITIONAL,
                    warmup=0, leapfrog_steps=10, energy=field_energy,
                    endpoint_sha256=source, replayed_moves=PREFIX)
    (args.out / f'{name}.json').write_text(json.dumps(metadata, indent=2) + '\n')
    temp = args.out / f'{name}.part.npz'
    np.savez(temp, coef=coef, log=log, **{key: csv[key] for key in SERIES})
    temp.replace(args.out / f'{name}.npz')
    return name, log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    assert sampler.N == N
    jobs = [job for job in sampler.JOBS if job[0] == FIELD]
    assert len(jobs) == 8
    args.out.mkdir(parents=True)
    args.scratch.mkdir(parents=True)
    for path in (args.binary, args.replay, args.original):
        assert path.is_absolute() and path.exists()

    completed = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(extend, (args, job)): job for job in jobs}
        for future in as_completed(futures):
            try:
                name, log = future.result()
            except Exception as exc:
                print(f'FAILED {futures[future]} | {exc!r}', flush=True)
            else:
                completed += 1
                print(f'{name} | {log}', flush=True)

    print(f'{completed} of 8 continuations finished')
    if completed != 8:
        raise SystemExit(1)
    print('FIELD 15 EXTENSION DONE')


if __name__ == '__main__':
    main()
