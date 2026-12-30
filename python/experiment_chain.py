"""Fresh ordinary HMC chains and portable checkpoints for the paper grid."""

from collections import namedtuple
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
import platform
import subprocess
import tempfile
import threading

import numpy as np

from start_fields import blob_field
import step6_sampler as sampler
from zeitlin import Zeitlin


ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / 'build' / ('zeitlin_worker.' + platform.system())
SOURCE = ROOT / 'fast/zeitlin_fast_da.cpp'
SIZES = (256, 128, 96, 64, 48, 32)
CHUNKS = {256: 200, 128: 500, 96: 1000, 64: 2000, 48: 2000, 32: 4000}
Job = namedtuple('Job', 'family n field pattern replica')
COLUMNS = ('share_l2', 'kurtosis', 'max_over_rms', 'kurt_fixed64',
           'kurt_fixed32', 'constraint_error', 'enstrophy_drift',
           'logdet_gram')
MODEL_LOCK = threading.Lock()


def job_name(job):
    return '%s_N%d_seed%d_%s_%d' % job


def jobs(profile):
    for n in SIZES:
        if profile == 'smoke' and n != 32:
            continue

        for family in ('B' if n == 256 else 'AB'):
            for field in range(1, 2 if profile == 'smoke' else 17):
                for replica in range(1 if profile == 'smoke' else 4):
                    for pattern in sampler.PATTERNS:
                        yield Job(family, n, field, pattern, replica)


def plan(profile, seed):
    """Build the fixed, source-identified run manifest.

    Parameters
    ----------
    profile : str
        Either 'paper' or 'smoke'.
    seed : int
        Nonnegative 32-bit master seed.

    Returns
    -------
    dict
        Sampling settings and ordered chain names for all hosts.
    """
    if profile not in ('paper', 'smoke') or not 0 <= seed < 2**32:
        raise ValueError('invalid profile or seed')

    digest = hashlib.sha256()
    for path in (SOURCE, Path(__file__), ROOT / 'python/step6_sampler.py',
                 ROOT / 'python/zeitlin.py', ROOT / 'python/start_fields.py'):
        digest.update(path.read_bytes())

    adapt, settle, retain = ((4000, 1000, 10000) if profile == 'paper'
                             else (20, 10, 30))
    return dict(version=1, profile=profile, seed=seed, adapt=adapt,
                settle=settle, retain=retain, stride=10, steps=10, target=.8,
                initial_scale=.1, source=digest.hexdigest(),
                chains=[job_name(j) for j in jobs(profile)])


def total_moves(config):
    return config['adapt'] + config['settle'] + config['retain']


def seeds(job, config):
    # Reserve 16 bits for the chain identity. Both seeds fit exactly in
    # the C++ command line's double parser, including at the largest seed.
    index = (job.family == 'B') * 6 + SIZES.index(job.n)
    index = ((index * 16 + job.field - 1) * 4 + job.replica) * 2
    index += int(job.pattern == 'l2oblate')
    domain = 32768 if config['profile'] == 'smoke' else 0
    first = config['seed'] * 65536 + domain + 2 * index
    return first, first + 1


@lru_cache(maxsize=2)
def model(n):
    return Zeitlin(n)


@contextmanager
def resolution(n):
    # The archived step 6 helpers both read a module-wide resolution.
    # Serialize just these Python calls. C++ chains run concurrently.
    with MODEL_LOCK:
        previous = sampler.N
        sampler.N = n

        try:
            yield
        finally:
            sampler.N = previous


def initial(job, config, z):
    start_seed, seed = seeds(job, config)

    if job.family == 'A':
        W = z.random_field(np.random.default_rng(job.field), 2, 8)
    else:
        W = blob_field(z, 3000 + job.field)

    rng = np.random.default_rng(start_seed)
    sign = sampler.PATTERNS[job.pattern]

    with resolution(job.n):
        X, E = sampler.fresh_start(z, W, sign, rng)

    empty = {name: np.empty(0) for name in COLUMNS}

    return dict(name=job_name(job), seed=seed, start_seed=start_seed,
                start=X, final=X, energy=E, offset=0, state='', log='',
                coef=np.empty((0, 288), np.float32), **empty)


def encode(record):
    data = BytesIO()
    np.savez(data, **record)
    return data.getvalue()


def decode(data):
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return {k: v.item() if v.ndim == 0 else v
                for k, v in archive.items()}


def validate(record, job, config, offset):
    start_seed, seed = seeds(job, config)
    kept = max(0, offset - config['adapt'] - config['settle'])
    state = record['state'].splitlines()[0].split()

    if (record['name'] != job_name(job) or record['offset'] != offset
            or int(state[0]) != offset or int(state[8]) != seed
            or record['seed'] != seed or record['start_seed'] != start_seed
            or not 0 < float(state[1]) < np.inf
            or not 0 < record['energy'] == float(state[11])):
        raise ValueError('inconsistent checkpoint for ' + job_name(job))

    shapes = {key: (kept,) for key in COLUMNS}
    shapes.update(coef=(kept // config['stride'], 288),
                  start=(job.n, job.n), final=(job.n, job.n))

    for name, shape in shapes.items():
        x = record[name]

        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f'invalid {name} in {job_name(job)}')


def next_offset(job, config, offset):
    adapt = config['adapt']
    boundaries = (adapt, adapt + config['settle'], total_moves(config))
    chunk = CHUNKS[job.n] if config['profile'] == 'paper' else 10

    return min(offset + chunk, next(n for n in boundaries if n > offset))


def launch(args, allowed, pause):
    if not allowed():
        return None

    with subprocess.Popen([str(a) for a in args], text=True,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as process:
        try:
            while True:
                try:
                    log, error = process.communicate(timeout=.5)
                    break
                except subprocess.TimeoutExpired:
                    if not allowed():
                        pause.touch()

                        try:
                            log, error = process.communicate(timeout=10)
                            break
                        except subprocess.TimeoutExpired:
                            return None
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    if process.returncode:
        raise RuntimeError(error.strip() or f'HMC exit {process.returncode}')

    return log.strip()


def advance(job, config, record, allowed):
    """Advance one chunk, saving a partial chunk on a graceful stop.

    A chunk never crosses an adaptation or settling boundary. Only the
    production chunks contribute observations, including repeated states.

    Parameters
    ----------
    job : Job
        Field family, resolution, field, pattern and replicate.
    config : dict
        Frozen run manifest.
    record : dict or None
        Last published state or None for a new chain.
    allowed : callable
        Returns False once the local worker has been asked to stop.

    Returns
    -------
    dict or None
        Validated checkpoint or None if no new state was saved.
    """
    with MODEL_LOCK:
        z = model(job.n)

    if not allowed():
        return None

    if record is None:
        record = initial(job, config, z)

    begin = record['offset']
    end = next_offset(job, config, begin)
    burn = config['adapt']
    keep = begin >= burn + config['settle']
    stride = config['stride']

    with tempfile.TemporaryDirectory(prefix='zeitlin-') as directory:
        path = Path(directory)
        record['final'].tofile(path / 'W.bin')
        args = [BINARY, '--accelerated', '--N', job.n,
                '--E', record['energy'], '--pause-file', path / 'pause',
                '--init', path / 'W.bin', '--out', path / 'run',
                '--seed', record['seed'], '--steps', config['steps'],
                '--eps', config['initial_scale'] / job.n,
                '--burn', burn, '--target', config['target'],
                '--traj', total_moves(config) - burn, '--until', end]

        if begin:
            (path / 'resume').write_text(record['state'])
            args.extend(['--resume', path / 'resume'])

        if keep:
            args.extend(['--cdump', stride])

        log = launch(args, allowed, path / 'pause')

        if log is None:
            return None

        W = np.fromfile(path / 'run_final.bin', np.complex128)
        state = (path / 'run.state').read_text()
        actual = int(state.split()[0])

        if not begin < actual <= end:
            raise ValueError('invalid checkpoint offset')

        end = actual
        entry = f'{begin}-{end} {platform.system()} {log}\n'
        out = dict(record, offset=end, final=W.reshape(job.n, job.n),
                   state=state, log=record['log'] + entry,
                   epsilon=float(state.split()[1]))

        if keep:
            rows = np.genfromtxt(path / 'run.csv', names=True,
                                 delimiter=',', ndmin=1)
            expected = np.arange(begin + 1, end + 1) - burn

            if not np.array_equal(rows['traj'], expected):
                raise ValueError('missing or duplicate trajectories')

            for key in COLUMNS:
                out[key] = np.concatenate((record[key], rows[key]))

            count = (end - burn) // stride - (begin - burn) // stride

            if count:
                dump = np.memmap(path / 'run_dump.bin', np.complex64, 'r')
                frames = dump.reshape(count, job.n, job.n)
                blocks = [record['coef']]

                with resolution(job.n):
                    for i in range(0, count, 16):
                        block = sampler.large_scale(z, frames[i:i + 16])
                        blocks.append(block)

                out['coef'] = np.concatenate(blocks).astype(np.float32)

    validate(out, job, config, end)
    return out
