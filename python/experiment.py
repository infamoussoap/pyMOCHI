"""One queue for continuous cloud workers and a manually operated laptop."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

for variable in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

from experiment_chain import (BINARY, ROOT, SIZES, SOURCE, advance, decode,
                              encode, job_name, jobs, plan, total_moves,
                              validate)
from experiment_store import Conflict, checksum, open_store


MANIFEST = 'plan.json'
LEASE = 1800
CONTROL = ROOT / '.local' / 'experiment'


def describe(config):
    cases = list(jobs(config['profile']))
    fields = {(j.family, j.n, j.field) for j in cases}
    moves = total_moves(config)

    print(f"{config['profile']} | master seed {config['seed']}")
    print(f"{len(fields):,} cases | {len(cases):,} chains | "
          f"{len(cases) * moves:,} moves")
    print(f"{config['adapt']:,} adaptive + {config['settle']:,} settling "
          f"+ {config['retain']:,} retained per chain")


def initialize(store, config):
    data = json.dumps(config, sort_keys=True, indent=2).encode()

    try:
        store.write(MANIFEST, 0, {}, data)
    except Conflict:
        if store.read(MANIFEST) != data:
            raise ValueError('different plan already exists here')
        print('Using existing plan. Progress is unchanged.')

    describe(config)


def read_plan(store, check_source=False):
    try:
        config = json.loads(store.read(MANIFEST))
    except FileNotFoundError as exc:
        raise ValueError('no plan here, run init first') from exc

    if check_source and plan(config['profile'], config['seed']) != config:
        raise ValueError('plan mismatch, use the original worker source')

    return config


def verify_binary():
    if not BINARY.exists() or BINARY.stat().st_mtime < SOURCE.stat().st_mtime:
        raise ValueError('run make experiment-worker first')

    version = subprocess.check_output([BINARY, '--checkpoint-version'])

    if version.strip() != b'1':
        raise ValueError('rebuild with make -B experiment-worker')


def snapshot(store, config):
    records = store.list_jobs()

    if records.keys() - set(config['chains']):
        raise ValueError('unexpected chain in this queue')

    return records


def status(store, config):
    records = snapshot(store, config)
    now = time.time()
    total = total_moves(config)
    owners = {}
    done = moves = 0

    for _, info in records.values():
        moves += info['offset']

        if info['offset'] == total:
            done += 1
        elif info['expires'] > now:
            owner = info['owner']
            owners[owner] = owners.get(owner, 0) + 1

    count = len(config['chains'])
    active = sum(owners.values())
    print(f'{done:,}/{count:,} complete, {active} leased, '
          f'{count - done - active:,} available')
    print(f'{moves:,}/{count * total:,} moves checkpointed')

    for owner, number in sorted(owners.items()):
        print(f'  {owner}  {number} chains')


def available(config, records, now, resolution=None):
    total = total_moves(config)
    candidates = []
    complete = True

    for job in jobs(config['profile']):
        if resolution is not None and job.n != resolution:
            continue

        version, info = records.get(job_name(job), (0, {}))

        if info.get('offset') == total:
            continue

        complete = False

        if info.get('expires', 0) <= now:
            candidates.append((job, version, info))

    # Spread simultaneous claims over equal-cost chains. Finish abandoned
    # chains before starting new ones, then work from large to small N.
    random.shuffle(candidates)
    candidates.sort(key=lambda x: (not x[2].get('offset'), -x[0].n))
    return candidates, complete


def checked_data(store, name, version, info):
    data = store.read('jobs/' + name, version)

    if checksum(data) != info['sha256']:
        raise ValueError('checkpoint checksum mismatch for ' + name)

    return data


def publish(store, name, version, owner, offset, data):
    expires = time.time() + LEASE if owner else 0
    info = dict(owner=owner, offset=offset, expires=expires,
                sha256=checksum(data))

    return store.write('jobs/' + name, version, info, data)


def run_chain(store, config, candidate, allowed):
    """Claim a chain conditionally and publish each validated checkpoint.

    Parameters
    ----------
    store : Local or Bucket
        Shared run storage.
    config : dict
        Frozen sampling manifest.
    candidate : tuple
        Job, expected generation and lease metadata from a queue snapshot.
    allowed : callable
        Local continuation test, checked during each chunk.
    """
    job, version, info = candidate
    name = job_name(job)
    owner = f'{socket.gethostname()}/{os.getpid()}'
    offset = info.get('offset', 0)
    data = checked_data(store, name, version, info) if version else b''
    record = decode(data) if data else None
    total = total_moves(config)

    if offset:
        validate(record, job, config, offset)

    if not allowed():
        return

    version = publish(store, name, version, owner, offset, data)
    print(f'{owner}  {name}  claimed at {offset}', flush=True)

    try:
        while allowed():
            new = advance(job, config, record, allowed)

            if new is None:
                break

            payload = encode(new)
            current = new['offset']
            release = current == total or not allowed()
            holder = '' if release else owner
            version = publish(store, name, version, holder, current, payload)
            offset, record, data = current, new, payload
            print(f'{name}  {offset}/{total}', flush=True)

            if release:
                version = None
                return
    except Conflict:
        version = None
        raise
    finally:
        if version is not None:
            publish(store, name, version, '', offset, data)


def work(store, config, workers, stop, resolution=None):
    """Run until the selected chains finish or this host stops."""
    def allowed():
        return not stop.is_set()

    active = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while not stop.is_set():
                if len(active) < workers:
                    records = snapshot(store, config)
                    choices, complete = available(config, records, time.time(),
                                                  resolution)

                    if complete:
                        scope = f'N={resolution}' if resolution else 'All'
                        print(f'{scope} chains complete.', flush=True)
                        return

                    for candidate in choices[:workers - len(active)]:
                        future = pool.submit(run_chain, store, config,
                                             candidate, allowed)
                        active.add(future)

                if not active:
                    stop.wait(15)
                    continue

                done, active = wait(active, timeout=15,
                                    return_when=FIRST_COMPLETED)

                for future in done:
                    try:
                        future.result()
                    except Conflict:
                        print('Another worker took the lease.', flush=True)
        finally:
            stop.set()

        for future in active:
            try:
                future.result()
            except Conflict:
                pass


def collect(store, config, directory):
    """Verify and atomically export completed chains only."""
    records = snapshot(store, config)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / MANIFEST

    if not manifest.exists():
        if any(root.iterdir()):
            raise ValueError('choose a new or empty export directory')

        with manifest.open('x') as output:
            json.dump(config, output, indent=2)
    elif json.loads(manifest.read_text()) != config:
        raise ValueError('export belongs to a different plan')

    count = 0
    total = total_moves(config)

    for job in jobs(config['profile']):
        name = job_name(job)
        version, info = records.get(name, (0, {}))

        if info.get('offset') != total:
            continue

        path = root / (name + '.npz')

        if path.exists():
            if checksum(path.read_bytes()) != info['sha256']:
                raise ValueError(f'conflicting export {path}')
        else:
            data = checked_data(store, name, version, info)
            validate(decode(data), job, config, total)

            with tempfile.NamedTemporaryFile(dir=root) as temp:
                temp.write(data)
                temp.flush()
                os.link(temp.name, path)

        count += 1

    print(f"Verified {count}/{len(config['chains'])} chains in {root}")


def laptop_running(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True

    # A successful probe holds the lock until the caller closes this file.
    return False


def laptop(args):
    directory = args.control.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / 'stop'
    log = directory / 'worker.log'
    details = directory / 'last-run.json'

    with (directory / 'lock').open('a+') as lock:
        active = laptop_running(lock)

        if args.command == 'laptop':
            print('Running' if active else 'Stopped', log)

            if details.exists():
                print(details.read_text())

            return

        if args.command == 'stop':
            if active:
                marker.touch()

                for _ in range(240):
                    time.sleep(.25)

                    if not laptop_running(lock):
                        break
                else:
                    raise RuntimeError(f'stop requested, check {log}')

            print('Laptop worker stopped.')
            return

        if active:
            raise RuntimeError('laptop worker already running')

        if args.location is None:
            if not details.exists():
                raise ValueError('supply the run location on first start')

            args.location = json.loads(details.read_text())['location']

        if not args.location.startswith('gs://'):
            args.location = str(Path(args.location).resolve())

        verify_binary()
        config = read_plan(open_store(args.location), check_source=True)
        marker.unlink(missing_ok=True)
        cmd = [sys.executable, '-u', __file__, 'worker', args.location,
               '--workers', str(args.workers), '--stop-file', str(marker)]

        if args.max_hours:
            cmd += ['--max-hours', str(args.max_hours)]

        if args.resolution is not None:
            cmd += ['--resolution', str(args.resolution)]

        # Pass the exclusive lock to the child. It disappears on crash,
        # so a stale PID can never cause a stop to target another process.
        with log.open('a') as output:
            child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                     stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True,
                                     pass_fds=(lock.fileno(),))

        details.write_text(json.dumps(dict(location=args.location,
                                           profile=config['profile'],
                                           resolution=args.resolution,
                                           workers=args.workers)))
        print(f'Laptop worker {child.pid} started. Log at {log}')


def worker(args):
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    deadline = (time.monotonic() + args.max_hours * 3600
                if args.max_hours else math.inf)

    def watch():
        while not stop.wait(.25):
            if (time.monotonic() >= deadline
                    or args.stop_file and args.stop_file.exists()):
                stop.set()

    threading.Thread(target=watch, daemon=True).start()
    verify_binary()
    store = open_store(args.location)
    config = read_plan(store, check_source=True)
    awake = None

    if args.stop_file and platform.system() == 'Darwin':
        awake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w',
                                  str(os.getpid())])

    try:
        describe(config)

        if args.resolution is not None:
            print(f'Only running N={args.resolution}.', flush=True)

        work(store, config, args.workers, stop, args.resolution)
    finally:
        stop.set()

        if awake is not None:
            awake.terminate()
            awake.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command', required=True)
    names = ('plan', 'init', 'worker', 'start', 'stop', 'laptop', 'status',
             'collect')

    for name in names:
        sub = cmds.add_parser(name)

        if name == 'start':
            sub.add_argument('location', nargs='?', help='reuse last if empty')
        elif name not in ('plan', 'stop', 'laptop'):
            sub.add_argument('location', help='folder or gs://bucket/run')

        if name in ('plan', 'init'):
            sub.add_argument('--profile', choices=['smoke', 'paper'],
                             required=name == 'init', default='paper')
            sub.add_argument('--seed', type=int, default=20261228)

        if name in ('worker', 'start'):
            sub.add_argument('--workers', type=int, default=8)
            sub.add_argument('--max-hours', type=float)
            sub.add_argument('--resolution', type=int, choices=SIZES,
                             help='only claim chains at this resolution')

        if name in ('start', 'stop', 'laptop'):
            sub.add_argument('--control', type=Path, default=CONTROL)

        if name == 'worker':
            sub.add_argument('--stop-file', type=Path, help=argparse.SUPPRESS)

        if name == 'collect':
            sub.add_argument('directory')

    args = parser.parse_args()

    if args.command in ('start', 'worker'):
        if args.workers < 1:
            parser.error('workers must be positive')

        if args.max_hours is not None and not 0 < args.max_hours < math.inf:
            parser.error('max-hours must be positive and finite')

    if args.command == 'plan':
        describe(plan(args.profile, args.seed))
    elif args.command in ('start', 'laptop', 'stop'):
        laptop(args)
    elif args.command == 'worker':
        worker(args)
    else:
        store = open_store(args.location)

        if args.command == 'init':
            initialize(store, plan(args.profile, args.seed))
        elif args.command == 'status':
            status(store, read_plan(store))
        elif args.command == 'collect':
            collect(store, read_plan(store), args.directory)


if __name__ == '__main__':
    main()
